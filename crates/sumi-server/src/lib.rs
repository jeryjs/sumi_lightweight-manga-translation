//! Sumi protocol v1 HTTP server on top of `sumi-engine`.
//!
//! - `Settings` is the protocol-facing config published in `/v1/info`; `ServerConfig` adds the
//!   engine configuration.
//! - Library entry points: [`launch::run`] (`sumi serve`: flags -> config -> [`serve`]), [`serve`]
//!   (bind + run) and [`router`] (axum router for embedding/tests).

mod blob;
mod config;
pub mod console;
mod encode;
pub mod events;
mod fetch;
mod hooks;
mod http;
mod identity;
pub mod launch;
mod protocol;
mod runner;
mod state;

use std::sync::Arc;

pub use config::{
    ContextConfig, DEFAULT_HOST, DEFAULT_PORT, Defaults, PROTOCOL, ServerConfig, Settings,
};
pub use hooks::TestHooks;
pub use http::router;
pub use identity::{BUILD, Identity};
pub use launch::{Prepared, ServerHandle};
pub use state::{State, cancel_now};

/// Bind and serve until SIGINT / SIGTERM (Windows: Ctrl-C, Ctrl-Break, console close, shutdown),
/// then shut down gracefully. Prints `LISTENING http://host:port` as the first stdout line (the
/// mock prints the same, harnesses wait for it); a wildcard bind prints the loopback URL. The
/// console (banner, request lines, stats: [console]) goes to the log.
pub async fn serve(p: Prepared) -> anyhow::Result<()> {
    let started = std::time::Instant::now();
    let state = State::new(p.cfg)?;
    let listener = bind(&state).await?;
    let url = sumi_runtime::bind::connect_url(listener.local_addr()?);
    // subscribe before anyone can connect, so no request is missed
    let feed = state.jobs.subscribe();
    println!("LISTENING {url}");
    console::banner(&state, &p.console, &url, started.elapsed());
    let follow = tokio::spawn(console::run(state.clone(), feed, p.console.stats_secs));
    let st = state.clone();
    let r = serve_until(state, listener, async move {
        let signal = shutdown_signal().await;
        console::stopping(&st, signal);
    })
    .await;
    follow.abort();
    if r.is_ok() {
        console::stopped();
    }
    r
}

/// Wait for a termination request; returns its name.
async fn shutdown_signal() -> &'static str {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => tokio::select! {
                _ = ctrl_c => "SIGINT",
                _ = term.recv() => "SIGTERM",
            },
            Err(e) => {
                tracing::warn!(error = %e, "no SIGTERM handler; stop with Ctrl-C");
                ctrl_c.await;
                "SIGINT"
            }
        }
    }
    #[cfg(windows)]
    {
        use tokio::signal::windows;
        let brk = async {
            match windows::ctrl_break() {
                Ok(mut s) => {
                    s.recv().await;
                }
                Err(_) => std::future::pending::<()>().await,
            }
        };
        let close = async {
            match windows::ctrl_close() {
                Ok(mut s) => {
                    s.recv().await;
                }
                Err(_) => std::future::pending::<()>().await,
            }
        };
        let shutdown = async {
            match windows::ctrl_shutdown() {
                Ok(mut s) => {
                    s.recv().await;
                }
                Err(_) => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            _ = ctrl_c => "Ctrl-C",
            _ = brk => "Ctrl-Break",
            _ = close => "console close",
            _ = shutdown => "system shutdown",
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        ctrl_c.await;
        "Ctrl-C"
    }
}

/// Bind the configured address.
pub(crate) async fn bind(state: &State) -> anyhow::Result<tokio::net::TcpListener> {
    let s = &state.settings;
    let listener = tokio::net::TcpListener::bind((s.host.as_str(), s.port)).await?;
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        addr = %listener.local_addr()?,
        engine = %state.engine_version,
        "listening (protocol v1)"
    );
    Ok(listener)
}

/// Serve until `shutdown` resolves, then stop the engine (waiting jobs dropped, the running one
/// stops at its next check) and finish open responses.
pub(crate) async fn serve_until(
    state: Arc<State>,
    listener: tokio::net::TcpListener,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    let st = state.clone();
    axum::serve(listener, router(state))
        .with_graceful_shutdown(async move {
            shutdown.await;
            st.close_engine();
            st.notify();
        })
        .await?;
    Ok(())
}

/// Convenience for tests/embedding: build state and router on the current runtime.
pub fn build(cfg: ServerConfig) -> anyhow::Result<(Arc<State>, axum::Router)> {
    let state = State::new(cfg)?;
    let app = router(state.clone());
    Ok((state, app))
}
