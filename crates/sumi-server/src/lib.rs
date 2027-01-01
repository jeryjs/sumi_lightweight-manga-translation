//! Sumi API v1 HTTP server on top of `sumi-engine` (`sumi serve`).
//!
//! - `Settings` is the protocol-facing config published in `/v1/info`; `ServerConfig` adds the
//!   engine configuration.
//! - Library entry points: [`launch::run`] (`sumi serve`: flags -> config -> [`serve`]), [`serve`]
//!   (bind + run) and [`router`] (axum router for embedding/tests).

mod blob;
pub mod colocated;
mod config;
pub mod console;
mod encode;
pub mod events;
mod fetch;
mod hooks;
mod http;
mod identity;
pub mod launch;
pub mod pairing;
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

static PRODUCT: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Name + version users see (banner, `/v1/info` server): the host executable's, e.g.
/// `sumi 0.6.1`. Set once by the host before start; the job-id identity (D27) is separate.
pub fn set_product(name: &str, version: &str) {
    let _ = PRODUCT.set(format!("{name} {version}"));
}

pub(crate) fn product() -> String {
    PRODUCT
        .get()
        .cloned()
        .unwrap_or_else(|| concat!("sumi ", env!("CARGO_PKG_VERSION")).to_string())
}

/// How long open connections (SSE streams, half-sent requests) may hold the exit after a stop
/// signal before the process exits anyway.
pub const SHUTDOWN_GRACE: std::time::Duration = std::time::Duration::from_millis(1500);
/// Exit code of a forced stop (a second Ctrl-C), as shells report SIGINT.
pub const EXIT_FORCED: i32 = 130;

/// Bind and serve until SIGINT / SIGTERM (Windows: Ctrl-C, Ctrl-Break, console close, shutdown),
/// then shut down gracefully. Prints `LISTENING http://host:port` as the first stdout line (the
/// mock prints the same, harnesses wait for it); a wildcard bind prints the loopback URL. The
/// console (banner, request lines, stats: [console]) goes to the log.
pub async fn serve(p: Prepared) -> anyhow::Result<()> {
    // listen from the start: a stop during the model load must work too (S4)
    serve_with(p, signals()).await
}

/// [`serve`] with stop signals that were already being watched (`sumi serve` installs them
/// before parsing flags, so a Ctrl-C in the first seconds is handled too).
pub(crate) async fn serve_with(
    p: Prepared,
    mut sigs: tokio::sync::mpsc::UnboundedReceiver<&'static str>,
) -> anyhow::Result<()> {
    let started = std::time::Instant::now();
    let cfg = p.cfg;
    let mut load = tokio::task::spawn_blocking(move || State::new(cfg));
    let state = tokio::select! {
        r = &mut load => r.map_err(|e| anyhow::anyhow!("engine load panicked: {e}"))??,
        Some(s) = sigs.recv() => {
            // the load runs native code that cannot be interrupted: leave without it
            console::stopped_while_loading(s);
            std::process::exit(0);
        }
    };
    let listener = bind(&state).await?;
    let addr = listener.local_addr()?;
    let url = sumi_runtime::bind::connect_url(addr);
    // subscribe before anyone can connect, so no request is missed
    let feed = state.jobs.subscribe();
    println!("LISTENING {url}");
    console::banner(&state, &p.console, &url, started.elapsed());
    let pair = pairing::Pairing::new(addr, &state.settings.token, &state.settings.data_dir);
    console::pairing(&pair, p.console.show_token, true);
    console::colocated(&state, &p.console);
    let follow = tokio::spawn(console::run(state.clone(), feed, p.console.stats_secs));
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let mut server = tokio::spawn(serve_until(state.clone(), listener, async move {
        let _ = stop_rx.await;
    }));
    let signal = tokio::select! {
        r = &mut server => {
            follow.abort();
            return r.map_err(|e| anyhow::anyhow!("server task: {e}"))?;
        }
        Some(s) = sigs.recv() => s,
    };
    console::stopping(&state, signal);
    let _ = stop_tx.send(());
    // open connections (an SSE stream, a half-sent request) must not hold the exit
    let r = tokio::select! {
        r = &mut server => r.map_err(|e| anyhow::anyhow!("server task: {e}")).and_then(|r| r),
        _ = tokio::time::sleep(SHUTDOWN_GRACE) => {
            console::closed_connections();
            Ok(())
        }
        Some(s) = sigs.recv() => {
            console::forced(s);
            std::process::exit(EXIT_FORCED);
        }
    };
    follow.abort();
    if r.is_ok() {
        console::stopped();
    }
    r
}

/// Every termination request, as it arrives (a second one forces the exit). Handlers stay
/// installed for the life of the process, so a press is never left to the default handler.
pub(crate) fn signals() -> tokio::sync::mpsc::UnboundedReceiver<&'static str> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        for (kind, name) in [
            (SignalKind::interrupt(), "SIGINT"),
            (SignalKind::terminate(), "SIGTERM"),
        ] {
            match signal(kind) {
                Ok(mut s) => {
                    let tx = tx.clone();
                    tokio::spawn(async move {
                        while s.recv().await.is_some() {
                            let _ = tx.send(name);
                        }
                    });
                }
                Err(e) => tracing::warn!(error = %e, signal = name, "no handler"),
            }
        }
    }
    #[cfg(windows)]
    {
        use tokio::signal::windows;
        macro_rules! watch {
            ($make:expr, $name:literal) => {
                match $make {
                    Ok(mut s) => {
                        let tx = tx.clone();
                        tokio::spawn(async move {
                            while s.recv().await.is_some() {
                                let _ = tx.send($name);
                            }
                        });
                    }
                    Err(e) => tracing::warn!(error = %e, signal = $name, "no handler"),
                }
            };
        }
        watch!(windows::ctrl_c(), "Ctrl-C");
        watch!(windows::ctrl_break(), "Ctrl-Break");
        watch!(windows::ctrl_close(), "console close");
        watch!(windows::ctrl_shutdown(), "system shutdown");
    }
    #[cfg(not(any(unix, windows)))]
    {
        tokio::spawn(async move {
            while tokio::signal::ctrl_c().await.is_ok() {
                let _ = tx.send("Ctrl-C");
            }
        });
    }
    rx
}

/// Bind the configured address.
pub(crate) async fn bind(state: &State) -> anyhow::Result<tokio::net::TcpListener> {
    let s = &state.settings;
    let listener = tokio::net::TcpListener::bind((s.host.as_str(), s.port)).await?;
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        addr = %listener.local_addr()?,
        engine = %state.engine_version,
        "listening (API v1)"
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
