//! Sumi protocol v1 HTTP server on top of `sumi-engine`.
//!
//! - `Settings` is the protocol-facing config published in `/v1/info`; `ServerConfig` adds the
//!   engine configuration.
//! - Library entry points: [`launch::run`] (`sumi serve`: flags -> config -> [`serve`]), [`serve`]
//!   (bind + run) and [`router`] (axum router for embedding/tests).

mod blob;
mod config;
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
pub use state::State;

/// Bind and serve until Ctrl-C. Prints `LISTENING http://host:port` (same line the mock prints,
/// so harnesses can wait for it). A wildcard bind prints the loopback URL (connectable on Windows).
pub async fn serve(cfg: ServerConfig) -> anyhow::Result<()> {
    let state = State::new(cfg)?;
    let listener = bind(&state).await?;
    println!(
        "LISTENING {}",
        sumi_runtime::bind::connect_url(listener.local_addr()?)
    );
    serve_until(state, listener, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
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
