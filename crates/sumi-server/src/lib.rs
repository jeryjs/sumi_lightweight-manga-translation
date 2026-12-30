//! Sumi protocol v1 HTTP server on top of `sumi-engine`.
//!
//! - `Settings` is the protocol-facing config published in `/v1/info`; `ServerConfig` adds the
//!   engine configuration.
//! - Library entry points: [`launch::run`] (`sumi serve`: flags -> config -> [`serve`]), [`serve`]
//!   (bind + run) and [`router`] (axum router for embedding/tests).

mod blob;
mod config;
mod encode;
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
pub use state::State;

/// Bind and serve until Ctrl-C. Prints `LISTENING http://host:port` (same line the mock prints,
/// so harnesses can wait for it). A wildcard bind prints the loopback URL (connectable on Windows).
pub async fn serve(cfg: ServerConfig) -> anyhow::Result<()> {
    let host = cfg.settings.host.clone();
    let port = cfg.settings.port;
    let quiet = cfg.settings.quiet;
    let state = State::new(cfg)?;
    let engine_version = state.engine_version.clone();
    let app = router(state);
    let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
    let local = listener.local_addr()?;
    println!("LISTENING {}", sumi_runtime::bind::connect_url(local));
    if !quiet {
        eprintln!(
            "sumi-server {} (protocol v1) listening on {} — engine: {}",
            env!("CARGO_PKG_VERSION"),
            local,
            engine_version
        );
    }
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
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
