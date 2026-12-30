//! Shared HTTP(S) client setup. TLS backend per platform: the OS stack (`native-tls`: SChannel
//! on Windows, Security.framework on macOS) where it exists; rustls elsewhere (Linux, Android),
//! so no build ever needs OpenSSL (E5: openssl-sys does not cross-compile for Android).

use std::time::Duration;

use ureq::tls::{TlsConfig, TlsProvider};

/// TLS settings every Sumi agent uses (the provider compiled for this platform).
pub fn tls_config() -> TlsConfig {
    #[cfg(any(windows, target_os = "macos"))]
    let provider = TlsProvider::NativeTls;
    #[cfg(not(any(windows, target_os = "macos")))]
    let provider = TlsProvider::Rustls;
    TlsConfig::builder().provider(provider).build()
}

/// An HTTPS-capable agent using the platform TLS backend.
pub fn agent(
    global: Option<Duration>,
    connect: Option<Duration>,
    per_read: Option<Duration>,
) -> ureq::Agent {
    ureq::Agent::config_builder()
        .tls_config(tls_config())
        .timeout_global(global)
        .timeout_connect(connect)
        .timeout_per_read(per_read)
        .build()
        .into()
}
