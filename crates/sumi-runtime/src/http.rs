//! Shared HTTP(S) client setup. TLS backend per platform: the OS stack (`native-tls`: SChannel
//! on Windows, Security.framework on macOS) where it exists; rustls elsewhere (Linux, Android),
//! so no build ever needs OpenSSL (openssl-sys does not cross-compile for Android). native-tls
//! verifies against the OS root store: ureq's default (bundled WebPki roots) is not compiled in
//! for native-tls and made SChannel reject every chain ("unable to find any user-specified roots").

use std::time::Duration;

use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

/// TLS settings every Sumi agent uses (the provider compiled for this platform).
pub fn tls_config() -> TlsConfig {
    #[cfg(any(windows, target_os = "macos"))]
    return TlsConfig::builder()
        .provider(TlsProvider::NativeTls)
        .root_certs(RootCerts::PlatformVerifier)
        .build();
    #[cfg(not(any(windows, target_os = "macos")))]
    TlsConfig::builder().provider(TlsProvider::Rustls).build()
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
