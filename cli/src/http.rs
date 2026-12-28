//! Shared HTTP(S) client setup. `ureq` is compiled with the OS-native TLS backend
//! (`native-tls`, i.e. SChannel on Windows), which must be selected explicitly because
//! ureq's default provider is rustls.

use std::time::Duration;

use ureq::tls::{TlsConfig, TlsProvider};

/// An HTTPS-capable agent using the platform TLS stack.
pub fn agent(
    global: Option<Duration>,
    connect: Option<Duration>,
    per_read: Option<Duration>,
) -> ureq::Agent {
    ureq::Agent::config_builder()
        .tls_config(
            TlsConfig::builder()
                .provider(TlsProvider::NativeTls)
                .build(),
        )
        .timeout_global(global)
        .timeout_connect(connect)
        .timeout_per_read(per_read)
        .build()
        .into()
}
