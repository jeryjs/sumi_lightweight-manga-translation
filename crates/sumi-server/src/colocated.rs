//! A hint, never a behaviour change (T5): when Sumi's stages run on CUDA and a routed translator
//! endpoint runs on this same machine (a local LLM: llama-swap, llama.cpp, Ollama, LM Studio),
//! both share one GPU and the LLM's prompt processing slows 2-7x. Shown once: serve console,
//! TUI, `doctor --json`.

use std::net::IpAddr;

use sumi_translate::TranslateSettings;

/// The advice, after the facts line. One sentence per fix, host-neutral.
pub const HINT: &str = "sharing one GPU with a local LLM slows the LLM 2-7x; to run Sumi's stages \
on CPU instead, set [runtime] device = \"cpu\" in sumi.toml (or start sumi serve with --no-gpu, \
or pick device cpu in the TUI)";

/// Routed translator profiles whose endpoint is on this machine: (profile, base_url), sorted.
pub fn local_endpoints(t: &TranslateSettings) -> Vec<(String, String)> {
    let mine = own_ips();
    t.profiles
        .iter()
        .filter(|(_, s)| host(&s.base_url).is_some_and(|h| is_this_machine(h, &mine)))
        .map(|(n, s)| (n.clone(), s.base_url.clone()))
        .collect()
}

/// The full hint line when the stages run on CUDA and `local` is not empty.
pub fn message(cuda: bool, local: &[(String, String)]) -> Option<String> {
    if !cuda || local.is_empty() {
        return None;
    }
    let who = local
        .iter()
        .map(|(n, u)| format!("{n} ({u})"))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "Sumi's stages run on CUDA and translator {who} runs on this machine: {HINT}"
    ))
}

/// True when any engine stage loaded on CUDA (`State::devices` / `Devices` strings).
pub fn on_cuda<'a>(devices: impl IntoIterator<Item = &'a str>) -> bool {
    devices
        .into_iter()
        .any(|d| d.to_ascii_lowercase().starts_with("cuda"))
}

/// Host of a base URL: scheme, userinfo, port and path stripped; IPv6 brackets removed.
fn host(url: &str) -> Option<&str> {
    let rest = url.trim().split_once("://").map_or(url.trim(), |(_, r)| r);
    let auth = rest.split(['/', '?', '#']).next()?;
    let auth = auth.rsplit_once('@').map_or(auth, |(_, h)| h);
    let h = if let Some(v6) = auth.strip_prefix('[') {
        v6.split(']').next()?
    } else {
        auth.split(':').next()?
    };
    (!h.is_empty()).then_some(h)
}

fn is_this_machine(h: &str, mine: &[IpAddr]) -> bool {
    let l = h.trim_end_matches('.').to_ascii_lowercase();
    if l == "localhost" || l.ends_with(".localhost") {
        return true;
    }
    match l.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback() || ip.is_unspecified() || mine.contains(&ip),
        // other names (the machine's hostname, a LAN DNS name) are not resolved: no hint
        Err(_) => false,
    }
}

/// Every address of this machine's interfaces (up or not; loopback included).
fn own_ips() -> Vec<IpAddr> {
    if_addrs::get_if_addrs()
        .unwrap_or_default()
        .into_iter()
        .map(|i| i.ip())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosts_parse() {
        assert_eq!(host("http://localhost:8080/v1"), Some("localhost"));
        assert_eq!(host("http://127.0.0.1:11434/v1"), Some("127.0.0.1"));
        assert_eq!(host("http://[::1]:1234/v1"), Some("::1"));
        assert_eq!(
            host("https://u:p@api.example.com/v1"),
            Some("api.example.com")
        );
        assert_eq!(host("192.168.1.5:8080"), Some("192.168.1.5"));
        assert_eq!(host("http:///v1"), None);
    }

    #[test]
    fn local_hosts() {
        let mine: Vec<IpAddr> = vec![
            "192.168.1.5".parse().unwrap(),
            "100.64.1.101".parse().unwrap(),
        ];
        for h in [
            "localhost",
            "LOCALHOST.",
            "llm.localhost",
            "127.0.0.1",
            "127.5.0.1",
            "::1",
            "0.0.0.0",
            "192.168.1.5",
            "100.64.1.101",
        ] {
            assert!(is_this_machine(h, &mine), "{h}");
        }
        for h in [
            "192.168.1.6",
            "api.openai.com",
            "generativelanguage.googleapis.com",
            "10.0.0.1",
        ] {
            assert!(!is_this_machine(h, &mine), "{h}");
        }
    }

    #[test]
    fn message_only_with_cuda_and_a_local_endpoint() {
        let local = vec![("ls".to_string(), "http://127.0.0.1:8080/v1".to_string())];
        assert!(message(false, &local).is_none());
        assert!(message(true, &[]).is_none());
        let m = message(true, &local).unwrap();
        assert!(
            m.contains("ls (http://127.0.0.1:8080/v1)")
                && m.contains("2-7x")
                && m.contains("device = \"cpu\"")
        );
    }

    #[test]
    fn cuda_devices() {
        assert!(on_cuda(["cpu", "cuda"]));
        assert!(on_cuda(["CUDA (RTX 4070)"]));
        assert!(!on_cuda(["cpu", "none"]));
    }
}
