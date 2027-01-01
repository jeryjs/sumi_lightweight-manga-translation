//! Pairing (D45): a versioned payload with the server's LAN addresses and its token, shown as a
//! QR on the console / in the TUI and written as a PNG next to the token file.
//!
//! Payload v1: `sumi://pair?v=1&url=<u1>&url=<u2>&token=<t>`; values percent-encoded (RFC 3986
//! unreserved characters stay as they are), unknown parameters ignored, at most [MAX_URLS] urls in
//! preference order. A client tries them in order and keeps the first that answers `/v1/info`.

use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::{Path, PathBuf};

use qrcode::{Color, EcLevel, QrCode};

/// Scheme and path of the payload.
pub const PREFIX: &str = "sumi://pair?";
/// Payload version written by this server.
pub const VERSION: u32 = 1;
/// The PNG of the QR in the server data dir (same secrecy as the token file next to it).
pub const PNG_FILE: &str = "pairing-qr.png";
/// Addresses put into one payload (keeps the QR small).
pub const MAX_URLS: usize = 3;
/// Modules of light border around the console QR (the PNG keeps the standard 4).
const QUIET: usize = 2;
/// Interface names of virtual adapters a phone cannot reach (VM / container switches): skipped.
const VIRTUAL: [&str; 8] = [
    "vethernet",
    "wsl",
    "virtualbox",
    "vbox",
    "vmware",
    "docker",
    "hyper-v",
    "bluetooth",
];

/// What a pairing code carries.
#[derive(Clone, PartialEq, Eq)]
pub struct Payload {
    /// server URLs in preference order
    pub urls: Vec<String>,
    pub token: String,
}

impl std::fmt::Debug for Payload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // the token stays out of debug output
        f.debug_struct("Payload")
            .field("urls", &self.urls)
            .finish_non_exhaustive()
    }
}

impl Payload {
    /// `sumi://pair?v=1&url=..&token=..`
    pub fn encode(&self) -> String {
        let mut s = format!("{PREFIX}v={VERSION}");
        for u in &self.urls {
            s.push_str("&url=");
            s.push_str(&escape(u));
        }
        s.push_str("&token=");
        s.push_str(&escape(&self.token));
        s
    }

    /// Parse a scanned code; a newer version, no url or no token is an error.
    pub fn parse(s: &str) -> Result<Self, String> {
        let q = s
            .trim()
            .strip_prefix(PREFIX)
            .ok_or_else(|| "not a Sumi pairing code".to_string())?;
        let (mut v, mut urls, mut token) = (None, Vec::new(), None);
        for kv in q.split('&').filter(|kv| !kv.is_empty()) {
            let (k, val) = kv.split_once('=').unwrap_or((kv, ""));
            let val = unescape(val)?;
            match k {
                "v" => v = Some(val),
                "url" if !val.is_empty() => urls.push(val),
                "token" => token = Some(val),
                _ => {}
            }
        }
        match v.as_deref() {
            Some("1") => {}
            Some(o) => return Err(format!("pairing code version {o} is not supported")),
            None => return Err("pairing code without a version".into()),
        }
        if urls.is_empty() {
            return Err("pairing code without a server address".into());
        }
        let token = token
            .filter(|t| !t.is_empty())
            .ok_or_else(|| "pairing code without a token".to_string())?;
        Ok(Self { urls, token })
    }
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn unescape(s: &str) -> Result<String, String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = s
                .get(i + 1..i + 3)
                .and_then(|h| u8::from_str_radix(h, 16).ok())
                .ok_or_else(|| format!("bad escape in pairing code at {i}"))?;
            out.push(hex);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "pairing code is not UTF-8".to_string())
}

/// The pairing code of a running server: payload, console QR and PNG.
#[derive(Clone)]
pub struct Pairing {
    /// the urls in the payload (LAN addresses; loopback when none was found)
    pub urls: Vec<String>,
    /// false: no private LAN address was found, the payload holds the loopback URL
    pub lan: bool,
    /// the encoded payload (holds the token)
    pub payload: String,
    /// the QR as Unicode half blocks (light modules drawn), None when the payload does not fit
    pub qr: Option<String>,
    /// absolute path of the PNG, or why it could not be written
    pub png: Result<PathBuf, String>,
}

impl std::fmt::Debug for Pairing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pairing")
            .field("urls", &self.urls)
            .field("png", &self.png)
            .finish_non_exhaustive()
    }
}

impl Pairing {
    /// Pick the addresses for `bind`, build the payload and QR, write the PNG into `data_dir`.
    pub fn new(bind: SocketAddr, token: &str, data_dir: &Path) -> Self {
        let ips = lan_ips(bind);
        let lan = !ips.is_empty();
        let urls: Vec<String> = if lan {
            ips.iter()
                .map(|ip| format!("http://{}", SocketAddr::new(*ip, bind.port())))
                .collect()
        } else {
            vec![sumi_runtime::bind::connect_url(bind)]
        };
        let payload = Payload {
            urls: urls.clone(),
            token: token.to_string(),
        }
        .encode();
        let code = QrCode::with_error_correction_level(payload.as_bytes(), EcLevel::L).ok();
        let qr = code.as_ref().map(half_blocks);
        let png = match &code {
            Some(c) => write_png(c, data_dir),
            None => Err("the pairing code is too long for a QR".into()),
        };
        Self {
            urls,
            lan,
            payload,
            qr,
            png,
        }
    }
}

/// Addresses a phone can reach: the bind address itself, or for a wildcard bind the private IPv4
/// addresses of real interfaces that are up (default-route interface first), then overlay VPN
/// addresses (100.64.0.0/10: Tailscale and other CGNAT overlays). Virtual VM/container adapters
/// and link-local addresses are skipped. Empty when there is none.
pub fn lan_ips(bind: SocketAddr) -> Vec<IpAddr> {
    if !bind.ip().is_unspecified() {
        return if bind.ip().is_loopback() {
            vec![]
        } else {
            vec![bind.ip()]
        };
    }
    let ifaces: Vec<(String, IpAddr)> = if_addrs::get_if_addrs()
        .unwrap_or_default()
        .into_iter()
        .filter(|i| i.is_oper_up() && !i.is_loopback())
        .map(|i| (i.name.clone(), i.ip()))
        .collect();
    rank(&ifaces, route_ip())
}

/// The local address of the default route (a UDP connect sends no packet).
fn route_ip() -> Option<IpAddr> {
    let s = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    s.connect((Ipv4Addr::new(192, 0, 2, 1), 9)).ok()?;
    s.local_addr().ok().map(|a| a.ip())
}

/// 100.64.0.0/10 (RFC 6598): Tailscale and similar overlays.
fn is_overlay(v: Ipv4Addr) -> bool {
    let o = v.octets();
    o[0] == 100 && (o[1] & 0xC0) == 64
}

/// Candidates in preference order: the route's private address, other real private addresses,
/// overlay VPN addresses; virtual adapters skipped.
fn rank(ifaces: &[(String, IpAddr)], route: Option<IpAddr>) -> Vec<IpAddr> {
    let mut c: Vec<(u8, usize, Ipv4Addr)> = ifaces
        .iter()
        .enumerate()
        .filter_map(|(i, (name, ip))| {
            let IpAddr::V4(v) = ip else { return None };
            let lower = name.to_ascii_lowercase();
            if VIRTUAL.iter().any(|n| lower.contains(n)) {
                return None;
            }
            let score = if v.is_private() && route == Some(*ip) {
                0
            } else if v.is_private() {
                1
            } else if is_overlay(*v) {
                2
            } else {
                return None;
            };
            Some((score, i, *v))
        })
        .collect();
    c.sort();
    let mut out: Vec<IpAddr> = Vec::new();
    for (_, _, v) in c {
        if !out.contains(&IpAddr::V4(v)) {
            out.push(IpAddr::V4(v));
        }
    }
    out.truncate(MAX_URLS);
    out
}

/// The QR as text: two module rows per line with half blocks; light modules (and the quiet zone)
/// are drawn, so it reads correctly as light-on-dark (and inverted on light terminals; scanners
/// with inverted support read both).
pub fn half_blocks(code: &QrCode) -> String {
    let w = code.width();
    let colors = code.to_colors();
    let n = w + 2 * QUIET;
    let light = |x: usize, y: usize| -> bool {
        if x < QUIET || y < QUIET || x >= w + QUIET || y >= w + QUIET {
            return true;
        }
        colors[(y - QUIET) * w + (x - QUIET)] == Color::Light
    };
    let mut s = String::with_capacity(n * n * 2);
    let mut y = 0;
    while y < n {
        if y > 0 {
            s.push('\n');
        }
        for x in 0..n {
            let top = light(x, y);
            let bottom = y + 1 < n && light(x, y + 1);
            s.push(match (top, bottom) {
                (true, true) => '\u{2588}',
                (true, false) => '\u{2580}',
                (false, true) => '\u{2584}',
                (false, false) => ' ',
            });
        }
        y += 2;
    }
    s
}

fn write_png(code: &QrCode, dir: &Path) -> Result<PathBuf, String> {
    let img = code
        .render::<image::Luma<u8>>()
        .quiet_zone(true)
        .module_dimensions(8, 8)
        .build();
    let path = std::path::absolute(dir.join(PNG_FILE)).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    img.save(&path)
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn payload_round_trips_and_escapes() {
        let p = Payload {
            urls: vec![
                "http://192.168.1.5:5031".into(),
                "http://10.0.0.2:5031".into(),
            ],
            token: "sumi-ab&c d%".into(),
        };
        let s = p.encode();
        assert_eq!(
            s,
            "sumi://pair?v=1&url=http%3A%2F%2F192.168.1.5%3A5031&url=http%3A%2F%2F10.0.0.2%3A5031&token=sumi-ab%26c%20d%25"
        );
        assert_eq!(Payload::parse(&s).unwrap(), p);
        // unknown parameters and surrounding whitespace are ignored
        let extra = format!(" {s}&name=pc \n");
        assert_eq!(Payload::parse(&extra).unwrap(), p);
    }

    #[test]
    fn parse_rejects_what_it_cannot_use() {
        let ok = "sumi://pair?v=1&url=http%3A%2F%2Fa%3A1&token=t";
        assert!(Payload::parse(ok).is_ok());
        for bad in [
            "http://192.168.1.5:5031",
            "sumi://pair?url=http%3A%2F%2Fa%3A1&token=t",
            "sumi://pair?v=2&url=http%3A%2F%2Fa%3A1&token=t",
            "sumi://pair?v=1&token=t",
            "sumi://pair?v=1&url=http%3A%2F%2Fa%3A1",
            "sumi://pair?v=1&url=http%3A%2F%2Fa%3A1&token=t%Z1",
        ] {
            assert!(Payload::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rank_prefers_route_then_real_then_overlay_and_skips_virtual() {
        let ifaces = vec![
            ("vEthernet (Default Switch)".to_string(), ip("172.20.192.1")),
            ("Wi-Fi".to_string(), ip("192.168.1.20")),
            ("Local Area Connection* 10".to_string(), ip("192.168.137.1")),
            ("Wi-Fi".to_string(), ip("fe80::1")),
            ("Wi-Fi 2".to_string(), ip("169.254.16.230")),
            ("Tailscale".to_string(), ip("100.64.1.101")),
            ("Ethernet".to_string(), ip("8.8.4.4")),
        ];
        assert_eq!(
            rank(&ifaces, Some(ip("192.168.137.1"))),
            vec![ip("192.168.137.1"), ip("192.168.1.20"), ip("100.64.1.101")]
        );
        assert_eq!(
            rank(&ifaces, None),
            vec![ip("192.168.1.20"), ip("192.168.137.1"), ip("100.64.1.101")]
        );
        // this PC on 2026-12-31: Wi-Fi link-local only, a Hyper-V switch, the route via Tailscale
        let offline = vec![
            ("vEthernet (Default Switch)".to_string(), ip("172.20.192.1")),
            ("Wi-Fi".to_string(), ip("169.254.16.230")),
            ("Tailscale".to_string(), ip("100.64.1.101")),
        ];
        assert_eq!(
            rank(&offline, Some(ip("100.64.1.101"))),
            vec![ip("100.64.1.101")]
        );
        assert!(rank(&offline[..2], None).is_empty());
        assert!(rank(&[], None).is_empty());
    }

    #[test]
    fn specific_bind_uses_its_own_address() {
        assert_eq!(
            lan_ips("192.168.1.9:5031".parse().unwrap()),
            vec![ip("192.168.1.9")]
        );
        assert!(lan_ips("127.0.0.1:5031".parse().unwrap()).is_empty());
    }

    #[test]
    fn half_blocks_cover_the_code_and_quiet_zone() {
        let code = QrCode::with_error_correction_level(b"sumi", EcLevel::L).unwrap();
        let t = half_blocks(&code);
        let n = code.width() + 2 * QUIET;
        let lines: Vec<&str> = t.lines().collect();
        assert_eq!(lines.len(), n.div_ceil(2));
        assert!(lines.iter().all(|l| l.chars().count() == n));
        // the top quiet rows are light: a full block line
        assert!(lines[0].chars().all(|c| c == '\u{2588}'));
    }

    #[test]
    fn png_decodes_back_to_the_payload() {
        let dir = std::env::temp_dir().join(format!("sumi-pairing-test-{}", std::process::id()));
        let p = Pairing::new(
            "192.168.1.9:5031".parse().unwrap(),
            "sumi-0123456789abcdef0123456789abcdef",
            &dir,
        );
        assert_eq!(p.urls, vec!["http://192.168.1.9:5031"]);
        assert!(p.lan);
        let path = p.png.as_ref().unwrap();
        assert!(path.is_absolute() && path.ends_with(PNG_FILE));
        let img = image::open(path).unwrap().to_luma8();
        let mut prep = rqrr::PreparedImage::prepare_from_greyscale(
            img.width() as usize,
            img.height() as usize,
            |x, y| img.get_pixel(x as u32, y as u32)[0],
        );
        let grids = prep.detect_grids();
        assert_eq!(grids.len(), 1);
        let (_, text) = grids[0].decode().unwrap();
        assert_eq!(text, p.payload);
        let back = Payload::parse(&text).unwrap();
        assert_eq!(back.token, "sumi-0123456789abcdef0123456789abcdef");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loopback_bind_falls_back_to_the_loopback_url() {
        let dir = std::env::temp_dir().join(format!("sumi-pairing-lo-{}", std::process::id()));
        let p = Pairing::new("127.0.0.1:5031".parse().unwrap(), "t", &dir);
        assert!(!p.lan);
        assert_eq!(p.urls, vec!["http://127.0.0.1:5031"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn debug_hides_the_token() {
        let dir = std::env::temp_dir().join(format!("sumi-pairing-dbg-{}", std::process::id()));
        let p = Pairing::new("10.1.2.3:1".parse().unwrap(), "secret-token", &dir);
        assert!(!format!("{p:?}").contains("secret-token"));
        let pl = Payload {
            urls: vec!["u".into()],
            token: "secret-token".into(),
        };
        assert!(!format!("{pl:?}").contains("secret-token"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
