//! On-disk content-addressed blob store with an LRU size cap. Pinned blobs (owned by active jobs)
//! are never evicted; unpinned blobs are evicted oldest-access-first once the cap is exceeded.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::protocol::is_sha;

#[derive(Debug, Clone)]
pub struct PutResult {
    pub existed: bool,
    pub evicted: Vec<String>,
}

struct Entry {
    size: u64,
    last: u64,
}

#[derive(Default)]
struct Lru {
    entries: HashMap<String, Entry>,
    order: BTreeMap<u64, String>,
    pins: HashMap<String, usize>,
    tick: u64,
    total: u64,
}

pub struct BlobStore {
    dir: PathBuf,
    cap: u64,
    lru: Mutex<Lru>,
    seq: AtomicU64,
}

impl BlobStore {
    pub fn open(dir: &Path, cap: u64) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        let mut lru = Lru::default();
        let mut found: Vec<(u64, String, u64)> = Vec::new();
        for e in fs::read_dir(dir)? {
            let e = e?;
            let name = e.file_name().to_string_lossy().to_string();
            if !is_sha(&name) {
                continue;
            }
            let meta = match e.metadata() {
                Ok(m) if m.is_file() => m,
                _ => continue,
            };
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            found.push((mtime, name, meta.len()));
        }
        found.sort();
        for (_, name, size) in found {
            lru.tick += 1;
            lru.total += size;
            lru.order.insert(lru.tick, name.clone());
            lru.entries.insert(
                name,
                Entry {
                    size,
                    last: lru.tick,
                },
            );
        }
        let store = Self {
            dir: dir.to_path_buf(),
            cap,
            lru: Mutex::new(lru),
            seq: AtomicU64::new(1),
        };
        {
            let mut l = store.lru.lock().expect("blob lock");
            store.evict_locked(&mut l, Vec::new());
        }
        Ok(store)
    }

    fn path(&self, sha: &str) -> PathBuf {
        self.dir.join(sha)
    }

    pub fn contains(&self, sha: &str) -> bool {
        self.lru
            .lock()
            .expect("blob lock")
            .entries
            .contains_key(sha)
    }

    pub fn size(&self, sha: &str) -> Option<u64> {
        self.lru
            .lock()
            .expect("blob lock")
            .entries
            .get(sha)
            .map(|e| e.size)
    }

    /// (blobs, bytes, cap) of the cache now; cap 0 = unlimited.
    pub fn usage(&self) -> (usize, u64, u64) {
        let l = self.lru.lock().expect("blob lock");
        (l.entries.len(), l.total, self.cap)
    }

    fn touch(l: &mut Lru, sha: &str) -> Option<u64> {
        let prev = l.entries.get(sha)?.last;
        let tick = l.tick + 1;
        l.tick = tick;
        l.order.remove(&prev);
        l.order.insert(tick, sha.to_string());
        let e = l.entries.get_mut(sha)?;
        e.last = tick;
        Some(e.size)
    }

    /// Read a blob, updating its LRU position.
    pub fn get(&self, sha: &str) -> Option<Vec<u8>> {
        {
            let mut l = self.lru.lock().expect("blob lock");
            Self::touch(&mut l, sha)?;
        }
        match fs::read(self.path(sha)) {
            Ok(b) => Some(b),
            Err(_) => {
                self.remove_entry(sha);
                None
            }
        }
    }

    /// Read without touching LRU (used for inline patch size checks where the hash is already hot).
    pub fn peek(&self, sha: &str) -> Option<Vec<u8>> {
        fs::read(self.path(sha)).ok()
    }

    pub fn pin(&self, sha: &str) {
        let mut l = self.lru.lock().expect("blob lock");
        *l.pins.entry(sha.to_string()).or_insert(0) += 1;
    }

    pub fn unpin(&self, sha: &str) {
        let mut l = self.lru.lock().expect("blob lock");
        if let Some(n) = l.pins.get_mut(sha) {
            if *n <= 1 {
                l.pins.remove(sha);
            } else {
                *n -= 1;
            }
        }
    }

    /// Store a blob (content-addressed: an existing blob is kept untouched and just touched).
    /// `data` must hash to `sha`; callers verify uploads, internal blobs are computed.
    pub fn put(&self, sha: &str, data: &[u8]) -> io::Result<PutResult> {
        let existed = {
            let mut l = self.lru.lock().expect("blob lock");
            if l.entries.contains_key(sha) {
                Self::touch(&mut l, sha);
                true
            } else {
                false
            }
        };
        let mut evicted = Vec::new();
        if existed {
            return Ok(PutResult { existed, evicted });
        }
        // write outside the lock via a temp file, then publish atomically
        let tmp = self.dir.join(format!(
            ".{sha}.{}.{}.tmp",
            std::process::id(),
            self.seq.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&tmp, data)?;
        let size = data.len() as u64;
        let mut l = self.lru.lock().expect("blob lock");
        if l.entries.contains_key(sha) {
            drop(l);
            let _ = fs::remove_file(&tmp);
            return Ok(PutResult {
                existed: true,
                evicted,
            });
        }
        if let Err(e) = fs::rename(&tmp, self.path(sha)) {
            // Windows rename fails if the destination appeared concurrently; identical bytes
            if !self.path(sha).exists() {
                let _ = fs::remove_file(&tmp);
                return Err(e);
            }
            let _ = fs::remove_file(&tmp);
        }
        let tick = l.tick + 1;
        l.tick = tick;
        l.total += size;
        l.order.insert(tick, sha.to_string());
        l.entries
            .insert(sha.to_string(), Entry { size, last: tick });
        evicted = self.evict_locked(&mut l, Vec::new());
        Ok(PutResult { existed, evicted })
    }

    fn evict_locked(&self, l: &mut Lru, mut evicted: Vec<String>) -> Vec<String> {
        if self.cap == 0 {
            return evicted;
        }
        while l.total > self.cap {
            let victim = l
                .order
                .iter()
                .find(|(_, sha)| !l.pins.contains_key(*sha))
                .map(|(tick, sha)| (*tick, sha.clone()));
            let Some((tick, sha)) = victim else { break };
            l.order.remove(&tick);
            if let Some(e) = l.entries.remove(&sha) {
                l.total = l.total.saturating_sub(e.size);
            }
            let _ = fs::remove_file(self.path(&sha));
            evicted.push(sha);
        }
        evicted
    }

    fn remove_entry(&self, sha: &str) {
        let mut l = self.lru.lock().expect("blob lock");
        if let Some(e) = l.entries.remove(sha) {
            l.order.remove(&e.last);
            l.total = l.total.saturating_sub(e.size);
        }
        let _ = fs::remove_file(self.path(sha));
    }
}

/// Content type by file signature (HEAD/GET blobs).
pub fn mime_of(data: &[u8]) -> &'static str {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if data.starts_with(&[0xff, 0xd8, 0xff]) {
        "image/jpeg"
    } else if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        "image/webp"
    } else if data.starts_with(b"GIF8") {
        "image/gif"
    } else {
        "application/octet-stream"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("sumi-blob-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn sha_of(b: &[u8]) -> String {
        crate::protocol::sha256_hex(b)
    }

    #[test]
    fn lru_evicts_unpinned_and_respects_pins() {
        let dir = tmpdir("lru");
        let store = BlobStore::open(&dir, 10).unwrap();
        let a = b"aaaaa"; // 5 bytes
        let b = b"bbbbb";
        let (sa, sb) = (sha_of(a), sha_of(b));
        assert!(!store.put(&sa, a).unwrap().existed);
        store.pin(&sa);
        assert!(!store.put(&sb, b).unwrap().existed);
        // cap 10 fits both; add c (5) -> b is older than a? a pinned, so b evicted
        let c = b"ccccc";
        let sc = sha_of(c);
        let ev = store.put(&sc, c).unwrap().evicted;
        assert_eq!(ev, vec![sb.clone()]);
        assert!(store.get(&sa).is_some());
        assert!(store.get(&sc).is_some());
        assert!(store.get(&sb).is_none());
        store.unpin(&sa);
        // put existing does not rewrite
        assert!(store.put(&sa, a).unwrap().existed);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mime_by_signature() {
        assert_eq!(mime_of(b"\x89PNG\r\n\x1a\nxx"), "image/png");
        assert_eq!(mime_of(b"\xff\xd8\xffabc"), "image/jpeg");
        assert_eq!(mime_of(b"RIFF\x00\x00\x00\x00WEBPxx"), "image/webp");
        assert_eq!(mime_of(b"hello"), "application/octet-stream");
    }
}
