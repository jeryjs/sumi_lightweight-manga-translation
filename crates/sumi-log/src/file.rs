//! Size-rotated log file: <name> and one backup <name>.1.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub struct Rotating {
    path: PathBuf,
    max: u64,
    len: u64,
    file: File,
}

fn backup(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".1");
    PathBuf::from(s)
}

impl Rotating {
    pub fn open(path: PathBuf, max: u64) -> io::Result<Self> {
        if let Some(d) = path.parent() {
            fs::create_dir_all(d)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            path,
            max,
            len,
            file,
        })
    }

    fn rotate(&mut self) -> io::Result<()> {
        let old = backup(&self.path);
        let _ = fs::remove_file(&old);
        fs::rename(&self.path, &old)?;
        self.file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.path)?;
        self.len = 0;
        Ok(())
    }
}

impl Write for Rotating {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.len > 0 && self.len + buf.len() as u64 > self.max {
            self.rotate()?;
        }
        let n = self.file.write(buf)?;
        self.len += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotates_into_one_backup() {
        let dir = std::env::temp_dir().join(format!("sumi-log-rot-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("sumi.log");
        let mut f = Rotating::open(path.clone(), 100).unwrap();
        for i in 0..3 {
            f.write_all(format!("{i}{}\n", "x".repeat(58)).as_bytes())
                .unwrap();
        }
        // 60-byte lines, 100-byte cap: each write after the first rotates
        assert!(fs::read_to_string(&path).unwrap().starts_with('2'));
        assert!(fs::read_to_string(backup(&path)).unwrap().starts_with('1'));
        drop(f);
        let f = Rotating::open(path.clone(), 100).unwrap();
        assert_eq!(f.len, 60);
        drop(f);
        fs::remove_dir_all(&dir).unwrap();
    }
}
