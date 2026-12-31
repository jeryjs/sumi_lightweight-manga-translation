//! Memory probes without extra crates: physical RAM (total and available) and the resident set
//! of this process. Windows: GlobalMemoryStatusEx / K32GetProcessMemoryInfo; Linux/Android:
//! /proc/meminfo and /proc/self/status; elsewhere None.

/// Physical RAM in MiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ram {
    pub total_mib: u64,
    pub avail_mib: u64,
}

impl Ram {
    pub fn used_mib(&self) -> u64 {
        self.total_mib.saturating_sub(self.avail_mib)
    }
}

#[cfg(windows)]
pub fn ram() -> Option<Ram> {
    #[repr(C)]
    struct MemoryStatusEx {
        len: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page: u64,
        avail_page: u64,
        total_virt: u64,
        avail_virt: u64,
        avail_ext: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
    }
    let mut s = MemoryStatusEx {
        len: std::mem::size_of::<MemoryStatusEx>() as u32,
        load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page: 0,
        avail_page: 0,
        total_virt: 0,
        avail_virt: 0,
        avail_ext: 0,
    };
    // SAFETY: s is a properly sized MEMORYSTATUSEX with dwLength set.
    let ok = unsafe { GlobalMemoryStatusEx(&mut s) };
    (ok != 0).then_some(Ram {
        total_mib: s.total_phys / (1024 * 1024),
        avail_mib: s.avail_phys / (1024 * 1024),
    })
}

/// Resident memory (working set) of this process in MiB.
#[cfg(windows)]
pub fn process_rss_mib() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        page_faults: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged: usize,
        quota_paged: usize,
        quota_peak_non_paged: usize,
        quota_non_paged: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut Counters,
            cb: u32,
        ) -> i32;
    }
    let mut c = Counters {
        cb: std::mem::size_of::<Counters>() as u32,
        ..Counters::default()
    };
    // SAFETY: the pseudo handle of the current process needs no closing; c is a properly sized
    // PROCESS_MEMORY_COUNTERS with cb set.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (ok != 0).then_some((c.working_set / (1024 * 1024)) as u64)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn kb_field(text: &str, key: &str) -> Option<u64> {
    text.lines()
        .find(|l| l.starts_with(key))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn ram() -> Option<Ram> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    Some(Ram {
        total_mib: kb_field(&s, "MemTotal:")? / 1024,
        avail_mib: kb_field(&s, "MemAvailable:")? / 1024,
    })
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn process_rss_mib() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    Some(kb_field(&s, "VmRSS:")? / 1024)
}

#[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
pub fn ram() -> Option<Ram> {
    None
}

#[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
pub fn process_rss_mib() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(any(windows, target_os = "linux"))]
    fn probes_report_plausible_values() {
        let r = ram().expect("ram");
        assert!(r.total_mib > 0 && r.avail_mib <= r.total_mib);
        assert_eq!(r.used_mib(), r.total_mib - r.avail_mib);
        let rss = process_rss_mib().expect("rss");
        assert!(rss > 0 && rss < r.total_mib);
    }
}
