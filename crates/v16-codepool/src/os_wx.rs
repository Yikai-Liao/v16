// SPDX-License-Identifier: MIT
//! Minimal page-aligned W^X executable mapping allocator.
//!
//! - Linux: `memfd_create` + `ftruncate` + `write` + `F_SEAL_WRITE` + RX `mmap`; zero writable
//!   mappings ever exist, eliminating live RW aliases and `fork()` `VM_MAYWRITE` `EBUSY` races.
//! - macOS: `MAP_PRIVATE | MAP_ANON | MAP_JIT` with scoped `pthread_jit_write_protect_np(0/1)`.

use std::ptr;

use crate::PoolError;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *mut libc::c_void, len: usize);
}

pub(crate) fn os_page_size() -> Result<usize, PoolError> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` reads an immutable OS constant.
    let rc = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if rc <= 0 || !(rc as usize).is_power_of_two() {
        return Err(PoolError::new(format!("invalid OS page size: {rc}")));
    }
    Ok(rc as usize)
}

/// RAII wrapper around an `mmap` region unmapped automatically on drop.
struct MappedRegion {
    ptr: *mut u8,
    len: usize,
}

impl MappedRegion {
    fn from_raw(raw: *mut libc::c_void, len: usize, what: &str) -> Result<Self, PoolError> {
        if raw == libc::MAP_FAILED {
            return Err(PoolError::new(format!(
                "{what} failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(Self {
            ptr: raw.cast::<u8>(),
            len,
        })
    }

    fn unmap_inner(&mut self) -> libc::c_int {
        if !self.ptr.is_null() && self.len > 0 {
            let ptr = std::mem::replace(&mut self.ptr, ptr::null_mut());
            // SAFETY: `ptr..ptr+self.len` was returned by `mmap` in this address space
            // (or inherited per-`mm_struct` across `fork()`) and is unmapped once.
            return unsafe { libc::munmap(ptr.cast(), self.len) };
        }
        0
    }
}

impl Drop for MappedRegion {
    fn drop(&mut self) {
        let _ = self.unmap_inner();
    }
}

/// Immutable sealed RX-only executable mapping.
pub(crate) struct WxMapping {
    rx: MappedRegion,
    code_len: usize,
}

// SAFETY: Once sealed, `rx` points to immutable executable memory with no writable alias.
unsafe impl Send for WxMapping {}
// SAFETY: Shared references only read immutable RX bytes or execute them.
unsafe impl Sync for WxMapping {}

impl WxMapping {
    pub(crate) fn seal(bytes: &[u8]) -> Result<Self, PoolError> {
        if bytes.is_empty() {
            return Err(PoolError::new("refusing zero-length code allocation"));
        }
        let mask = os_page_size()? - 1;
        let map_len = bytes
            .len()
            .checked_add(mask)
            .map(|n| n & !mask)
            .ok_or_else(|| PoolError::new("code length overflow while rounding to OS page size"))?;
        seal_platform(bytes, map_len)
    }

    pub(crate) fn rx_ptr(&self) -> *const u8 {
        self.rx.ptr.cast_const()
    }

    pub(crate) fn code_len(&self) -> usize {
        self.code_len
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.rx.ptr` is readable, aligned, and immutable for `self.code_len` bytes.
        unsafe { std::slice::from_raw_parts(self.rx.ptr.cast_const(), self.code_len) }
    }
}

#[cfg(target_os = "linux")]
struct OwnedFd(libc::c_int);

#[cfg(target_os = "linux")]
impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            // SAFETY: `self.0` is an exclusively owned open file descriptor.
            unsafe { libc::close(self.0) };
        }
    }
}

#[cfg(target_os = "linux")]
fn seal_platform(bytes: &[u8], map_len: usize) -> Result<WxMapping, PoolError> {
    let flags = libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING;
    let len_off =
        libc::off_t::try_from(map_len).map_err(|_| PoolError::new("mapping size exceeds off_t"))?;
    // SAFETY: `c"v16_jit"` is NUL-terminated; when `memfd_create` succeeds, `ftruncate` sizes
    // the freshly created writable memfd before `fd` is wrapped in `OwnedFd` right below.
    let (raw_fd, trunc_rc) = unsafe {
        let raw = libc::memfd_create(c"v16_jit".as_ptr(), flags);
        let rc = if raw >= 0 {
            libc::ftruncate(raw, len_off)
        } else {
            0
        };
        (raw, rc)
    };
    if raw_fd < 0 {
        return Err(PoolError::new(format!(
            "memfd_create failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    let fd = OwnedFd(raw_fd);
    if trunc_rc != 0 {
        return Err(PoolError::new(format!(
            "ftruncate failed: {}",
            std::io::Error::last_os_error()
        )));
    }

    // Write directly via `write()` so zero RW `mmap` (and zero `VM_MAYWRITE` VMA) ever exists.
    // Concurrent `fork()` therefore cannot inherit a writable mapping that makes `F_ADD_SEALS` EBUSY.
    let mut written = 0usize;
    while written < bytes.len() {
        // SAFETY: `fd.0` is an open writable memfd sized `map_len >= bytes.len()` and
        // `bytes[written..]` is valid readable memory.
        let rc = unsafe {
            libc::write(
                fd.0,
                bytes.as_ptr().add(written).cast(),
                bytes.len() - written,
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(PoolError::new(format!("memfd write failed: {err}")));
        }
        if rc == 0 {
            return Err(PoolError::new("memfd write returned 0 bytes"));
        }
        written += rc as usize;
    }

    // Seal BEFORE mapping RX so `VM_MAYWRITE` is clear on the subsequent RX mapping (else EBUSY).
    let seals = libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;
    // SAFETY: `fd.0` was created with `MFD_ALLOW_SEALING` and has zero active mappings; on success
    // we map the sealed `fd.0` as immutable RX sized `map_len`, wrapped immediately in `MappedRegion`.
    let (seal_rc, rx_raw) = unsafe {
        let rc = libc::fcntl(fd.0, libc::F_ADD_SEALS, seals);
        #[allow(
            clippy::disallowed_methods,
            reason = "sole Linux sealed-memfd RX mapping site"
        )]
        let raw = if rc == 0 {
            libc::mmap(
                ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_EXEC,
                libc::MAP_SHARED,
                fd.0,
                0,
            )
        } else {
            libc::MAP_FAILED
        };
        (rc, raw)
    };
    if seal_rc != 0 {
        return Err(PoolError::new(format!(
            "fcntl(F_ADD_SEALS) failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    let rx = MappedRegion::from_raw(rx_raw, map_len, "mmap RX")?;
    flush_icache(rx.ptr, bytes.len());

    Ok(WxMapping {
        rx,
        code_len: bytes.len(),
    })
}

#[cfg(target_os = "macos")]
struct JitWriteGuard;

#[cfg(target_os = "macos")]
impl JitWriteGuard {
    fn enter() -> Self {
        // SAFETY: Switches the calling thread's MAP_JIT pages to writable.
        unsafe { pthread_jit_write_protect_np(0) };
        Self
    }
}

#[cfg(target_os = "macos")]
impl Drop for JitWriteGuard {
    fn drop(&mut self) {
        // SAFETY: Restores the calling thread's MAP_JIT pages to execute-only.
        unsafe { pthread_jit_write_protect_np(1) };
    }
}

#[cfg(target_os = "macos")]
fn seal_platform(bytes: &[u8], map_len: usize) -> Result<WxMapping, PoolError> {
    // SAFETY: Allocates an anonymous MAP_JIT region sized `map_len` on Darwin,
    // immediately wrapped in `MappedRegion`.
    let raw = unsafe {
        #[allow(
            clippy::disallowed_methods,
            reason = "sole macOS MAP_JIT W^X mapping site"
        )]
        let ptr = libc::mmap(
            ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
            -1,
            0,
        );
        ptr
    };
    let rx = MappedRegion::from_raw(raw, map_len, "mmap MAP_JIT")?;
    {
        let _write = JitWriteGuard::enter();
        // SAFETY: `JitWriteGuard` enabled writes on `rx.ptr` for `map_len >= bytes.len()`.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), rx.ptr, bytes.len()) };
    }
    // SAFETY: `rx.ptr` is valid for `bytes.len()` bytes with execute mode restored.
    unsafe { sys_icache_invalidate(rx.ptr.cast(), bytes.len()) };
    Ok(WxMapping {
        rx,
        code_len: bytes.len(),
    })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn seal_platform(_bytes: &[u8], _map_len: usize) -> Result<WxMapping, PoolError> {
    Err(PoolError::new("unsupported OS for W^X executable mapping"))
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn flush_icache(rx: *const u8, len: usize) {
    if rx.is_null() || len == 0 {
        return;
    }
    // SAFETY: Cleans D-cache to PoU (`dc cvau`, EL0 read-permitted) and invalidates I-cache
    // (`ic ivau`) over `[rx, rx + len)` using line sizes from `ctr_el0`.
    unsafe {
        let ctr: u64;
        core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
        let (dline, iline) = (4usize << ((ctr >> 16) & 0xF), 4usize << (ctr & 0xF));
        let start = rx as usize;
        let end = start.saturating_add(len);
        let mut p = start & !(dline - 1);
        while p < end {
            core::arch::asm!("dc cvau, {}", in(reg) p, options(nostack, preserves_flags));
            p += dline;
        }
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        let mut q = start & !(iline - 1);
        while q < end {
            core::arch::asm!("ic ivau, {}", in(reg) q, options(nostack, preserves_flags));
            q += iline;
        }
        core::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }
}

#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
fn flush_icache(_rx: *const u8, _len: usize) {}
