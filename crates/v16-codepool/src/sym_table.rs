// SPDX-License-Identifier: MIT
//! Thread-safe symbol and PC-to-source-location registry for JIT code units.

use std::sync::Mutex;

/// Maps one emitted machine-code offset to a source line and optional bytecode offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcLoc {
    pub code_offset: u32,
    pub lineno: u32,
    pub bc_offset: u32,
}

/// Symbol metadata supplied when registering a code unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymSpec {
    pub name: String,
    pub filename: String,
    pub pc_locs: Vec<PcLoc>,
}

/// Snapshot of a registered JIT code symbol and its lifecycle timestamps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymRecord {
    pub id: u32,
    pub start_pc: u64,
    pub end_pc: u64,
    pub load_mono_ns: u64,
    pub unload_mono_ns: Option<u64>,
    pub name: String,
    pub filename: String,
    pub pc_locs: Vec<PcLoc>,
}

#[derive(Default)]
struct SymState {
    records: Vec<SymRecord>,
    live_count: usize,
}

/// Mutex-protected symbol registry mirroring V16's profiler/debugger export contract.
#[derive(Default)]
pub struct SymTable {
    state: Mutex<SymState>,
}

impl SymTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&self, start_pc: u64, end_pc: u64, spec: SymSpec) -> Option<u32> {
        if start_pc == 0 || end_pc <= start_pc {
            return None;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let id = u32::try_from(st.records.len().checked_add(1)?).ok()?;
        st.records.push(SymRecord {
            id,
            start_pc,
            end_pc,
            load_mono_ns: clock_monotonic_ns(),
            unload_mono_ns: None,
            name: spec.name,
            filename: spec.filename,
            pc_locs: spec.pc_locs,
        });
        st.live_count += 1;
        Some(id)
    }

    pub fn mark_unloaded(&self, id: u32) {
        if id == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let idx = (id - 1) as usize;
        if let Some(rec) = st.records.get_mut(idx)
            && rec.unload_mono_ns.is_none()
        {
            let ts = clock_monotonic_ns();
            rec.unload_mono_ns = Some(ts.max(1));
            st.live_count = st.live_count.saturating_sub(1);
        }
    }

    pub fn live_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).live_count
    }

    pub fn snapshot(&self) -> Vec<SymRecord> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .records
            .clone()
    }

    /// Resolve a runtime PC inside a currently live symbol record to its closest preceding `PcLoc`.
    pub fn lookup_pc(&self, pc: u64) -> Option<(SymRecord, Option<PcLoc>)> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let rec = st
            .records
            .iter()
            .rev()
            .find(|r| r.unload_mono_ns.is_none() && pc >= r.start_pc && pc < r.end_pc)?;
        let off = u32::try_from(pc - rec.start_pc).ok()?;
        let loc = rec
            .pc_locs
            .iter()
            .filter(|l| l.code_offset <= off)
            .max_by_key(|l| l.code_offset)
            .copied();
        Some((rec.clone(), loc))
    }
}

fn clock_monotonic_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid writable `timespec` for the duration of `clock_gettime`.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc == 0 {
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    } else {
        0
    }
}
