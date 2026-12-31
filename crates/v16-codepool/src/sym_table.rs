// SPDX-License-Identifier: MIT
//! Bounded symbol and PC-to-source-location registry tied to `CodeUnit` lifecycle.
// Ref: V8 CodeMap / Linux perf jitdump — half-open [start_pc, end_pc) predecessor binary search.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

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

/// Snapshot of a live registered JIT code symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymRecord {
    pub id: u32,
    pub start_pc: u64,
    pub end_pc: u64,
    pub load_mono_ns: u64,
    pub name: String,
    pub filename: String,
    pub pc_locs: Vec<PcLoc>,
}

#[derive(Default)]
struct SymState {
    next_id: u32,
    by_start: BTreeMap<u64, Arc<SymRecord>>,
    id_to_start: BTreeMap<u32, u64>,
}

/// Mutex-protected live symbol registry; entries are removed when their `CodeUnit` drops.
#[derive(Default)]
pub struct SymTable {
    state: Mutex<SymState>,
}

impl SymTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a non-overlapping half-open `[start_pc, end_pc)` symbol range.
    pub fn register(&self, start_pc: u64, end_pc: u64, mut spec: SymSpec) -> Option<u32> {
        if start_pc == 0 || end_pc <= start_pc {
            return None;
        }
        spec.pc_locs.sort_by_key(|l| l.code_offset);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, pred)) = st.by_start.range(..=start_pc).next_back()
            && pred.end_pc > start_pc
        {
            return None;
        }
        if let Some((&succ_start, _)) = st.by_start.range(start_pc..).next()
            && end_pc > succ_start
        {
            return None;
        }
        let id = st.next_id.checked_add(1)?;
        st.next_id = id;
        st.id_to_start.insert(id, start_pc);
        st.by_start.insert(
            start_pc,
            Arc::new(SymRecord {
                id,
                start_pc,
                end_pc,
                load_mono_ns: clock_monotonic_ns(),
                name: spec.name,
                filename: spec.filename,
                pc_locs: spec.pc_locs,
            }),
        );
        Some(id)
    }

    pub fn unregister(&self, id: u32) {
        if id == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(start_pc) = st.id_to_start.remove(&id) {
            st.by_start.remove(&start_pc);
        }
    }

    pub fn live_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .by_start
            .len()
    }

    pub fn snapshot(&self) -> Vec<SymRecord> {
        let mut recs: Vec<SymRecord> = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .by_start
            .values()
            .map(|r| (**r).clone())
            .collect();
        recs.sort_by_key(|r| r.id);
        recs
    }

    /// Resolve a runtime PC inside a currently live symbol record in `O(log N + log M)`.
    pub fn lookup_pc(&self, pc: u64) -> Option<(Arc<SymRecord>, Option<PcLoc>)> {
        let rec = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let (_, found) = st.by_start.range(..=pc).next_back()?;
            if pc >= found.end_pc {
                return None;
            }
            Arc::clone(found)
        };
        let off = pc - rec.start_pc;
        let idx = rec
            .pc_locs
            .partition_point(|l| u64::from(l.code_offset) <= off);
        let loc = idx.checked_sub(1).map(|i| rec.pc_locs[i]);
        Some((rec, loc))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sym_table_id_exhaustion() {
        let tbl = SymTable::new();
        tbl.state.lock().unwrap().next_id = u32::MAX - 1;
        let last = tbl
            .register(
                0x2000,
                0x2040,
                SymSpec {
                    name: "last_id".into(),
                    filename: "t.py".into(),
                    pc_locs: vec![],
                },
            )
            .expect("u32::MAX succeeds");
        assert_eq!(last, u32::MAX);
        assert!(
            tbl.register(
                0x3000,
                0x3040,
                SymSpec {
                    name: "overflow".into(),
                    filename: "t.py".into(),
                    pc_locs: vec![],
                },
            )
            .is_none()
        );
        assert_eq!(tbl.live_count(), 1);
        assert!(tbl.lookup_pc(0x3000).is_none());
        tbl.unregister(last);
        assert_eq!(tbl.live_count(), 0);
    }
}
