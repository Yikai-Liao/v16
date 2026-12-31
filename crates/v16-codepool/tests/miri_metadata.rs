// SPDX-License-Identifier: MIT
//! Pure-Rust Miri strict-provenance smoke tests for `SymTable` and DWARF `.eh_frame` encoding.

use std::sync::Arc;
use std::thread;

use v16_codepool::{
    CodePool, PcLoc, PrologueCfi, SavedReg, SymSpec, SymTable, build_eh_frame_bytes,
};

#[test]
fn sym_table_register_lookup_drop() {
    let tbl = SymTable::new();
    assert_eq!(tbl.live_count(), 0);
    assert!(
        tbl.register(
            0,
            64,
            SymSpec {
                name: "zero".into(),
                filename: "f.py".into(),
                pc_locs: vec![],
            }
        )
        .is_none()
    );

    let id = tbl
        .register(
            0x1000,
            0x1040,
            SymSpec {
                name: "hot_loop".into(),
                filename: "mod.py".into(),
                pc_locs: vec![
                    PcLoc {
                        code_offset: 0,
                        lineno: 10,
                        bc_offset: 0,
                    },
                    PcLoc {
                        code_offset: 16,
                        lineno: 11,
                        bc_offset: 4,
                    },
                ],
            },
        )
        .expect("register");
    assert_eq!(tbl.live_count(), 1);
    assert_eq!(tbl.snapshot().len(), 1);

    let (rec, loc) = tbl.lookup_pc(0x1018).expect("lookup hit");
    assert_eq!(rec.id, id);
    assert_eq!(loc.expect("loc").lineno, 11);
    assert!(tbl.lookup_pc(0x1040).is_none());

    tbl.unregister(id);
    assert_eq!(tbl.live_count(), 0);
    assert!(tbl.lookup_pc(0x1018).is_none());
}

#[test]
fn sym_table_concurrent_reg_unreg() {
    let tbl = Arc::new(SymTable::new());
    let handles: Vec<_> = (0u64..2)
        .map(|tid| {
            let t = Arc::clone(&tbl);
            thread::spawn(move || {
                let base = 0x4000 + tid * 0x1000;
                let id = t
                    .register(
                        base,
                        base + 0x40,
                        SymSpec {
                            name: format!("fn_{tid}"),
                            filename: "mt.py".into(),
                            pc_locs: vec![],
                        },
                    )
                    .expect("register");
                assert!(t.lookup_pc(base + 8).is_some());
                t.unregister(id);
            })
        })
        .collect();
    for h in handles {
        h.join().expect("join");
    }
    assert_eq!(tbl.live_count(), 0);
}

#[test]
fn eh_frame_encodes_saved_regs() {
    let cfi = PrologueCfi {
        frame_size: 64,
        cfa_reg: Some(6),
        saved_regs: vec![
            SavedReg {
                dwarf_reg: 6,
                cfa_offset: -16,
            },
            SavedReg {
                dwarf_reg: 3,
                cfa_offset: -24,
            },
        ],
        prolog_end_offset: 16,
    };
    let bytes = build_eh_frame_bytes(0x2000, 128, Some(&cfi)).expect("eh_frame");
    assert!(bytes.len() >= 24);
    assert_eq!(&bytes[bytes.len() - 4..], &[0, 0, 0, 0]);
}

#[test]
fn codepool_empty_stats_zero() {
    let pool = CodePool::new();
    let st = pool.stats();
    assert_eq!(st.active_units, 0);
    assert_eq!(st.reclaimed_units, 0);
    assert_eq!(st.live_syms, 0);
}

#[test]
fn sym_table_half_open_overlap() {
    let tbl = SymTable::new();
    let id1 = tbl
        .register(
            0x1000,
            0x1040,
            SymSpec {
                name: "alpha".into(),
                filename: "a.py".into(),
                pc_locs: vec![
                    PcLoc {
                        code_offset: 16,
                        lineno: 22,
                        bc_offset: 8,
                    },
                    PcLoc {
                        code_offset: 4,
                        lineno: 19,
                        bc_offset: 0,
                    },
                    PcLoc {
                        code_offset: 4,
                        lineno: 20,
                        bc_offset: 2,
                    },
                ],
            },
        )
        .expect("register alpha");
    let _id2 = tbl
        .register(
            0x1040,
            0x1080,
            SymSpec {
                name: "beta".into(),
                filename: "b.py".into(),
                pc_locs: vec![],
            },
        )
        .expect("register adjacent beta");

    // Reject overlapping half-open ranges on predecessor, interior, and successor boundaries.
    for (bad_s, bad_e) in [(0x0ff0, 0x1001), (0x1010, 0x1020), (0x103f, 0x1050)] {
        assert!(
            tbl.register(
                bad_s,
                bad_e,
                SymSpec {
                    name: "overlap".into(),
                    filename: "x.py".into(),
                    pc_locs: vec![],
                }
            )
            .is_none(),
            "expected overlap rejection for [{bad_s:#x}, {bad_e:#x})"
        );
    }

    assert_eq!(tbl.lookup_pc(0x1003).expect("prologue").1, None);
    assert_eq!(
        tbl.lookup_pc(0x1004).expect("first loc").1.unwrap().lineno,
        20
    );
    assert_eq!(
        tbl.lookup_pc(0x1018).expect("second loc").1.unwrap().lineno,
        22
    );
    assert_eq!(tbl.lookup_pc(0x103f).expect("alpha end-1").0.name, "alpha");
    assert_eq!(tbl.lookup_pc(0x1040).expect("beta start").0.name, "beta");
    assert!(tbl.lookup_pc(0x1080).is_none());

    // Unregistering frees the half-open range for reuse.
    tbl.unregister(id1);
    assert!(
        tbl.register(
            0x1000,
            0x1040,
            SymSpec {
                name: "alpha_reused".into(),
                filename: "a.py".into(),
                pc_locs: vec![],
            }
        )
        .is_some()
    );
}
