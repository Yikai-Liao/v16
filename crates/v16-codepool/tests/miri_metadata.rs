// SPDX-License-Identifier: MIT
//! Pure-Rust Miri strict-provenance tests for `SymTable`, DWARF `.eh_frame`, and empty `CodePool`
//! stats. OS-backed `CodeUnit`/`WxMapping` slices rely on syscalls covered in `codepool_verify.rs`.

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
    let end_hit = tbl.lookup_pc(0x1040);
    assert!(
        end_hit.is_none(),
        "expected no symbol at exclusive end 0x1040, got {end_hit:?}"
    );

    tbl.unregister(id);
    assert_eq!(tbl.live_count(), 0);
    let stale_hit = tbl.lookup_pc(0x1018);
    assert!(
        stale_hit.is_none(),
        "expected no symbol at 0x1018 after unregister({id}), got {stale_hit:?}"
    );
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
                let hit = t.lookup_pc(base + 8);
                assert!(
                    hit.is_some(),
                    "concurrent lookup miss: tid={tid} id={id} base={base:#x} pc={:#x}",
                    base + 8
                );
                t.unregister(id);
            })
        })
        .collect();
    for h in handles {
        h.join().expect("join");
    }
    assert_eq!(tbl.live_count(), 0);
}

fn read_uleb128(data: &[u8], pos: &mut usize) -> u64 {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = data[*pos];
        *pos += 1;
        val |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return val;
        }
        shift += 7;
    }
}

fn read_sleb128(data: &[u8], pos: &mut usize) -> i64 {
    let mut val = 0i64;
    let mut shift = 0u32;
    loop {
        let byte = data[*pos];
        *pos += 1;
        val |= i64::from(byte & 0x7f) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            if shift < 64 && (byte & 0x40) != 0 {
                val |= !0i64 << shift;
            }
            return val;
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct CfaState {
    reg: Option<u64>,
    offset: Option<u64>,
}

fn eval_cfi_stream(
    insns: &[u8],
    rx_addr: u64,
    code_align: u64,
    data_align: i64,
    cfa: &mut CfaState,
    cfa_events: &mut Vec<(u64, CfaState)>,
    saved: &mut Vec<(u64, u64, i64)>,
) {
    let mut r = 0usize;
    let mut pc_offset = 0u64;
    while r < insns.len() {
        let op = insns[r];
        r += 1;
        match op {
            0x00 => {} // DW_CFA_nop
            0x01 => {
                // DW_CFA_set_loc
                let target = u64::from_ne_bytes(insns[r..r + 8].try_into().unwrap());
                r += 8;
                pc_offset = target.checked_sub(rx_addr).unwrap_or_else(|| {
                    panic!("DW_CFA_set_loc {target:#x} below rx_addr {rx_addr:#x}")
                });
            }
            0x02 => {
                // DW_CFA_advance_loc1
                pc_offset += u64::from(insns[r]) * code_align;
                r += 1;
            }
            0x03 => {
                // DW_CFA_advance_loc2
                let delta = u16::from_ne_bytes(insns[r..r + 2].try_into().unwrap());
                pc_offset += u64::from(delta) * code_align;
                r += 2;
            }
            0x04 => {
                // DW_CFA_advance_loc4
                let delta = u32::from_ne_bytes(insns[r..r + 4].try_into().unwrap());
                pc_offset += u64::from(delta) * code_align;
                r += 4;
            }
            0x0c => {
                // DW_CFA_def_cfa
                cfa.reg = Some(read_uleb128(insns, &mut r));
                cfa.offset = Some(read_uleb128(insns, &mut r));
                cfa_events.push((pc_offset, *cfa));
            }
            0x0d => {
                // DW_CFA_def_cfa_register
                cfa.reg = Some(read_uleb128(insns, &mut r));
                cfa_events.push((pc_offset, *cfa));
            }
            0x0e => {
                // DW_CFA_def_cfa_offset
                cfa.offset = Some(read_uleb128(insns, &mut r));
                cfa_events.push((pc_offset, *cfa));
            }
            0x40..=0x7f => {
                // DW_CFA_advance_loc
                pc_offset += u64::from(op & 0x3f) * code_align;
            }
            0x80..=0xbf => {
                let reg = u64::from(op & 0x3f);
                let fact = read_uleb128(insns, &mut r) as i64;
                saved.push((pc_offset, reg, fact * data_align));
            }
            0x05 => {
                let reg = read_uleb128(insns, &mut r);
                let fact = read_uleb128(insns, &mut r) as i64;
                saved.push((pc_offset, reg, fact * data_align));
            }
            0x11 => {
                let reg = read_uleb128(insns, &mut r);
                let fact = read_sleb128(insns, &mut r);
                saved.push((pc_offset, reg, fact * data_align));
            }
            other => panic!("unexpected DW_CFA opcode {other:#x} in CFI stream {insns:02x?}"),
        }
    }
}

struct DecodedFde {
    version: u8,
    cfa_events: Vec<(u64, CfaState)>,
    saved: Vec<(u64, u64, i64)>,
}

fn decode_fde_unwind(eh_frame: &[u8], rx_addr: u64, code_len: u64) -> DecodedFde {
    let cie_len = u32::from_ne_bytes(eh_frame[0..4].try_into().unwrap()) as usize;
    assert!(
        cie_len > 0 && cie_len != u32::MAX as usize,
        "invalid cie_len={cie_len}"
    );
    let cie_id = u32::from_ne_bytes(eh_frame[4..8].try_into().unwrap());
    assert_eq!(cie_id, 0, "expected CIE id 0, got {cie_id}");
    let cie_end = 4 + cie_len;
    let version = eh_frame[8];
    let mut p = 9;
    let aug_start = p;
    while eh_frame[p] != 0 {
        p += 1;
    }
    let aug = &eh_frame[aug_start..p];
    p += 1;
    let code_align = read_uleb128(eh_frame, &mut p);
    let data_align = read_sleb128(eh_frame, &mut p);
    // DWARF v1 .eh_frame stores return_address_register as a single u8.
    let _ret_reg = if version == 1 {
        let b = u64::from(eh_frame[p]);
        p += 1;
        b
    } else {
        read_uleb128(eh_frame, &mut p)
    };
    if aug.first() == Some(&b'z') {
        let aug_len = read_uleb128(eh_frame, &mut p) as usize;
        p += aug_len;
    }
    let mut cfa = CfaState::default();
    let mut cfa_events = Vec::new();
    let mut cie_saved = Vec::new();
    eval_cfi_stream(
        &eh_frame[p..cie_end],
        rx_addr,
        code_align,
        data_align,
        &mut cfa,
        &mut cfa_events,
        &mut cie_saved,
    );

    let fde_start = cie_end;
    let fde_len =
        u32::from_ne_bytes(eh_frame[fde_start..fde_start + 4].try_into().unwrap()) as usize;
    let fde_end = fde_start + 4 + fde_len;
    assert_eq!(
        fde_end + 4,
        eh_frame.len(),
        "expected trailing 4-byte terminator"
    );
    assert_eq!(
        &eh_frame[fde_end..],
        &[0, 0, 0, 0],
        "bad .eh_frame terminator"
    );

    // Skip FDE CIE pointer (4), verify initial_location (8) and address_range (8).
    let mut q = fde_start + 4 + 4;
    let init_loc = u64::from_ne_bytes(eh_frame[q..q + 8].try_into().unwrap());
    q += 8;
    let addr_range = u64::from_ne_bytes(eh_frame[q..q + 8].try_into().unwrap());
    q += 8;
    assert_eq!(
        (init_loc, addr_range),
        (rx_addr, code_len),
        "FDE range mismatch: got ({init_loc:#x}, {addr_range}), expected ({rx_addr:#x}, {code_len})"
    );
    if aug.first() == Some(&b'z') {
        let aug_len = read_uleb128(eh_frame, &mut q) as usize;
        q += aug_len;
    }
    let mut saved = Vec::new();
    eval_cfi_stream(
        &eh_frame[q..fde_end],
        rx_addr,
        code_align,
        data_align,
        &mut cfa,
        &mut cfa_events,
        &mut saved,
    );
    DecodedFde {
        version,
        cfa_events,
        saved,
    }
}

#[test]
fn eh_frame_encodes_saved_regs() {
    let rx_addr = 0x2000u64;
    let code_len = 128usize;
    let prolog_end = 16u32;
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
        prolog_end_offset: prolog_end,
    };
    let bytes = build_eh_frame_bytes(rx_addr, code_len, Some(&cfi)).expect("eh_frame");
    let decoded = decode_fde_unwind(&bytes, rx_addr, code_len as u64);
    assert_eq!(
        decoded.version, 1,
        "expected DWARF v1 CIE, got v{}",
        decoded.version
    );
    let effective_cfa = decoded
        .cfa_events
        .iter()
        .rfind(|(off, _)| *off <= u64::from(prolog_end))
        .map(|(_, state)| *state);
    assert_eq!(
        effective_cfa,
        Some(CfaState {
            reg: Some(6),
            offset: Some(16),
        }),
        "CFA active at pc_offset<={prolog_end} mismatch: got={effective_cfa:?}, cfa_events={:?}, saved={:?}, bytes={bytes:02x?}",
        decoded.cfa_events,
        decoded.saved
    );
    let at_prolog_end: Vec<(u64, i64)> = decoded
        .saved
        .iter()
        .filter(|(off, _, _)| *off <= u64::from(prolog_end))
        .map(|(_, reg, cfa_off)| (*reg, *cfa_off))
        .collect();
    assert_eq!(
        at_prolog_end,
        vec![(6, -16), (3, -24)],
        "saved regs active at pc_offset<={prolog_end} mismatch: active={at_prolog_end:?}, all={:?}, cfa_events={:?}, bytes={bytes:02x?}",
        decoded.saved,
        decoded.cfa_events
    );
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
