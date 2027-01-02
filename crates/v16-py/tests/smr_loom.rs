// SPDX-License-Identifier: MIT
//! Exhaustive weak-memory model checks (`loom`) for V16's hot-epoch publication & SMR teardown.
//!
//! Models `PublishedSpec::retired`, `g_hot_epoch`, `hot_put`, `retire_stale_in_record`, and
//! `PublishedHandle::drop` under Acquire/Release reorderings (ARM64-equivalent) plus `seize`'s
//! `membarrier::heavy()` (`SeqCst`) synchronization between `enter` and `try_retire`.

use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use loom::thread;

#[derive(Default)]
struct ModelState {
    global_epoch: AtomicU64,
    slot_epoch: AtomicU64,
    slot_spec: AtomicU64, // 0 = empty, 1 = spec A, 2 = spec B
    a_retired: AtomicU64,
    a_reclaimed: AtomicBool,
    b_retired: AtomicU64,
    b_reclaimed: AtomicBool,
    reader_active: AtomicBool,
}

impl ModelState {
    fn new(epoch: u64, slot_spec: u64) -> Self {
        Self {
            global_epoch: AtomicU64::new(epoch),
            slot_epoch: AtomicU64::new(epoch),
            slot_spec: AtomicU64::new(slot_spec),
            ..Self::default()
        }
    }

    fn reader_check(&self) -> (bool, u64) {
        self.reader_active.store(true, Ordering::Release);
        // Matches seize::Collector::enter() ordering against membarrier::heavy().
        fence(Ordering::SeqCst);
        let ge = self.global_epoch.load(Ordering::Acquire);
        let se = self.slot_epoch.load(Ordering::Acquire);
        let spec = self.slot_spec.load(Ordering::Acquire);
        let mut saw_uaf = false;
        let mut observed_live = 0u64;
        if se == ge && spec == 1 {
            if self.a_reclaimed.load(Ordering::Acquire) {
                saw_uaf = true;
            } else if self.a_retired.load(Ordering::Acquire) == 0 {
                observed_live = 1;
            }
        } else if se == ge && spec == 2 {
            if self.b_reclaimed.load(Ordering::Acquire) {
                saw_uaf = true;
            } else if self.b_retired.load(Ordering::Acquire) == 0 {
                observed_live = 2;
            }
        }
        self.reader_active.store(false, Ordering::Release);
        (saw_uaf, observed_live)
    }

    fn reclaim_a_if_quiet(&self) {
        // Matches seize::raw::Collector::try_retire() heavy barrier before scanning reservations.
        fence(Ordering::SeqCst);
        if !self.reader_active.load(Ordering::Acquire) {
            self.a_reclaimed.store(true, Ordering::Release);
        }
    }
}

#[test]
fn publish_retire_epoch_ordering() {
    loom::model(|| {
        let st = Arc::new(ModelState::new(1, 1));
        let st_r = Arc::clone(&st);
        let reader = thread::spawn(move || st_r.reader_check());
        let writer = thread::spawn(move || {
            // retire_stale_in_record + PublishedHandle::drop: mark retired, bump epoch, then retire.
            st.a_retired.store(1, Ordering::Release);
            st.global_epoch.fetch_add(1, Ordering::Release);
            st.reclaim_a_if_quiet();
        });
        let (saw_uaf, _) = reader.join().expect("reader");
        writer.join().expect("writer");
        assert!(!saw_uaf, "reader observed reclaimed spec A");
    });
}

#[test]
fn hot_put_race_hidden_by_bump() {
    loom::model(|| {
        let st = Arc::new(ModelState::new(2, 0));
        let st_r = Arc::clone(&st);
        let writer = thread::spawn(move || {
            // Stale Arc finishes hot_put with post-eviction epoch 2, then drops final Arc.
            let ge = st.global_epoch.load(Ordering::Acquire);
            st.slot_spec.store(1, Ordering::Release);
            st.slot_epoch.store(ge, Ordering::Release);
            // PublishedHandle::drop unconditionally marks retired and bumps g_hot_epoch (2 -> 3)
            // strictly before calling seize::Collector::retire.
            st.a_retired.store(1, Ordering::Release);
            st.global_epoch.fetch_add(1, Ordering::Release);
            st.reclaim_a_if_quiet();
        });
        let reader = thread::spawn(move || st_r.reader_check());
        let (saw_uaf, _) = reader.join().expect("reader");
        writer.join().expect("writer");
        assert!(!saw_uaf, "racing hot_put exposed reclaimed spec A");
    });
}

#[test]
fn sibling_spec_stays_visible() {
    let saw_b = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_b_flag = std::sync::Arc::clone(&saw_b);
    loom::model(move || {
        let st = Arc::new(ModelState::new(1, 1));
        let st_r = Arc::clone(&st);
        let writer = thread::spawn(move || {
            // Partial retire evicts spec A, bumps epoch (1 -> 2), then republishes live sibling B.
            // Publish payload (`slot_spec`) strictly before `slot_epoch` (Release), matching the
            // S5d lock-free slot-publish invariant (GIL serializes `v16_hot_put` today).
            st.a_retired.store(1, Ordering::Release);
            let next_ge = st.global_epoch.fetch_add(1, Ordering::Release) + 1;
            st.reclaim_a_if_quiet();
            st.slot_spec.store(2, Ordering::Release);
            st.slot_epoch.store(next_ge, Ordering::Release);
        });
        let reader = thread::spawn(move || st_r.reader_check());
        let (saw_uaf, live) = reader.join().expect("reader");
        writer.join().expect("writer");
        assert!(!saw_uaf, "reader observed reclaimed spec A");
        if live == 2 {
            saw_b_flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    assert!(
        saw_b.load(std::sync::atomic::Ordering::Relaxed),
        "sibling spec B was never observed live after retiring A"
    );
}

#[test]
fn retire_before_bump_bug_caught() {
    let saw_any_uaf = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = std::sync::Arc::clone(&saw_any_uaf);
    loom::model(move || {
        let st = Arc::new(ModelState::new(1, 1));
        let st_r = Arc::clone(&st);
        let writer = thread::spawn(move || {
            // Planted P1-1 bug: reclaim BEFORE marking retired or bumping global_epoch.
            st.reclaim_a_if_quiet();
            st.global_epoch.fetch_add(1, Ordering::Release);
        });
        let reader = thread::spawn(move || st_r.reader_check());
        let (saw_uaf, _) = reader.join().expect("reader");
        writer.join().expect("writer");
        if saw_uaf {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    assert!(
        saw_any_uaf.load(std::sync::atomic::Ordering::Relaxed),
        "loom failed to detect planted retire-before-bump UAF"
    );
}
