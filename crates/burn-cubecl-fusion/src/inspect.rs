//! Test-only introspection into launch-level decisions.
//!
//! Some launch decisions — like whether a fused kernel wrote its output in-place into an
//! input buffer — produce identical results either way, so value-based tests cannot catch
//! a silent regression. The counters here make those decisions observable.
//!
//! In-place counters are process-global: concurrent tests on the same process all increment them.
//! Assert on deltas (`>= n`), or serialize the test (e.g. `#[serial]`) when asserting that
//! a counter did *not* move.

use burn_std::id::StreamId;
use core::sync::atomic::{AtomicU64, Ordering};
use std::{
    collections::HashMap,
    sync::{LazyLock, Mutex},
};

static INPLACE_ALIAS_COUNT: AtomicU64 = AtomicU64::new(0);

/// The number of fused-kernel outputs planned to alias (reuse) an input buffer instead
/// of allocating their own, since process start.
///
/// Counted at plan time: a plan whose execution later fails and rolls back still
/// increments the counter, so treat it as an upper bound on executed aliases.
pub fn inplace_alias_count() -> u64 {
    INPLACE_ALIAS_COUNT.load(Ordering::Relaxed)
}

pub(crate) fn record_inplace_alias() {
    INPLACE_ALIAS_COUNT.fetch_add(1, Ordering::Relaxed);
}

/// Number of trace outputs written by a successful launch.
#[derive(Debug, PartialEq, Eq)]
pub enum TraceWrites {
    /// Only ordinary trace outputs.
    Ordinary(usize),
    /// The runner also writes its own output bindings.
    External(usize),
}

static TRACE_WRITES: LazyLock<Mutex<HashMap<StreamId, Vec<TraceWrites>>>> =
    LazyLock::new(Default::default);

/// Track successful launches on a stream. Call the returned function after synchronizing.
pub fn inspect_trace_writes(stream: StreamId) -> impl FnOnce() -> Vec<TraceWrites> {
    TRACE_WRITES.lock().unwrap().insert(stream, Vec::new());
    move || TRACE_WRITES.lock().unwrap().remove(&stream).unwrap()
}

pub(crate) fn record_trace_writes(count: usize, external: bool) {
    if let Some(writes) = TRACE_WRITES.lock().unwrap().get_mut(&StreamId::current()) {
        writes.push(if external {
            TraceWrites::External(count)
        } else {
            TraceWrites::Ordinary(count)
        });
    }
}
