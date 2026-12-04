use super::{
    StreamId,
    execution::{ExecutionMode, Processor, StreamSegment},
    queue::OperationQueue,
    store::{ExecutionPlanId, ExecutionPlanStore},
};
use crate::{FusionRuntime, UnfusedOp, search::BlockOptimization};
use burn_ir::{HandleContainer, OperationIr, TensorId};
use hashbrown::{HashMap, HashSet};

/// Keep track of multiple concurrent lazy streams of operations.
///
/// # Why this exists
///
/// Each `Stream` holds a lazy queue of [`OperationIr`]s whose inputs are assumed
/// to live on that stream. That makes single-stream execution simple — every
/// `TensorId` in a queue is resolvable from the same handle map and the same
/// pending op chain. But a [`FusionTensor`](crate::FusionTensor) is `Send + Clone`,
/// so user code can move or clone a tensor from one thread (= one [`StreamId`]) to
/// another. The receiving thread will then submit ops whose inputs reference a
/// tensor whose home is a *different* stream's queue. This struct is what makes
/// that case behave correctly without giving up the stream-locality invariant.
///
/// # Strategy: shared views
///
/// We never let a foreign-stream tensor id appear in another stream's queue.
/// Instead, when [`FusionTensor::clone`](crate::FusionTensor::clone) or
/// [`FusionTensor::into_ir`](crate::FusionTensor::into_ir) detects that
/// `self.stream != StreamId::current()`, it allocates a fresh id (`dst`) and calls
/// `tag_shared_view` with `(src_stream, src, dst)`. That call does two
/// things, in order:
///
/// 1. **Materialise `src`.** The id `src` might be the output of an op still
///    pending on `src_stream`. We need its backing handle to actually exist before
///    we can alias it. If [`HandleContainer::get_handle_ref`] returns `None` —
///    meaning no op has produced a handle for `src` yet — we drain `src_stream`
///    synchronously, forcing every pending op to run (and thus the handle to be
///    registered). We also record `src` in `shared_sources` so that any
///    *next* share of the same `src` can skip the drain: once registered, a
///    handle stays put (see invariants below).
///
/// 2. **Alias the handle under `dst`.** [`HandleContainer::register_handle`] is
///    called with `dst` and a `clone()` of `src`'s backend handle. Cubecl handles
///    are `Arc`-style reference counters over a backing buffer, so `clone()` is
///    cheap and the buffer survives until the last alias drops. After this call,
///    `handles[src]` and `handles[dst]` are two distinct map entries that both
///    point at the same allocation.
///
/// `shared_view` then returns a new `FusionTensor` carrying `(id = dst, stream =
/// current)`. Every subsequent op on that tensor enqueues on `current` like any
/// other local tensor — the rest of the fusion engine sees no special case.
///
/// # Freeing
///
/// Each `FusionTensor::drop` frees its id on **its own** `stream` field (the
/// home stream of that particular alias), not the calling thread's stream: on
/// the home thread it enqueues an `OperationIr::Drop(ir)`, from any other it goes
/// through `foreign_drop`, which never touches the queue. So:
///
/// - The original tensor's drop targets `src_stream` and removes `handles[src]`.
/// - The alias tensor's drop targets the stream that minted it and removes
///   `handles[dst]`.
///
/// Each removal decrements the backend handle's `Arc` refcount; the underlying
/// buffer is freed only after the last side drops. No cross-stream coordination
/// is needed.
///
/// # Bounding `shared_sources`
///
/// Naively the set would grow forever, since `tag_shared_view` only ever inserts.
/// Cleanup happens when the last live `FusionTensor` with an id drops, without
/// waiting for the free to actually run. No future `tag_shared_view` can then
/// receive that id as a `src`, so removing the entry cannot trigger a redundant drain.
///
/// # The SSA-like invariant
///
/// Skipping the drain on subsequent shares of the same `src` relies on a
/// property of the fusion IR: **every op output uses a fresh `TensorId`
/// allocated by [`crate::Client::create_empty_handle`], never the id of an
/// input.** Once `handles[src]` is set, no later op overwrites it; the data
/// behind `src` is effectively immutable from the IR's point of view.
///
/// The cubecl-fusion engine *does* sometimes reuse the backing buffer of an
/// input for an output (in-place fusion), but that path is gated by
/// `handle.can_mut()`, which returns false the moment another reference exists.
/// Calling `handle.clone()` in step 2 above is precisely that extra reference,
/// so aliased sources are never eligible for in-place reuse — the engine
/// allocates a fresh output buffer instead.
///
/// # The chained-share fast path
///
/// When a share is itself re-shared (owner → peer → grandpeer), the second
/// `tag_shared_view` call has `src = peer's id`. That id was set up directly by
/// the previous call (via `register_handle`), not by an op enqueued on the peer
/// stream, so `handles.get_handle_ref(&src)` is already `Some` the moment we
/// look. The drain check therefore short-circuits — even though `peer's id` was
/// never added to `shared_sources` (only sources that *required* a
/// drain are tracked there), the handle-existence test alone is sufficient.
pub struct MultiStream<R: FusionRuntime> {
    /// Tensor ids that have been the source of a cross-stream share *and*
    /// required a drain when first shared. Used by `tag_shared_view` to
    /// skip the drain on subsequent shares of the same source. Bounded by
    /// pruning when the id's last tensor drops; see the struct-level docs.
    shared_sources: HashSet<TensorId>,
    streams: HashMap<StreamId, Stream<R>>,
    optimizations: ExecutionPlanStore<R::Optimization>,
    device: R::FusionDevice,
    #[cfg(feature = "memory-checks")]
    memory_checks: super::memory_checks::MemoryChecks,
}

impl<R: FusionRuntime> MultiStream<R> {
    pub(crate) fn new(device: R::FusionDevice) -> Self {
        Self {
            shared_sources: HashSet::new(),
            streams: HashMap::new(),
            optimizations: ExecutionPlanStore::new(),
            device,
            #[cfg(feature = "memory-checks")]
            memory_checks: super::memory_checks::MemoryChecks::default(),
        }
    }

    /// Register a new tensor operation on the given `stream`.
    pub(crate) fn register(
        &mut self,
        stream: StreamId,
        repr: OperationIr,
        operation: UnfusedOp<R>,
        handles: &mut HandleContainer<R::FusionHandle>,
    ) {
        // No live `FusionTensor` holds a dropped id, so no future share can use it as a source.
        if let OperationIr::Drop(ir) = &repr {
            self.shared_sources.remove(&ir.id);
        }

        // Before it is queued: queueing it can run earlier operations, and an
        // observer pairs this one with what the program was doing when it was
        // recorded, not with whatever runs because of it.
        crate::observer::notify_registered(&repr);
        self.enqueue_operation(stream, repr, operation, handles);

        #[cfg(feature = "memory-checks")]
        self.memory_checks.check(&self.streams, handles);
        #[cfg(feature = "test-util")]
        crate::inspect::emit_handle_snapshot(stream, handles.handle_ids().copied());
    }

    /// Set up a cross-stream alias `dst` for the foreign tensor `src` that lives on
    /// `src_stream`. Called when [`FusionTensor::clone`](crate::FusionTensor::clone)
    /// or [`FusionTensor::into_ir`](crate::FusionTensor::into_ir) detects that the
    /// tensor's home stream is not the current stream.
    ///
    /// See the [`MultiStream`] struct-level docs for the full strategy. In short:
    ///
    /// - If `src`'s handle isn't materialised yet, drain `src_stream` so the
    ///   producing op runs and registers it. Skip the drain on subsequent shares
    ///   of the same source by remembering it in `shared_sources` *or* by
    ///   observing that the handle is already in the container (which covers the
    ///   chained-share case where `src` is itself a previously-aliased view).
    /// - Then alias the backing handle under `dst`. `register_handle` clones the
    ///   cubecl handle (`Arc`-style), so both ids share refcount on the buffer
    ///   until each side is freed.
    pub fn tag_shared_view(
        &mut self,
        src_stream: StreamId,
        src: TensorId,
        dst: TensorId,
        handles: &mut HandleContainer<R::FusionHandle>,
    ) {
        // A share of an errored tensor carries the error across with it.
        // Without this the alias would be a plain missing handle on the
        // receiving stream, and the thread that reads it would be told the
        // tensor does not exist rather than why it was never written.
        //
        // Checked before the drain for the same reason `read_plan` returns
        // `Direct`: no pending operation is going to produce `src`, so there
        // is nothing for a drain to order the share after.
        if let Some(error) = handles.error(&src).cloned() {
            handles.set_error(dst, error);
            return;
        }

        // Drain only when neither short-circuit applies: `shared_sources` records ids
        // we already drained for, and a `Some` handle means `src` is materialised
        // (e.g., it was itself set up by an earlier `tag_shared_view` call). We
        // record `src` only when we actually drain — the handle-existence path is
        // naturally idempotent on later calls.
        if !self.shared_sources.contains(&src) && handles.get_handle_ref(&src).is_none() {
            self.drain(handles, src_stream);

            // Mark the source only once the drain actually materialised it. A
            // drain that failed to produce it leaves no handle, and marking
            // `src` anyway would make every later share of it skip the drain
            // too and mint a `dst` with no handle behind it.
            if handles.get_handle_ref(&src).is_some() {
                self.shared_sources.insert(src);
            }

            // The drain is what surfaced the failure: `src` had a pending
            // producer, and that producer did not produce it.
            if let Some(error) = handles.error(&src).cloned() {
                handles.set_error(dst, error);
                return;
            }
        }

        if let Some(handle) = handles.get_handle_ref(&src) {
            // Not a bare `clone()`: remote backends need a fresh server-side handle over the same
            // buffer so consuming one alias doesn't free it for the other stream. Local backends'
            // `alias_handle` default *is* `clone()`. See `FusionRuntime::alias_handle`.
            let alias = R::alias_handle(handle);
            handles.register_handle(dst, alias);
        }
    }

    /// Enqueue an operation on the queue for `stream` and run the lazy processor.
    fn enqueue_operation(
        &mut self,
        stream: StreamId,
        repr: OperationIr,
        operation: UnfusedOp<R>,
        handles: &mut HandleContainer<R::FusionHandle>,
    ) {
        let s = self
            .streams
            .entry(stream)
            .or_insert_with(|| Stream::new(self.device.clone()));
        s.queue.add(repr, operation);

        let len_before = s.queue.global.len();
        s.processor.process(
            Segment::new(&mut s.queue, handles, stream),
            &mut self.optimizations,
            ExecutionMode::Lazy,
        );
        let len_after = s.queue.global.len();
        s.cursor += (len_before - len_after) as u64;
    }

    /// Mark a tensor as read.
    #[allow(unused_variables)]
    pub fn mark_read(
        &mut self,
        id: StreamId,
        ir: &burn_ir::TensorIr,
        handles: &HandleContainer<R::FusionHandle>,
    ) {
        if !matches!(ir.status, burn_ir::TensorStatus::ReadWrite) {
            return;
        };

        let stream = match self.streams.get_mut(&id) {
            Some(val) => val,
            None => return,
        };

        stream.queue.variables.remove(&ir.id);

        if stream.queue.variables.is_empty() {
            self.streams.remove(&id);
        }

        #[cfg(feature = "memory-checks")]
        self.memory_checks.check(&self.streams, handles);
        #[cfg(feature = "test-util")]
        crate::inspect::emit_handle_snapshot(id, handles.handle_ids().copied());
    }

    /// Run `id`'s pending segment to completion.
    ///
    /// Reports nothing. An operation that fails leaves its error on the
    /// tensors it was going to write (see `HandleContainer::set_output_errors`), so
    /// it is delivered by the read of one of *those* tensors — the point where a
    /// caller is actually waiting for that data — and not to whoever happened
    /// to drain the stream next. A drain that shares no tensor with the
    /// failure has nothing to report and returns normally.
    pub fn drain(&mut self, handles: &mut HandleContainer<R::FusionHandle>, id: StreamId) {
        if let Some(stream) = self.streams.get_mut(&id) {
            Self::run_pending(id, stream, &mut self.optimizations, handles);
        }
        #[cfg(feature = "test-util")]
        crate::inspect::emit_handle_snapshot(id, handles.handle_ids().copied());
    }

    /// Run every stream's pending segment to completion, each as [`drain`](Self::drain) runs it.
    ///
    /// # Guarantees
    ///
    /// Every stream's queue is empty once it returns, whichever thread queued it: what a thread
    /// queued and never waited on runs too, its tensors' drops among it.
    pub fn drain_all(&mut self, handles: &mut HandleContainer<R::FusionHandle>) {
        for (id, stream) in self.streams.iter_mut() {
            Self::run_pending(*id, stream, &mut self.optimizations, handles);
        }
        #[cfg(feature = "test-util")]
        for id in self.streams.keys() {
            crate::inspect::emit_handle_snapshot(*id, handles.handle_ids().copied());
        }
    }

    /// How a cross-thread read of `ir` on `id`'s stream must be served — see
    /// [`ReadPlan`].
    pub(crate) fn read_plan(
        &self,
        id: StreamId,
        ir: &burn_ir::TensorIr,
        handles: &HandleContainer<R::FusionHandle>,
    ) -> ReadPlan {
        if handles.error(&ir.id).is_some() {
            // Errored: no pending operation is going to produce this tensor,
            // so there is nothing for a drain to order the read after. The
            // read itself reports the failure.
            return ReadPlan::Direct;
        }
        if handles.get_handle_ref(&ir.id).is_none() {
            // Only the queue can order the read after the pending producer.
            return ReadPlan::Drain;
        }
        if !matches!(ir.status, burn_ir::TensorStatus::ReadWrite) {
            return ReadPlan::Direct;
        }
        // Defer the last-use free only while pending ops still reference the
        // tensor — they also guarantee a boundary to release it.
        match self.streams.get(&id) {
            Some(stream) if stream.queue.references_tensor(ir.id) => ReadPlan::DeferFree,
            _ => ReadPlan::Direct,
        }
    }

    /// Queue `ir`'s last-use free to run at `id`'s next execution boundary.
    pub(crate) fn defer_free(&mut self, id: StreamId, ir: burn_ir::TensorIr) {
        if let Some(stream) = self.streams.get_mut(&id) {
            stream.queue.deferred_frees.push(ir);
        }
    }

    /// A cross-thread `Drop`: free the tensor without touching the queue,
    /// immediately, or at the first execution boundary after the last pending
    /// op that references it, its producer included.
    pub(crate) fn foreign_drop(
        &mut self,
        id: StreamId,
        ir: burn_ir::TensorIr,
        handles: &mut HandleContainer<R::FusionHandle>,
    ) {
        // Mirrors `register`'s bookkeeping for `Drop` ops.
        self.shared_sources.remove(&ir.id);
        match self.streams.get_mut(&id) {
            Some(stream) if stream.queue.references_tensor(ir.id) => {
                stream.queue.deferred_frees.push(ir);
            }
            Some(stream) => {
                stream.queue.variables.remove(&ir.id);
                handles.free(&ir);
                if stream.queue.variables.is_empty() {
                    self.streams.remove(&id);
                }
            }
            None => handles.free(&ir),
        }
    }
}

impl<R: FusionRuntime> MultiStream<R> {
    /// Run `stream`'s pending segment to completion, as the stream `id`.
    fn run_pending(
        id: StreamId,
        stream: &mut Stream<R>,
        optimizations: &mut ExecutionPlanStore<R::Optimization>,
        handles: &mut HandleContainer<R::FusionHandle>,
    ) {
        id.executes(|| {
            let num_executed = stream.queue.global.len();
            stream.processor.process(
                Segment::new(&mut stream.queue, handles, id),
                optimizations,
                ExecutionMode::Sync,
            );
            stream.cursor += num_executed as u64;
            // A drain is a boundary even when the queue was already empty.
            stream.queue.flush_deferred(handles);
        });
    }
}

/// How a cross-thread read of a tensor on another stream must be served.
///
/// A cross-thread event lands at an arbitrary point between the home
/// thread's registrations; draining there would compile different fused
/// blocks run to run for the same op sequence (seen as autotune-key churn).
/// A drain is forced only when the tensor's handle does not exist yet.
pub(crate) enum ReadPlan {
    /// A pending operation still has to produce the tensor: drain first.
    Drain,
    /// Read (and, for a last use, free) directly — nothing pending is
    /// involved.
    Direct,
    /// Read through a `ReadOnly` view; the last-use free runs at the next
    /// execution boundary, guaranteed to come since a pending op still
    /// references the tensor.
    DeferFree,
}

pub(crate) struct Stream<R: FusionRuntime> {
    pub queue: OperationQueue<R>,
    processor: Processor<R::Optimization>,
    pub cursor: u64,
}

#[derive(new)]
struct Segment<'a, R: FusionRuntime> {
    queue: &'a mut OperationQueue<R>,
    handles: &'a mut HandleContainer<R::FusionHandle>,
    id: StreamId,
}

impl<R: FusionRuntime> StreamSegment<R::Optimization> for Segment<'_, R> {
    fn operations(&self) -> &[OperationIr] {
        &self.queue.relative
    }

    fn execute(&mut self, id: ExecutionPlanId, store: &mut ExecutionPlanStore<R::Optimization>) {
        self.queue.execute(id, self.handles, store, self.id)
    }

    fn execute_unfused(&mut self, optimization: BlockOptimization<R::Optimization>) {
        self.queue
            .execute_unfused(optimization, self.handles, self.id)
    }
}

impl<R: FusionRuntime> Stream<R> {
    fn new(device: R::FusionDevice) -> Self {
        Self {
            processor: Processor::new(R::fusers(device)),
            queue: OperationQueue::new(),
            cursor: 0,
        }
    }
}

#[cfg(test)]
mod tests;
