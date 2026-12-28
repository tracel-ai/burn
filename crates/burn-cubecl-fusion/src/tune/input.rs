//! Autotune input wrapper threading `&mut Context<CubeFusionHandle>` through CubeCL's tuner.

use super::{FusedCandidate, LaunchTarget};
use crate::CubeFusionHandle;
use burn_fusion::stream::Context;
use burn_ir::{HandleContainer, TensorId};
use cubecl::execution::ProcessMode;
use cubecl::tune::{InputGenerator, TuneInputs};
use hashbrown::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;

/// [`TuneInputs`] and [`InputGenerator`] marker for [`TuneInput`].
///
/// Lets a `TunableSet<_, FusionTuneInputs<C>, _>` live `'static` inside `LocalTuner::init`'s
/// cache while still accepting a borrowing `TuneInput<'a, C>` at `execute` time, via HRTB over
/// `'a`, and produces non-tracking benchmark sandboxes via [`TuneInput::for_benchmark`].
pub struct FusionTuneInputs<C>(PhantomData<fn() -> C>);

impl<C> FusionTuneInputs<C> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: FusedCandidate> TuneInputs for FusionTuneInputs<C> {
    type At<'a> = TuneInput<'a, C>;
}

impl<C: FusedCandidate> InputGenerator<C::Key, Self> for FusionTuneInputs<C> {
    fn generate<'a>(
        &self,
        _key: &C::Key,
        inputs: &<Self as TuneInputs>::At<'a>,
    ) -> <Self as TuneInputs>::At<'a> {
        inputs.for_benchmark()
    }
}

/// Shared staging area for handles produced by a wasm try-all fork.
///
/// A tracking fork's `Drop` captures all of the fork's handles here, and an unexecuted original's
/// `Drop` drains this and registers any genuinely new outputs back into the real context.
///
/// The pipeline is strictly serial, so the lock is always uncontended; `spin::Mutex` is there
/// purely to give `Arc<HandleCollector>` `Send + Sync`.
struct HandleCollector {
    /// Keyed Usage and Scratch Usage: cleared and repopulated by each tracked fork on drop, then
    /// drained in place into the caller's context when it drops unexecuted.
    handles: spin::Mutex<HashMap<TensorId, CubeFusionHandle>>,
}

impl HandleCollector {
    fn capture(&self, handles: &HandleContainer<CubeFusionHandle>) {
        let mut bag = self.handles.lock();
        bag.clear();
        bag.extend(
            handles
                .handle_ids()
                .filter_map(|id| handles.get_handle_ref(id).map(|h| (*id, h.clone()))),
        );
    }

    fn flush_missing(&self, handles: &mut HandleContainer<CubeFusionHandle>) {
        let mut bag = self.handles.lock();
        for (id, handle) in bag.drain() {
            if handles.get_handle_ref(&id).is_some() {
                continue;
            }
            handles.register_handle(id, handle);
        }
    }
}

/// Fusion input for autotuning. Threads the caller's `&mut Context` through the tuning pipeline
/// without `unsafe` by riding cubecl's `'a` lifetime parameter.
pub struct TuneInput<'a, C> {
    candidate: Arc<C>,
    context: TuneContext<'a>,
    /// Shared with any wasm try-all fork spawned from an `Original`. Cleared when `Original`
    /// executes directly, and `None` on benchmark-only forks whose outputs are discarded.
    new_handles: Option<Arc<HandleCollector>>,
}

enum TuneContext<'a> {
    Original(&'a mut Context<CubeFusionHandle>),
    Fork(Box<Context<CubeFusionHandle>>),
}

impl<'a, C> TuneInput<'a, C> {
    pub fn new(context: &'a mut Context<CubeFusionHandle>, candidate: C) -> Self {
        Self {
            candidate: Arc::new(candidate),
            context: TuneContext::Original(context),
            new_handles: Some(Arc::new(HandleCollector {
                handles: spin::Mutex::new(HashMap::new()),
            })),
        }
    }

    /// Builds the autotune key from the original (unforked) context.
    ///
    /// # Panics
    ///
    /// Panics if called on a forked context.
    pub fn key(&self) -> C::Key
    where
        C: FusedCandidate,
    {
        let TuneContext::Original(context) = &self.context else {
            panic!("Forked context not supported for key generation");
        };
        self.candidate.key(context)
    }

    /// Forks the context into a non-tracking sandbox for a benchmark trial.
    pub fn for_benchmark(&self) -> Self
    where
        C: FusedCandidate,
    {
        let mut context = self.context().fork_tensors();
        if ProcessMode::current() != ProcessMode::CompileAndAutotune {
            return Self::fork(self.candidate.clone(), context, None);
        }
        // The launches that wrote the call's inputs were discarded, so the indices a gather or a
        // select reads hold whatever their memory held. Zeros are in range for any indexed dim.
        for relative in self.candidate.trace().index_inputs() {
            let id = context.tensors[&relative].id;
            let Some(handle) = context.handles.get_handle_ref(&id) else {
                continue;
            };
            let zeros = vec![0u8; handle.handle.size() as usize];
            let handle = CubeFusionHandle {
                handle: handle.client.create_from_slice(&zeros),
                ..handle.clone()
            };
            context.handles.register_handle(id, handle);
        }
        Self::fork(self.candidate.clone(), context, None)
    }

    /// Consumes the input and runs `f` with mutable access to the context, candidate, and target.
    pub fn execute<F, T>(mut self, f: F) -> T
    where
        F: FnOnce(&mut Context<CubeFusionHandle>, &C, LaunchTarget) -> T,
    {
        let (context, target, handles) = match &mut self.context {
            TuneContext::Original(context) => (&mut **context, LaunchTarget::Original, None),
            TuneContext::Fork(context) => (
                &mut **context,
                LaunchTarget::Benchmark,
                self.new_handles.take(),
            ),
        };
        // Suppresses drop-time persistence when running directly on the original context.
        self.new_handles = handles;
        f(context, &self.candidate, target)
    }
}

impl<'a, C> TuneInput<'a, C> {
    fn context(&self) -> &Context<CubeFusionHandle> {
        match &self.context {
            TuneContext::Original(context) => context,
            TuneContext::Fork(context) => context,
        }
    }

    fn fork(
        candidate: Arc<C>,
        context: Context<CubeFusionHandle>,
        new_handles: Option<Arc<HandleCollector>>,
    ) -> Self {
        Self {
            candidate,
            context: TuneContext::Fork(Box::new(context)),
            new_handles,
        }
    }
}

impl<'a, C> Clone for TuneInput<'a, C> {
    fn clone(&self) -> Self {
        // `Original` clones come from the wasm fallback path and inherit its collector;
        // benchmark `Fork` clones carry `None` and stay non-tracking.
        Self::fork(
            self.candidate.clone(),
            self.context().fork_tensors(),
            self.new_handles.clone(),
        )
    }
}

impl<'a, C> Drop for TuneInput<'a, C> {
    fn drop(&mut self) {
        let Some(collector) = self.new_handles.take() else {
            return;
        };
        match &mut self.context {
            TuneContext::Original(context) => collector.flush_missing(&mut context.handles),
            TuneContext::Fork(context) => collector.capture(&context.handles),
        }
    }
}
