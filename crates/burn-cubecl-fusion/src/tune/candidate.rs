//! Public fused autotune candidate facade ([`ComposedCandidate`]) racing a [`FusedLauncher`]
//! against its unfused fallback.

use super::{FusedLauncher, LaunchTarget, input::TuneInput};
use crate::CubeFusionHandle;
use crate::engine::trace::TuneOutput;
use burn_backend::cubecl::autotune::{RACED_PRIORITY, raced_group};
use burn_fusion::stream::Context;
use cubecl::{
    CubeTuneId, Device,
    client::Client,
    tune::{InputGenerator, LocalTuner, Tunable, TunableSet, TuneInputs},
};
use std::marker::PhantomData;

/// Races a [`FusedLauncher`] against its unfused fallback on a caller-owned static
/// [`LocalTuner`].
///
/// # Assumptions
///
/// - Each optimization family supplies its own process-wide static `LocalTuner<C::Key, CubeTuneId>`
///   with consistent candidate names across calls.
/// - Any unfused routine election required by `candidate` has settled before calling
///   [`execute`](Self::execute).
///
/// # Guarantees
///
/// - Registers the `"kernels"` group (`raced_group`) with `fallback_name` first and `fused_name`
///   second, preserving persisted cache checksums.
/// - Propagates [`FusedLauncher::launch_fallback`]'s [`TuneOutput`] directly so correctness
///   checks verify fused outputs against fallback outputs.
/// - On [`LaunchTarget::Original`], any `Err` from [`FusedLauncher::launch_fused`] falls back
///   transparently to [`FusedLauncher::launch_fallback`]; on [`LaunchTarget::Benchmark`], `Err`
///   is returned to the tuner so declining fused candidates cannot win.
#[derive(Debug, Clone, Copy)]
pub struct ComposedCandidate {
    racer: CandidateRacer,
}

impl ComposedCandidate {
    /// Creates a candidate racer using static `fallback_name` and `fused_name` identifiers.
    ///
    /// # Guarantees
    ///
    /// Preserves the given candidate names verbatim when initializing the tunable set.
    pub const fn new(fallback_name: &'static str, fused_name: &'static str) -> Self {
        Self {
            racer: CandidateRacer {
                fallback_name,
                fused_name,
            },
        }
    }

    /// Executes `candidate` through `tuner`, racing its fused launch against its fallback and
    /// running the fastest candidate on `context`.
    ///
    /// # Assumptions
    ///
    /// - `client` belongs to `device` and owns the handles in `context`.
    ///
    /// # Guarantees
    ///
    /// Always populates `context` with valid outputs, falling back transparently if the winning
    /// fused launch declines on the live context.
    pub fn execute<C: FusedLauncher>(
        &self,
        tuner: &'static LocalTuner<C::Key, CubeTuneId>,
        client: &Client,
        device: &Device,
        context: &mut Context<CubeFusionHandle>,
        candidate: C,
    ) {
        self.racer.race(tuner, client, device, context, candidate);
    }
}

/// [`TuneInputs`] and [`InputGenerator`] marker for [`TuneInput`].
///
/// Lets a `TunableSet<_, FusionTuneInputs<C>, _>` live `'static` inside `LocalTuner::init`'s
/// cache while still accepting a borrowing `TuneInput<'a, C>` at `execute` time, via HRTB over
/// `'a`, and produces non-tracking benchmark sandboxes via [`TuneInput::for_benchmark`].
struct FusionTuneInputs<C>(PhantomData<fn() -> C>);

impl<C> FusionTuneInputs<C> {
    const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: FusedLauncher> TuneInputs for FusionTuneInputs<C> {
    type At<'a> = TuneInput<'a, C>;
}

impl<C: FusedLauncher> InputGenerator<C::Key, Self> for FusionTuneInputs<C> {
    fn generate<'a>(
        &self,
        _key: &C::Key,
        inputs: &<Self as TuneInputs>::At<'a>,
    ) -> <Self as TuneInputs>::At<'a> {
        inputs.for_benchmark()
    }
}

/// Runs a two-candidate [`LocalTuner`] race (`fallback` vs `fused`) over a [`FusedLauncher`].
#[derive(Debug, Clone, Copy)]
struct CandidateRacer {
    fallback_name: &'static str,
    fused_name: &'static str,
}

impl CandidateRacer {
    fn race<C: FusedLauncher>(
        &self,
        tuner: &'static LocalTuner<C::Key, CubeTuneId>,
        client: &Client,
        device: &Device,
        context: &mut Context<CubeFusionHandle>,
        candidate: C,
    ) {
        let fallback_name = self.fallback_name;
        let fused_name = self.fused_name;
        let tune_id = CubeTuneId::new(client, device);
        let tunables = tuner.init(&tune_id, move || {
            // The fallback first: it always runs.
            let raced = raced_group("kernels");
            TunableSet::new(create_key::<C>, FusionTuneInputs::<C>::new())
                .with(
                    Tunable::new(fallback_name, run_fallback::<C>)
                        .group(&raced, |_| RACED_PRIORITY),
                )
                .with(Tunable::new(fused_name, run_fused::<C>).group(&raced, |_| RACED_PRIORITY))
        });

        tuner.execute(
            &tune_id,
            client,
            tunables,
            TuneInput::new(context, candidate),
        );
    }
}

fn create_key<C: FusedLauncher>(input: &TuneInput<'_, C>) -> C::Key {
    input.key()
}

fn run_fallback<C: FusedLauncher>(input: TuneInput<C>) -> Result<TuneOutput, String> {
    Ok(input.execute(|context, candidate, _| candidate.launch_fallback(context)))
}

fn run_fused<C: FusedLauncher>(input: TuneInput<C>) -> Result<TuneOutput, String> {
    input.execute(|context, candidate, target| {
        match (candidate.launch_fused(context, target), target) {
            (Ok(output), _) => Ok(output),
            (Err(_), LaunchTarget::Original) => Ok(candidate.launch_fallback(context)),
            (Err(error), LaunchTarget::Benchmark) => Err(error),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::trace::{FuseResources, FuseTrace};
    use burn_ir::HandleContainer;
    use cubecl::AutotuneKey;
    use hashbrown::HashMap;
    use serde::{Deserialize, Serialize};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
    struct DummyKey {
        #[autotune(anchor)]
        size: usize,
    }

    struct StubCandidate {
        trace: FuseTrace,
        decline_fused: bool,
        fused_calls: Arc<AtomicUsize>,
        fallback_calls: Arc<AtomicUsize>,
    }

    impl StubCandidate {
        fn new(decline_fused: bool) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
            let fused_calls = Arc::new(AtomicUsize::new(0));
            let fallback_calls = Arc::new(AtomicUsize::new(0));
            let candidate = Self {
                trace: FuseTrace {
                    blocks: Vec::new(),
                    resources: FuseResources::default(),
                },
                decline_fused,
                fused_calls: Arc::clone(&fused_calls),
                fallback_calls: Arc::clone(&fallback_calls),
            };
            (candidate, fused_calls, fallback_calls)
        }
    }

    impl FusedLauncher for StubCandidate {
        type Key = DummyKey;

        fn trace(&self) -> &FuseTrace {
            &self.trace
        }

        fn key(&self, _context: &Context<CubeFusionHandle>) -> DummyKey {
            DummyKey::new(1)
        }

        fn launch_fused(
            &self,
            _context: &mut Context<CubeFusionHandle>,
            _target: LaunchTarget,
        ) -> Result<TuneOutput, String> {
            self.fused_calls.fetch_add(1, Ordering::SeqCst);
            if self.decline_fused {
                return Err("declined".to_string());
            }
            Ok(TuneOutput::UnChecked)
        }

        fn launch_fallback(&self, _context: &mut Context<CubeFusionHandle>) -> TuneOutput {
            self.fallback_calls.fetch_add(1, Ordering::SeqCst);
            #[cfg(feature = "autotune-checks")]
            {
                TuneOutput::Checked {
                    handles: Default::default(),
                }
            }
            #[cfg(not(feature = "autotune-checks"))]
            {
                TuneOutput::UnChecked
            }
        }
    }

    fn empty_context() -> Context<CubeFusionHandle> {
        Context {
            tensors: HashMap::new(),
            handles: HandleContainer::default(),
            scalars: HashMap::new(),
            shapes_relative2global: HashMap::new(),
            ranges: Vec::new(),
        }
    }

    #[test]
    fn race_falls_back_on_original_decline_and_errors_on_benchmark() {
        let mut context = empty_context();
        let (candidate, fused_calls, fallback_calls) = StubCandidate::new(true);
        let original = TuneInput::new(&mut context, candidate);
        let benchmark = original.for_benchmark();

        let benchmark_result = run_fused(benchmark);
        assert_eq!(benchmark_result.err().as_deref(), Some("declined"));
        assert_eq!(fused_calls.load(Ordering::SeqCst), 1);
        assert_eq!(fallback_calls.load(Ordering::SeqCst), 0);

        let original_result = run_fused(original).expect("Original decline must fall back");
        assert_eq!(fused_calls.load(Ordering::SeqCst), 2);
        assert_eq!(fallback_calls.load(Ordering::SeqCst), 1);
        #[cfg(feature = "autotune-checks")]
        assert!(matches!(original_result, TuneOutput::Checked { .. }));
        #[cfg(not(feature = "autotune-checks"))]
        assert!(matches!(original_result, TuneOutput::UnChecked));

        let (fallback_candidate, _, fb_only_calls) = StubCandidate::new(false);
        let fb_input = TuneInput::new(&mut context, fallback_candidate);
        let fb_output = run_fallback(fb_input).expect("fallback always succeeds");
        assert_eq!(fb_only_calls.load(Ordering::SeqCst), 1);
        #[cfg(feature = "autotune-checks")]
        assert!(matches!(fb_output, TuneOutput::Checked { .. }));
        #[cfg(not(feature = "autotune-checks"))]
        assert!(matches!(fb_output, TuneOutput::UnChecked));
    }

    #[test]
    fn run_fused_returns_fused_output_without_fallback_on_success() {
        let mut context = empty_context();
        let (candidate, fused_calls, fallback_calls) = StubCandidate::new(false);
        let original = TuneInput::new(&mut context, candidate);
        let benchmark = original.for_benchmark();

        let benchmark_output = run_fused(benchmark).expect("benchmark fused launch succeeds");
        assert!(matches!(benchmark_output, TuneOutput::UnChecked));
        assert_eq!(fused_calls.load(Ordering::SeqCst), 1);
        assert_eq!(fallback_calls.load(Ordering::SeqCst), 0);

        let original_output = run_fused(original).expect("original fused launch succeeds");
        assert!(matches!(original_output, TuneOutput::UnChecked));
        assert_eq!(fused_calls.load(Ordering::SeqCst), 2);
        assert_eq!(fallback_calls.load(Ordering::SeqCst), 0);
    }
}
