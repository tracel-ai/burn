//! What a family places its routine candidates with ([`Predictor`]): their estimates timed at
//! the device's peaks, against the problem's roofline.

use super::{Arithmetic, CandidatePriority, Peaks, WorkerLimits};
use core::time::Duration;
use cubecl::client::Client;
use cubecl::tune::Work;
use cubek::compose::{Candidate, PreparedLaunch, StagePlan};
use cubek::std::Hardware;
use cubek::std::microkernel::KernelEstimate;

/// The device a family's candidates are listed for, and the client its peaks are probed on
/// where there is a device to probe.
///
/// A candidate list is also built on devices no process holds — the descriptions a test lists a
/// family's candidates on — and there nothing can be timed, so every candidate with a demand
/// estimate is first and a round is its list.
///
/// # Assumptions
///
/// - Every [`PreparedLaunch`] or [`Candidate`] passed to this predictor was prepared or listed
///   for [`Self::hardware`].
///
/// # Guarantees
///
/// - When built with [`Self::on_device`], priority queries time estimates against the device's
///   measured peaks.
/// - When built with [`Self::described`], every launch with a demand estimate receives
///   [`CandidatePriority::FIRST`].
#[derive(Clone)]
pub struct Predictor {
    inner: LaunchPredictor,
}

/// The device, and whether its peaks can be probed: a client has nothing to show.
impl core::fmt::Debug for Predictor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.inner.format_debug(f)
    }
}

impl Predictor {
    /// The device `client` runs on, its peaks probed on it.
    ///
    /// # Guarantees
    ///
    /// Probes device peaks on `client` for subsequent priority queries.
    pub fn on_device(client: &Client) -> Self {
        Self {
            inner: LaunchPredictor {
                hw: Hardware::from_client(client),
                client: Some(client.clone()),
            },
        }
    }

    /// The device `hw` describes, with nothing to probe its peaks on: every candidate with a demand
    /// estimate is first.
    ///
    /// # Guarantees
    ///
    /// Holds no client; priority queries never probe a device.
    pub fn described(hw: Hardware) -> Self {
        Self {
            inner: LaunchPredictor { hw, client: None },
        }
    }

    /// The device the candidates are listed for.
    ///
    /// # Guarantees
    ///
    /// Returns the hardware description this predictor evaluates candidates against.
    pub fn hardware(&self) -> &Hardware {
        &self.inner.hw
    }

    /// Where a candidate whose launch `estimate` describes goes in a round, computing on
    /// `arithmetic`: how far its predicted time sits above the roofline of the demand it states
    /// ([`Peaks::priority_of`]).
    ///
    /// # Guarantees
    ///
    /// Returns [`CandidatePriority::LAST`] when `estimate` is `None`,
    /// [`CandidatePriority::UNPREDICTED`] when `estimate` states no demand, and otherwise
    /// matches [`Self::priority_of_launches`] on that single launch.
    pub fn priority_of(
        &self,
        estimate: Option<KernelEstimate>,
        arithmetic: Arithmetic,
    ) -> CandidatePriority {
        self.inner
            .predict_optional_priority(estimate.as_ref(), CandidatePriority::LAST, arithmetic)
    }

    /// Where a candidate that runs the launches `estimates` describe one after the other goes in
    /// a round for a problem of `demand`, computing on `arithmetic`: how far their predicted
    /// times added up sit above the problem's roofline ([`CandidatePriority::above_floor`]), each
    /// launch timed at the peaks its own estimate reads.
    ///
    /// # Guarantees
    ///
    /// Returns [`CandidatePriority::LAST`] when `estimates` is empty, [`CandidatePriority::FIRST`]
    /// when built without a client, [`CandidatePriority::UNPREDICTED`] when a launch's time or the
    /// roofline floor cannot be predicted, and otherwise [`CandidatePriority::above_floor`] of the
    /// summed launch times against the roofline floor.
    pub fn priority_of_launches(
        &self,
        estimates: &[KernelEstimate],
        demand: Work,
        arithmetic: Arithmetic,
    ) -> CandidatePriority {
        self.inner
            .predict_launches_priority(estimates, demand, arithmetic)
    }

    /// Where an already-prepared launch goes in a round, computing on `arithmetic`.
    ///
    /// # Guarantees
    ///
    /// Returns [`CandidatePriority::UNPREDICTED`] when `prepared.estimate()` is `None` or lacks
    /// `demand`; otherwise matches [`Self::priority_of_launches`] on `prepared`'s single estimate
    /// and demand. Never returns [`CandidatePriority::LAST`].
    pub fn priority_of_prepared(
        &self,
        prepared: &PreparedLaunch,
        arithmetic: Arithmetic,
    ) -> CandidatePriority {
        self.inner.predict_optional_priority(
            prepared.estimate(),
            CandidatePriority::UNPREDICTED,
            arithmetic,
        )
    }

    /// Where a composition `candidate` goes in a round for `stage`, computing on `arithmetic`.
    ///
    /// # Assumptions
    ///
    /// - `stage` is the target [`StagePlan`] that `candidate` was listed for.
    ///
    /// # Guarantees
    ///
    /// Returns [`CandidatePriority::LAST`] when `candidate.prepare(stage)` declines; otherwise
    /// matches [`Self::priority_of_prepared`] on the prepared launch and populates `candidate`'s
    /// internal preparation cache.
    pub fn priority_of_candidate(
        &self,
        candidate: &Candidate,
        stage: &StagePlan,
        arithmetic: Arithmetic,
    ) -> CandidatePriority {
        self.inner
            .predict_candidate_priority(candidate, stage, arithmetic)
    }

    /// `priority` for a candidate whose launch `estimate` describes, lowered for the registers it
    /// spills where the device's compiler reports none
    /// ([`WorkerLimits::unreported_spill_slowdown`]).
    ///
    /// # Guarantees
    ///
    /// Returns `priority` when built without a client, on a device of unknown limits, and when
    /// `estimate` states no work.
    pub fn lower_for_unreported_spill(
        &self,
        priority: CandidatePriority,
        estimate: &KernelEstimate,
    ) -> CandidatePriority {
        self.inner.lower_for_unreported_spill(priority, estimate)
    }
}

/// Computes roofline priorities for routine and composition launches on one device.
#[derive(Clone)]
struct LaunchPredictor {
    hw: Hardware,
    client: Option<Client>,
}

impl LaunchPredictor {
    fn format_debug(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Predictor")
            .field("hw", &self.hw)
            .field("probed", &self.client.is_some())
            .finish()
    }

    fn predict_optional_priority(
        &self,
        estimate: Option<&KernelEstimate>,
        missing: CandidatePriority,
        arithmetic: Arithmetic,
    ) -> CandidatePriority {
        let Some(estimate) = estimate else {
            return missing;
        };
        let Some(demand) = estimate.demand else {
            return CandidatePriority::UNPREDICTED;
        };
        self.predict_launches_priority(core::slice::from_ref(estimate), demand, arithmetic)
    }

    fn predict_launches_priority(
        &self,
        estimates: &[KernelEstimate],
        demand: Work,
        arithmetic: Arithmetic,
    ) -> CandidatePriority {
        let Some(first) = estimates.first() else {
            return CandidatePriority::LAST;
        };
        let Some(client) = &self.client else {
            return CandidatePriority::FIRST;
        };
        let peaks = |estimate: &KernelEstimate| {
            Peaks::measured(client, &self.hw, estimate, demand, arithmetic)
        };
        let predicted = estimates
            .iter()
            .try_fold(Duration::ZERO, |total, estimate| {
                let launch = estimate.demand.unwrap_or(demand);
                Some(total + peaks(estimate).time_of(estimate, launch, &self.hw)?)
            });
        let (Some(predicted), Some(floor)) = (predicted, peaks(first).floor_of(demand)) else {
            return CandidatePriority::UNPREDICTED;
        };
        CandidatePriority::above_floor(predicted, floor)
    }

    fn lower_for_unreported_spill(
        &self,
        priority: CandidatePriority,
        estimate: &KernelEstimate,
    ) -> CandidatePriority {
        match (&self.client, WorkerLimits::of(&self.hw), estimate.work) {
            (Some(_), Some(limits), Some(work)) => {
                priority.slowed(limits.unreported_spill_slowdown(work))
            }
            _ => priority,
        }
    }

    fn predict_candidate_priority(
        &self,
        candidate: &Candidate,
        stage: &StagePlan,
        arithmetic: Arithmetic,
    ) -> CandidatePriority {
        let Ok(prepared) = candidate.prepare(stage) else {
            return CandidatePriority::LAST;
        };
        self.predict_optional_priority(
            prepared.estimate(),
            CandidatePriority::UNPREDICTED,
            arithmetic,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Monoid, Space};
    use cubek::compose::problem::{MapOp, ProblemComposition};
    use cubek::compose::{CostModelCoefficients, ExecutionPlan};
    use cubek::std::devices;
    use cubek::std::microkernel::CubeFootprint;
    use cubek::std::operand::OperandBindingSpec;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const R: Dimension = Dimension(0);
    const C: Dimension = Dimension(1);

    fn coefficients() -> CostModelCoefficients {
        CostModelCoefficients {
            unit_single_stage_overlap_ratio: 0.25,
            unit_multi_stage_overlap_ratio: 0.75,
            unit_decoded_overlap_ratio: 0.25,
            engine_overlap_ratio: 1.0,
        }
    }

    fn cast_stage(hw: &Hardware) -> StagePlan {
        let mut comp = ProblemComposition::new(Space::new(&[(R, 64), (C, 64)]));
        let input = comp.input(&[R, C]);
        let output = comp.map(MapOp::Cast, &[input]);
        comp.output(output);
        ExecutionPlan::plan(
            hw,
            comp,
            &[
                OperandBindingSpec::plain(input, F32),
                OperandBindingSpec::plain(output, F16),
            ],
        )
        .expect("cast stage plans on described hardware")
        .stages()[0]
            .clone()
    }

    #[test]
    fn priority_of_prepared_returns_unpredicted_when_estimate_absent() {
        let hw = devices::h100();
        let stage = cast_stage(&hw);
        let candidate = Candidate::list(&hw, &stage, coefficients())
            .into_iter()
            .find(|candidate| candidate.prepare(&stage).is_ok())
            .expect("cast stage has a preparing candidate");
        let prepared = Candidate::prepare_with_settings(&hw, &stage, &candidate.settings())
            .expect("prepare_with_settings succeeds without estimate");
        assert!(prepared.estimate().is_none());

        let predictor = Predictor::described(hw);
        let priority = predictor.priority_of_prepared(&prepared, Arithmetic::plain(F32));
        assert_eq!(priority, CandidatePriority::UNPREDICTED);
        assert_ne!(priority, CandidatePriority::LAST);
    }

    #[test]
    fn priority_of_prepared_returns_first_on_described_hardware() {
        let hw = devices::h100();
        let stage = cast_stage(&hw);
        let prepared = Candidate::list(&hw, &stage, coefficients())
            .into_iter()
            .find_map(|candidate| candidate.prepare(&stage).ok())
            .filter(|prepared| {
                prepared
                    .estimate()
                    .and_then(|estimate| estimate.demand)
                    .is_some()
            })
            .expect("cast stage has an estimated candidate with demand");

        let predictor = Predictor::described(hw);
        let priority = predictor.priority_of_prepared(&prepared, Arithmetic::plain(F32));
        assert_eq!(priority, CandidatePriority::FIRST);
    }

    fn reduction_stage(hw: &Hardware) -> StagePlan {
        let mut comp = ProblemComposition::new(Space::new(&[(R, 64), (C, 1024)]));
        let input = comp.input(&[R, C]);
        let output = comp.reduce(input, Monoid::Sum, &[C]);
        comp.output(output).dynamic(&[R, C]);
        ExecutionPlan::plan(
            hw,
            comp,
            &[
                OperandBindingSpec::plain(input, F32),
                OperandBindingSpec::plain(output, F32),
            ],
        )
        .expect("reduction stage plans on described hardware")
        .stages()[0]
            .clone()
    }

    #[test]
    fn priority_of_candidate_returns_last_on_decline() {
        let mut hw = devices::h100();
        devices::topology(&mut hw).max_cube_dim.1 = 1;
        devices::topology(&mut hw).max_units_per_cube = 32;
        let stage = reduction_stage(&hw);
        let declined = Candidate::list(&hw, &stage, coefficients())
            .into_iter()
            .find(|candidate| candidate.prepare(&stage).is_err())
            .expect("single-plane cube budget causes multi-plane candidates to decline");

        let predictor = Predictor::described(hw);
        let priority = predictor.priority_of_candidate(&declined, &stage, Arithmetic::plain(F32));
        assert_eq!(priority, CandidatePriority::LAST);
    }

    #[test]
    fn priority_of_candidate_returns_first_and_caches_preparation() {
        let hw = devices::h100();
        let stage = cast_stage(&hw);
        let candidate = Candidate::list(&hw, &stage, coefficients())
            .into_iter()
            .find(|candidate| {
                candidate
                    .prepare(&stage)
                    .ok()
                    .and_then(|prepared| prepared.estimate().and_then(|e| e.demand))
                    .is_some()
            })
            .expect("cast stage has a preparing candidate with demand");

        let predictor = Predictor::described(hw);
        let priority = predictor.priority_of_candidate(&candidate, &stage, Arithmetic::plain(F32));
        assert_eq!(priority, CandidatePriority::FIRST);
        let cached = candidate
            .prepare(&stage)
            .expect("cached preparation succeeds");
        assert!(cached.estimate().is_some());
    }

    #[test]
    fn priority_of_returns_unpredicted_when_estimate_lacks_demand() {
        let predictor = Predictor::described(devices::h100());
        let estimate = KernelEstimate {
            cubes: Some(1),
            cube: CubeFootprint {
                units: 32,
                shared_memory: 0,
            },
            demand: None,
            staging: None,
            work: None,
        };
        let priority = predictor.priority_of(Some(estimate), Arithmetic::plain(F32));
        assert_eq!(priority, CandidatePriority::UNPREDICTED);
        assert_ne!(priority, CandidatePriority::LAST);
    }
}

#[cfg(all(test, any(feature = "cuda", feature = "wgpu", feature = "metal")))]
mod gpu_tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek::rms_norm::kernels::{RmsNormCandidate, RmsNormKey, RmsNormRoutineProblem};
    use cubek::std::routine::EstimatedProblem;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const COLUMN_COUNT: usize = 4096;
    const ROW_COUNT: usize = 512;

    /// An RMS norm key over a prompt's rows of 4096 columns.
    fn norm_key() -> RmsNormKey {
        RmsNormKey::new(F32, COLUMN_COUNT, ROW_COUNT)
    }

    /// An RMS norm over a prompt's rows of 4096 columns.
    fn norm() -> RmsNormRoutineProblem {
        RmsNormRoutineProblem::from(&norm_key())
    }

    /// The estimate of the first setting that prepares [`norm`] on the device — the planes',
    /// cubes', then cube groups' floor, which every device prepares — and the norm's demand.
    fn lead_estimate(predictor: &Predictor) -> (KernelEstimate, Work) {
        let key = norm_key();
        let prepared = RmsNormCandidate::list_plane(predictor.hardware())
            .into_iter()
            .chain(RmsNormCandidate::list_cube(predictor.hardware()))
            .chain(RmsNormCandidate::list_cube_groups(predictor.hardware()))
            .find_map(|candidate| candidate.prepared(&key))
            .expect("a setting the device lists should prepare a norm over 4096 columns");
        let estimate = prepared.estimate().clone();
        let demand = estimate
            .demand
            .expect("prepared estimate carries the problem's demand");
        (estimate, demand)
    }

    /// A candidate that runs a launch after the first is predicted to take both: placed below
    /// the same first launch alone, rather than by its first or its slowest.
    #[test]
    fn a_second_launch_is_predicted_on_top_of_the_first() {
        let predictor = Predictor::on_device(&crate::CubeDevice::default().client());
        let (estimate, demand) = lead_estimate(&predictor);
        let arithmetic = Arithmetic::plain(F32);
        let alone =
            predictor.priority_of_launches(core::slice::from_ref(&estimate), demand, arithmetic);
        let twice =
            predictor.priority_of_launches(&[estimate.clone(), estimate], demand, arithmetic);
        if !crate::tune::predicted_on_device(&[alone, twice]) {
            return;
        }
        assert!(twice < alone, "{twice:?} against {alone:?}");
        assert!(twice > CandidatePriority::LAST, "{twice:?}");
    }

    /// A candidate that states no launch is tried last.
    #[test]
    fn no_launch_is_tried_last() {
        let predictor = Predictor::on_device(&crate::CubeDevice::default().client());
        let priority = predictor.priority_of_launches(&[], norm().demand(), Arithmetic::plain(F32));
        assert_eq!(priority, CandidatePriority::LAST);
    }
}
