//! The reduce routines' autotune: every routine at every setting the device lists
//! ([`ReduceCandidate::list`]), raced per problem, over the unit routine as the floor.

use crate::kernel::reduce::reduce_workspace;
use crate::tune::{
    Arithmetic, Autotune, CandidateIdentity, CandidatePriority, Ceiling, GroupPriority, Identity,
    Predictor, Roofline, TuneCandidate,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::throughput::MemoryAccess;
use cubecl::tune::{LocalTuner, TunableSet, local_tuner};
use cubecl::{CubeTuneId, Device};
use cubek::reduce::{
    Reduce, ReduceCandidate, ReduceKernel, ReduceKey, ReducePrepared, ReduceStrategy,
    ReduceTensors, ReduceWorkspaceBytes,
};
use cubek::std::routine::EstimatedProblem;
use std::sync::Arc;

/// What a candidate of the autotune is identified by: the candidate itself, or the floor by name.
type ReduceIdentity = CandidateIdentity<ReduceCandidate>;

/// The autotune as it is built, before it closes into its candidates.
type ReduceAutotune = Autotune<ReduceKey, ReduceTuneInputs, (), ReduceIdentity>;

/// The autotune's candidates, as the tuner holds them.
type ReduceTunables = Arc<TunableSet<ReduceKey, ReduceTuneInputs, (), ReduceIdentity>>;

static TUNER: LocalTuner<ReduceKey, CubeTuneId> = local_tuner!("reduce");

/// One reduction as the autotune runs it.
#[derive(Debug, Clone)]
pub(crate) struct ReduceTuneInputs {
    /// The operands, given no scratch: only a routine that declines without any pays for it.
    pub tensors: ReduceTensors,
    /// The scratch that serves every routine.
    pub workspace: ReduceWorkspaceBytes,
}

impl ReduceTuneInputs {
    fn key(&self) -> ReduceKey {
        ReduceKey {
            has_workspace: true,
            ..ReduceKey::from(&self.tensors)
        }
    }

    fn launch(&self, candidate: &ReduceCandidate) -> Result<(), String> {
        candidate
            .launch(&self.tensors)
            .or_else(|_| {
                let workspace = reduce_workspace(self.tensors.client(), self.workspace);
                candidate.launch(&self.tensors.with_workspace(workspace))
            })
            .map_err(|decline| decline.to_string())
    }
}

/// `inputs` reduced by the routine the autotune finds fastest for them on `device`. It never
/// refuses: the floor serves every problem.
pub(crate) fn launch_tuned(inputs: ReduceTuneInputs, device: &Device) {
    let client = inputs.tensors.client().clone();
    let id = CubeTuneId::new(&client, device);
    let tunables = tunables(&id, &client);
    TUNER.execute(&id, &client, tunables, inputs);
}

/// The candidate the tuner on `client`'s `device` found fastest for `key`, or `None` where no
/// reduction in this process has settled the key, by a round or from the winner one left on disk,
/// or the floor named apart won it: what a fused reduce runs, so it inherits the kernel the unfused
/// round chose.
#[cfg(feature = "fusion")]
pub(crate) fn fastest_tuned(
    client: &Client,
    device: &Device,
    key: &ReduceKey,
) -> Option<ReduceCandidate> {
    let id = CubeTuneId::new(client, device);
    let tunables = tunables(&id, client);
    TUNER.winner_identity(&id, &tunables, key)?.routine()
}

/// The autotune for the device `id` names, built on first touch. The one place it is built: a
/// tuner caches a set per initializer *type*, so a second `init` site would build a second set.
fn tunables(id: &CubeTuneId, client: &Client) -> ReduceTunables {
    let predictor = Predictor::on_device(client);
    TUNER.init(id, move || candidates(predictor.clone()))
}

/// One routine at one of its settings, as the autotune races it, on the device it was listed for.
#[derive(Debug, Clone)]
struct ReduceTuneCandidate {
    candidate: ReduceCandidate,
    /// The candidate's name, which the tuning cache is keyed by.
    name: String,
    predictor: Predictor,
}

impl ReduceTuneCandidate {
    fn new(candidate: ReduceCandidate, predictor: Predictor) -> Self {
        Self {
            name: candidate.name().to_string(),
            candidate,
            predictor,
        }
    }
}

impl TuneCandidate for ReduceTuneCandidate {
    type Strategy = String;
    type Key = ReduceKey;
    type Blueprint = ReducePrepared;

    fn strategy(&self) -> &String {
        &self.name
    }

    /// The routine's estimate at this setting, timed at the device's peaks, against the
    /// reduction's roofline, the arithmetic counted in `f32`.
    fn priority(&self, key: &ReduceKey) -> CandidatePriority {
        self.predictor.priority_of(
            self.candidate
                .prepared(key)
                .map(|prepared| prepared.estimate().clone()),
            Arithmetic::plain(ElemType::Float(FloatKind::F32)),
        )
    }

    fn blueprint(&self, key: &ReduceKey) -> Option<ReducePrepared> {
        self.candidate.prepared(key)
    }
}

/// Every routine's candidates on `hw`, identified by their routine and setting, over the unit
/// routine as the floor, which serves every problem on every device.
fn candidates(predictor: Predictor) -> TunableSet<ReduceKey, ReduceTuneInputs, (), ReduceIdentity> {
    let mut autotune = ReduceAutotune::new(ReduceTuneInputs::key);
    let tile = autotune.group("tile", GroupPriority::DEFAULT);
    let raced = ReduceCandidate::list(predictor.hardware())
        .into_iter()
        .map(|candidate| ReduceTuneCandidate::new(candidate, predictor.clone()))
        .collect();
    autotune
        .identified(
            &tile,
            raced,
            |raced: &ReduceTuneCandidate| ReduceIdentity::Routine(raced.candidate.clone()),
            |raced, inputs: ReduceTuneInputs| inputs.launch(&raced.candidate),
        )
        .bounded(|_, inputs: &ReduceTuneInputs| Roofline {
            client: inputs.tensors.client().clone(),
            ceiling: Ceiling::Memory(MemoryAccess::Read),
            work: inputs.tensors.demand(),
        })
        .floor(ReduceIdentity::named(
            "unit-direct-reduce floor",
            |inputs: ReduceTuneInputs| {
                Reduce::new(ReduceStrategy::Specific(ReduceKernel::Unit))
                    .launch(inputs.tensors)
                    .map_err(|error| error.to_string())
            },
        ))
        .finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Geometry;
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    use cubecl::{prelude::CubeElement, std::tensor::TensorHandle};
    use cubek::reduce::ReduceElements;
    use cubek::reduce::ReduceOperation;
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    use cubek::reduce::{ReduceOutputMode, ReduceWorkspace};
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    use cubek::std::Hardware;
    use cubek::std::devices;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const ROW_LEN: usize = 16;

    /// The key of sums of `rows` rows of [`ROW_LEN`] values, in `elements`.
    fn key_of_rows_in(rows: usize, elements: ReduceElements) -> ReduceKey {
        ReduceKey::stated(
            &Geometry::row_major(&[rows, ROW_LEN]),
            &Geometry::row_major(&[rows, 1]),
            1,
            ReduceOperation::Sum,
            elements,
        )
    }

    /// The key of sums of `rows` rows of [`ROW_LEN`] values, in f32.
    fn key_of_rows(rows: usize) -> ReduceKey {
        key_of_rows_in(
            rows,
            ReduceElements::for_operation(ReduceOperation::Sum, F32, None),
        )
    }

    /// The first candidate on `predictor`'s device whose name starts with `routine`.
    fn raced(routine: &str, predictor: Predictor) -> ReduceTuneCandidate {
        let candidate = ReduceCandidate::list(predictor.hardware())
            .into_iter()
            .find(|candidate| candidate.name().starts_with(routine))
            .expect("the routine lists a setting on every device");
        ReduceTuneCandidate::new(candidate, predictor)
    }

    /// A candidate that prepares on the device is placed by its prediction, which never puts it
    /// with the declines.
    #[test]
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn a_candidate_that_prepares_is_placed_above_the_declines() {
        let unit = raced(
            "unit-direct-reduce",
            Predictor::on_device(&cubecl::test_device().client()),
        );
        for rows in [8, 1 << 18] {
            assert!(unit.priority(&key_of_rows(rows)) > CandidatePriority::LAST);
        }
    }

    #[test]
    fn a_candidate_that_declines_the_key_comes_last() {
        let declining = raced(
            "cube-staged-reduce",
            Predictor::described(devices::lacking_every_feature(devices::m2_pro())),
        );
        assert_eq!(declining.priority(&key_of_rows(8)), CandidatePriority::LAST);
    }

    /// The scratch is the last-arrival hypercube's alone, so no other winner pays for zeroing it.
    #[test]
    fn only_the_last_arrival_hypercube_declines_without_scratch() {
        let with_scratch = ReduceKey {
            has_workspace: true,
            ..key_of_rows_in(
                1,
                ReduceElements::for_operation(ReduceOperation::Sum, F32, None),
            )
        };
        let without_scratch = key_of_rows(1);
        let needing_scratch: Vec<_> = ReduceCandidate::list(&devices::m2_pro())
            .into_iter()
            .filter(|candidate| {
                candidate.prepared(&with_scratch).is_some()
                    && candidate.prepared(&without_scratch).is_none()
            })
            .map(|candidate| candidate.name().to_string())
            .collect();

        assert!(!needing_scratch.is_empty());
        assert!(
            needing_scratch
                .iter()
                .all(|name| name.starts_with("hypercube-last-arrival")),
            "{needing_scratch:?}"
        );
    }

    #[test]
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn every_candidate_sums_a_long_row_from_inputs_without_scratch() {
        const VALUE_COUNT: usize = 70_001;
        let client = cubecl::test_device().client();
        let values: Vec<f32> = (0..VALUE_COUNT).map(|i| (i % 7) as f32).collect();
        let expected: f32 = values.iter().sum();
        let input = TensorHandle::new_contiguous(
            [1, VALUE_COUNT],
            client.create_from_slice(f32::as_bytes(&values)),
            F32,
        );
        let elements = ReduceElements::for_operation(ReduceOperation::Sum, F32, None);
        let key = ReduceKey {
            has_workspace: true,
            ..ReduceKey::stated(
                &Geometry::row_major(&[1, VALUE_COUNT]),
                &Geometry::row_major(&[1, 1]),
                1,
                ReduceOperation::Sum,
                elements,
            )
        };
        let mut ran = Vec::new();
        for candidate in ReduceCandidate::list(&Hardware::from_client(&client)) {
            if candidate.prepared(&key).is_none() {
                continue;
            }
            let out = client.empty(size_of::<f32>());
            let inputs = ReduceTuneInputs {
                tensors: ReduceTensors::new(
                    &client,
                    input.clone().binding(),
                    TensorHandle::new_contiguous([1, 1], out.clone(), F32).binding(),
                    1,
                    ReduceOperation::Sum,
                    elements,
                )
                .expect("a row and its sum are in the reduction's domain"),
                workspace: ReduceWorkspace::bytes_for(
                    &client,
                    &[1, VALUE_COUNT],
                    1,
                    ReduceOperation::Sum,
                    elements,
                    ReduceOutputMode::Single,
                ),
            };
            if inputs.launch(&candidate).is_err() {
                continue;
            }
            let bytes = client.read_one(out).expect("the sum is read back");
            assert_eq!(f32::from_bytes(&bytes), [expected], "{candidate}");
            ran.push(candidate.name().to_string());
        }
        println!("ran {ran:?}");
        let device_splits_rows = ReduceCandidate::list(&Hardware::from_client(&client))
            .iter()
            .any(|candidate| {
                candidate.name().starts_with("hypercube-last-arrival")
                    && candidate.prepared(&key).is_some()
            });
        assert_eq!(
            device_splits_rows,
            ran.iter()
                .any(|name| name.starts_with("hypercube-last-arrival")),
        );
    }

    /// A sum no caller asks for: it accumulates in less than it reads.
    #[cfg(all(
        feature = "fusion",
        any(feature = "cuda", feature = "wgpu", feature = "metal")
    ))]
    #[test]
    fn a_key_no_reduction_settled_has_no_fastest_candidate() {
        let device = cubecl::test_device();
        let key = key_of_rows_in(
            4,
            ReduceElements {
                input: ElemType::Float(FloatKind::F64),
                accumulator: ElemType::Float(FloatKind::F16),
                out: F32,
            },
        );
        assert!(fastest_tuned(&device.client(), &device, &key).is_none());
    }
}
