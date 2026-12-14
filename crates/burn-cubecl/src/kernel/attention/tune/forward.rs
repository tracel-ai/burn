//! Choosing an attention's routine by measurement, in one of two autotunes: a call of many query
//! positions, and a call of one.

use super::super::attention_arrivals;
use crate::tune::{
    Arithmetic, Autotune, CandidatePriority, Ceiling, GroupPriority, Predictor, Roofline,
    TuneCandidate,
};
use cubecl::throughput::MemoryAccess;
use cubecl::tune::{LocalTuner, Tunable, TunableSet, local_tuner};
use cubecl::{CubeTuneId, Device};
use cubek::attention::{
    Attention, AttentionCandidate, AttentionKernel, AttentionKey, AttentionPrepared, AttentionRace,
    AttentionRoutineSettings, AttentionStrategy, AttentionTensors, AttentionWorkspace,
    AttentionWorkspaceBytes,
};
use cubek::std::tensor::PlainTensor;

/// The priority each autotune's routines ship at: a caller's to set, as in the matmul family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionAutotuneGroups {
    /// The many-positions autotune's.
    pub prefill: GroupPriority,
    /// The one-position autotune's.
    pub decode: GroupPriority,
}

impl AttentionAutotuneGroups {
    /// The priority of the autotune for this race.
    pub fn of(self, race: AttentionRace) -> GroupPriority {
        match race {
            AttentionRace::OneQuery => self.decode,
            AttentionRace::ManyQueries => self.prefill,
        }
    }

    /// Writes the attention of `tensors` through the fastest measured routine on `device`.
    ///
    /// # Assumptions
    ///
    /// The caller supplies the attended depth for tuning.
    /// The KV cache uses float tensors.
    /// The output and optional logsumexp buffers are disjoint from each other and from all inputs.
    /// Any attached workspace satisfies the [`AttentionWorkspace`] assumptions.
    ///
    /// # Panics
    ///
    /// Panics for packed KV caches. Use CubeK's [`AttentionStrategy::Heuristic`] for them.
    pub fn fastest(self, device: &Device, tensors: AttentionTensors, depth: usize) {
        let race = AttentionRace::from_problem(tensors.problem());
        launch_tuned(device, tensors, depth, self.of(race), false);
    }
}

impl Default for AttentionAutotuneGroups {
    fn default() -> Self {
        Self {
            prefill: GroupPriority::DEFAULT,
            decode: GroupPriority::DEFAULT,
        }
    }
}

/// Writes the caller's output through the fastest measured routine for the call's race.
pub(crate) fn launch_tuned(
    device: &Device,
    tensors: AttentionTensors,
    depth: usize,
    routines: GroupPriority,
    keep_arrivals: bool,
) {
    let client = tensors.client().clone();
    let id = CubeTuneId::new(&client, device);
    let predictor = Predictor::on_device(&client);
    let race = AttentionRace::from_problem(tensors.problem());
    let inputs = AttentionTuneInputs {
        tensors,
        device: device.clone(),
        depth,
        keep_arrivals,
    };
    match race {
        AttentionRace::ManyQueries => {
            static TUNER: LocalTuner<AttentionKey, CubeTuneId> = local_tuner!("prefill");
            let tunables = TUNER.init(&id, move || tunables(race, &predictor, routines));
            TUNER.execute(&id, &client, tunables, inputs);
        }
        AttentionRace::OneQuery => {
            static TUNER: LocalTuner<AttentionKey, CubeTuneId> = local_tuner!("decode");
            let tunables = TUNER.init(&id, move || tunables(race, &predictor, routines));
            TUNER.execute(&id, &client, tunables, inputs);
        }
    }
}

#[derive(Clone)]
struct AttentionTuneInputs {
    tensors: AttentionTensors,
    device: Device,
    depth: usize,
    keep_arrivals: bool,
}

impl AttentionTuneInputs {
    fn key(&self) -> AttentionKey {
        let mut key = self
            .tensors
            .key_at_depth(self.depth)
            .expect("Burn tunes attention over a float cache");
        // A candidate can request workspace when it launches.
        key.has_workspace = true;
        key
    }

    fn depth_read(&self) -> usize {
        self.depth.min(self.tensors.problem().key_count)
    }

    fn with_workspace(self, bytes: AttentionWorkspaceBytes) -> AttentionTensors {
        if bytes.held_by(self.tensors.problem().workspace).is_ok() {
            return self.tensors;
        }
        let client = self.tensors.client();
        let partials = client.empty(bytes.partials_bytes.max(4) as usize);
        let words = bytes.arrivals_bytes.div_ceil(size_of::<u32>() as u64);
        let arrivals = attention_arrivals(
            client,
            &self.device,
            &partials,
            words as usize,
            self.keep_arrivals,
        );
        let workspace = AttentionWorkspace {
            partials,
            arrivals,
            query: client.empty(bytes.query_bytes.max(4) as usize),
        };
        self.tensors.with_workspace(workspace)
    }
}

type AttentionAutotune = Autotune<AttentionKey, AttentionTuneInputs, ()>;

/// Measures at the attended depth even if the cache holds fewer keys when tuning begins.
fn raced_at_depth(_key: &AttentionKey, inputs: &AttentionTuneInputs) -> AttentionTuneInputs {
    let tensors = &inputs.tensors;
    let lengths = PlainTensor::from_u32s(tensors.client(), &[1], &[inputs.depth_read() as u32]);
    AttentionTuneInputs {
        tensors: tensors
            .clone()
            .with_lengths(lengths)
            .expect("one u32 length serves every sequence"),
        ..inputs.clone()
    }
}

fn tunables(
    race: AttentionRace,
    predictor: &Predictor,
    priority: GroupPriority,
) -> TunableSet<AttentionKey, AttentionTuneInputs, ()> {
    use AttentionKernel::*;
    let kernels: &[_] = match race {
        AttentionRace::ManyQueries => &[
            CubeStaged,
            CubeShuffle,
            HypercubeLastArrivalShuffle,
            HypercubeShufflePartial,
            HypercubeFragmentPartial,
            HypercubeStreamFragment,
        ],
        AttentionRace::OneQuery => &[
            HypercubeLastArrivalShuffle,
            HypercubeShufflePartial,
            CubeShuffle,
        ],
    };
    let mut autotune =
        AttentionAutotune::measured_on(AttentionTuneInputs::key, "at-depth", raced_at_depth);
    let routines = autotune.group("microkernel", priority);
    if race == AttentionRace::OneQuery {
        autotune = autotune.read_cold(one_query_roofline);
    }
    let mut kernels = kernels.to_vec();
    if predictor.hardware().plane_dim().is_err() {
        kernels.push(Unit);
    }
    autotune
        .prioritized(
            &routines,
            AttentionTuneCandidate::list(&kernels, predictor),
            AttentionTuneCandidate::launch,
        )
        .floor(unit_lead())
        .finish()
}

fn one_query_roofline(_key: &AttentionKey, inputs: &AttentionTuneInputs) -> Roofline {
    Roofline {
        client: inputs.tensors.client().clone(),
        ceiling: Ceiling::Memory(MemoryAccess::Read),
        work: inputs
            .tensors
            .one_query_work_at_depth(inputs.depth_read())
            .expect("Burn tunes attention over a float cache"),
    }
}

/// Both autotunes' floor: the unit kernel's lead.
fn unit_lead() -> Tunable<AttentionKey, AttentionTuneInputs, ()> {
    Tunable::new("unit-attention-lead", |inputs: AttentionTuneInputs| {
        let attention = Attention::new(AttentionStrategy::Specific(AttentionKernel::Unit));
        let bytes = attention.workspace_bytes(&inputs.tensors);
        attention
            .execute(&inputs.with_workspace(bytes))
            .map_err(|why| format!("the unit routine's lead does not serve this problem: {why:?}"))
    })
}

/// One attention kernel and setting, with its estimates timed at the device's peaks.
#[derive(Debug, Clone)]
struct AttentionTuneCandidate {
    candidate: AttentionCandidate,
    predictor: Predictor,
}

impl AttentionTuneCandidate {
    fn list(kernels: &[AttentionKernel], predictor: &Predictor) -> Vec<Self> {
        let available = AttentionCandidate::list(predictor.hardware());
        kernels
            .iter()
            .flat_map(|kernel| {
                available
                    .iter()
                    .filter(move |candidate| candidate.settings().kernel() == *kernel)
            })
            .cloned()
            .map(|candidate| Self {
                candidate,
                predictor: predictor.clone(),
            })
            .collect()
    }

    fn launch(&self, inputs: AttentionTuneInputs) -> Result<(), String> {
        let declined = |why| format!("{} does not serve this attention: {why:?}", self.strategy());
        let bytes = self
            .candidate
            .workspace_bytes(&inputs.tensors)
            .map_err(declined)?
            .unwrap_or_default();
        self.candidate
            .launch(&inputs.with_workspace(bytes))
            .map_err(declined)
    }
}

impl TuneCandidate for AttentionTuneCandidate {
    type Strategy = AttentionRoutineSettings;
    type Key = AttentionKey;
    type Blueprint = AttentionPrepared;

    fn strategy(&self) -> &Self::Strategy {
        self.candidate.settings()
    }

    fn priority(&self, key: &AttentionKey) -> CandidatePriority {
        let estimate = self
            .candidate
            .estimate(key)
            .unwrap_or_else(|why| panic!("could not estimate {}: {why:?}", self.strategy()));
        let Some(estimate) = estimate else {
            return CandidatePriority::LAST;
        };
        let arithmetic = Arithmetic::product(self.predictor.hardware(), key.elements.query);
        let Some(demand) = estimate.attention.demand else {
            return CandidatePriority::UNPREDICTED;
        };
        let launches: Vec<_> = estimate
            .query
            .into_iter()
            .chain(core::iter::once(estimate.attention))
            .chain(estimate.merge)
            .collect();
        self.predictor
            .priority_of_launches(&launches, demand, arithmetic)
    }

    fn blueprint(&self, key: &AttentionKey) -> Option<AttentionPrepared> {
        self.candidate
            .prepare(key)
            .unwrap_or_else(|why| panic!("could not prepare {}: {why:?}", self.strategy()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek::attention::{
        AttentionKeyElements, AttentionVisibility, QueryDimension, QueryLayout, QueryPlacement,
        ScoreScale,
    };
    use cubek::std::{Hardware, devices};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// `hw` offering the square `16×16×16` instruction for `f16` and for `f32`, summed in `f32`.
    fn offering(hw: Hardware) -> Hardware {
        let square = |element| MmaConfig {
            a_type: element,
            b_type: element,
            cd_type: F32,
            m: 16,
            n: 16,
            k: 16,
        };
        devices::offering_cmma(hw, [square(F16), square(F32)])
    }

    /// A causal `f16` prompt of `seq` positions, `heads` query heads over `kv_heads` key heads of
    /// dim 128, one batch.
    fn key(heads: usize, kv_heads: usize, seq: usize) -> AttentionKey {
        let visibility = AttentionVisibility::Causal {
            queries: QueryPlacement::Last,
        };
        AttentionKey::new(
            AttentionKeyElements::one(F16),
            heads,
            kv_heads,
            128,
            128,
            seq,
            seq,
            1,
            visibility,
            ScoreScale::Standard,
            None,
            false,
            QueryLayout::Dense {
                dimension: QueryDimension::new(seq, visibility),
            },
            true,
        )
    }

    /// A key whose query heads do not split over its key heads is declined by every candidate:
    /// tried after every candidate that runs, and claiming no launch.
    #[test]
    fn an_uneven_group_is_tried_last_and_claims_no_launch() {
        let uneven = key(6, 4, 2048);
        for candidate in AttentionTuneCandidate::list(
            &[AttentionKernel::Unit],
            &Predictor::described(devices::m2_pro()),
        ) {
            let settings = candidate.strategy();
            assert_eq!(
                candidate.priority(&uneven),
                CandidatePriority::LAST,
                "{settings}"
            );
            assert!(candidate.blueprint(&uneven).is_none(), "{settings}");
        }
    }

    /// A setting that prepares on the device is placed by its prediction, which never puts it
    /// with the declines: a prompt's and a decode step's keys alike.
    #[test]
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn a_setting_that_prepares_is_placed_above_the_declines() {
        let predictor = Predictor::on_device(&crate::CubeDevice::default().client());
        let lead =
            AttentionTuneCandidate::list(&[AttentionKernel::Unit], &predictor).swap_remove(0);
        for key in [key(32, 8, 1), key(32, 8, 4096)] {
            assert!(lead.blueprint(&key).is_some());
            assert!(lead.priority(&key) > CandidatePriority::LAST);
        }
    }

    /// On devices a dev machine cannot show, a cube routine's setting is tried last exactly where
    /// it claims no launch.
    #[test]
    fn a_decline_is_tried_last_and_claims_nothing() {
        let key = key(32, 8, 2048);
        for hw in [
            offering(devices::rdna_range()),
            offering(devices::cdna_wave64()),
            offering(devices::h100()),
            devices::wgpu_no_subgroups(),
            devices::cpu_12(),
        ] {
            for cube in AttentionTuneCandidate::list(
                &[AttentionKernel::CubeStaged],
                &Predictor::described(hw),
            ) {
                let declined = cube.blueprint(&key).is_none();
                let last = cube.priority(&key) == CandidatePriority::LAST;
                assert_eq!(declined, last, "{}", cube.strategy());
            }
        }
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn a_workspace_that_fits_is_reused() {
        use cubek::attention::AttentionScoring;

        let device = Device::Cpu(Default::default());
        let client = device.client();
        let tensor = || PlainTensor::zeros(&client, &[1, 1, 1, 4], [4, 4, 4, 1], F32);
        let tensors = AttentionTensors::new(
            &client,
            tensor(),
            tensor(),
            tensor(),
            PlainTensor::from_u32s(&client, &[1], &[1]),
            AttentionScoring::standard(AttentionVisibility::Attended),
            tensor(),
        )
        .expect("one query over one key");
        let required = AttentionWorkspaceBytes {
            partials_bytes: 256,
            arrivals_bytes: 4,
            query_bytes: 0,
        };
        let workspace = AttentionWorkspace::allocate(
            &client,
            required.covering(AttentionWorkspaceBytes {
                arrivals_bytes: 4096,
                ..AttentionWorkspaceBytes::ZERO
            }),
        );
        let capacity = workspace.capacity();
        let inputs = AttentionTuneInputs {
            tensors: tensors.with_workspace(workspace),
            device,
            depth: 1,
            keep_arrivals: false,
        };

        assert_eq!(
            inputs.with_workspace(required).problem().workspace,
            Some(capacity)
        );
    }

    /// **A race runs on the call's buffers.** A prompt's and a decode step's autotunes hand their
    /// candidates the call's own operands, and the output every candidate and the winner write is
    /// the call's.
    #[test]
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn a_race_runs_on_the_calls_buffers() {
        use crate::CubeDevice;
        use cubecl::std::tensor::TensorHandle;
        use cubecl::zspace::striding::row_major_contiguous_strides;
        use cubek::attention::AttentionScoring;

        let device = CubeDevice::default();
        let client = device.client();
        let (heads, kv_heads, head_dim) = (8, 2, 64);
        let zeros = |shape: [usize; 4]| {
            PlainTensor::zeros(&client, &shape, row_major_contiguous_strides(shape), F32)
        };
        let predictor = Predictor::on_device(&client);
        for queries in [1, 37] {
            let cache = [1, kv_heads, 256, head_dim];
            let visibility = AttentionVisibility::new(queries > 1, None, QueryPlacement::Last);
            let out = TensorHandle::new_contiguous(
                [1, queries, heads, head_dim],
                client.create_from_slice(&vec![0xff; queries * heads * head_dim * F32.size()]),
                F32,
            );
            let tensors = AttentionTensors::new(
                &client,
                zeros([1, heads, queries, head_dim]),
                zeros(cache),
                zeros(cache),
                PlainTensor::from_u32s(&client, &[1], &[queries as u32]),
                AttentionScoring::standard(visibility),
                PlainTensor::from_handle(out.clone()),
            )
            .expect("an even group of a float element");
            let race = AttentionRace::from_problem(tensors.problem());
            let call = AttentionTuneInputs {
                tensors,
                device: device.clone(),
                depth: queries,
                keep_arrivals: false,
            };
            let raced = tunables(race, &predictor, GroupPriority::DEFAULT)
                .generate_inputs(&call.key(), &call);
            let unit = Attention::new(AttentionStrategy::Specific(AttentionKernel::Unit));
            unit.execute(&raced.tensors)
                .expect("the unit kernel serves this attention");
            let bytes = client
                .read_one(out.handle)
                .expect("the output should read back");
            let (words, _) = bytes.as_chunks::<4>();
            assert!(
                words.iter().all(|word| f32::from_ne_bytes(*word) == 0.0),
                "{queries} queries"
            );
        }
    }
}
