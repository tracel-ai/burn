//! Choosing an attention's routine by measurement, in one of two autotunes: a call of many query
//! positions, and a call of one.

use super::super::ArrivalCounterReserver;
use crate::tune::{
    Arithmetic, Autotune, CandidatePriority, Ceiling, GroupPriority, Predictor, Roofline,
    TuneCandidate,
};
use alloc::{vec, vec::Vec};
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
    /// Selects the group priority for `race`.
    ///
    /// # Guarantees
    ///
    /// Returns `self.decode` for [`AttentionRace::OneQuery`] and `self.prefill` for
    /// [`AttentionRace::ManyQueries`].
    pub fn of(self, race: AttentionRace) -> GroupPriority {
        match race {
            AttentionRace::OneQuery => self.decode,
            AttentionRace::ManyQueries => self.prefill,
        }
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

/// Runs forward attention through the fastest measured routine for each race on a device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionAutotune {
    groups: AttentionAutotuneGroups,
}

impl AttentionAutotune {
    /// Configures forward attention autotuning with `groups`.
    pub fn new(groups: AttentionAutotuneGroups) -> Self {
        Self { groups }
    }

    /// Writes the attention of `tensors` through the fastest measured routine on `device`.
    ///
    /// # Assumptions
    ///
    /// `device` matches `tensors.client()`.
    /// The KV cache uses float tensors.
    /// `tensors.problem()` has non-zero batch, query, head, and value extents, and
    /// `depth.min(key_count) <= u32::MAX`.
    /// Every operand element type is supported by `device` for arithmetic and buffer usage.
    /// The output and optional logsumexp buffers are disjoint from each other and from all inputs.
    /// Any attached workspace satisfies the [`AttentionWorkspace`] assumptions.
    ///
    /// # Guarantees
    ///
    /// Measures on `device` when no winner is settled for the call's race and writes the output,
    /// and logsumexp when bound, into `tensors`' caller-allocated buffers.
    ///
    /// # Panics
    ///
    /// Panics for packed KV caches (use CubeK's [`AttentionStrategy::Heuristic`] for them), zero
    /// problem extents, or operand element types unsupported by `device`.
    pub fn execute(&self, device: &Device, tensors: AttentionTensors, depth: usize) {
        launch_tuned_race(self.groups, device, tensors, depth);
    }
}

static PREFILL_TUNER: LocalTuner<AttentionKey, CubeTuneId> = local_tuner!("prefill");
static DECODE_TUNER: LocalTuner<AttentionKey, CubeTuneId> = local_tuner!("decode");

fn launch_tuned_race(
    groups: AttentionAutotuneGroups,
    device: &Device,
    tensors: AttentionTensors,
    depth_count: usize,
) {
    let race = AttentionRace::from_problem(tensors.problem());
    let client = tensors.client().clone();
    let id = CubeTuneId::new(&client, device);
    let predictor = Predictor::on_device(&client);
    let routines = groups.of(race);
    let inputs = AttentionTuneInputs {
        tensors,
        device: device.clone(),
        depth_count,
        keep_arrivals: race == AttentionRace::OneQuery,
    };
    let tuner = match race {
        AttentionRace::ManyQueries => &PREFILL_TUNER,
        AttentionRace::OneQuery => &DECODE_TUNER,
    };
    let tunables = tuner.init(&id, move || tunables(race, &predictor, routines));
    tuner.execute(&id, &client, tunables, inputs);
}

#[derive(Clone)]
struct AttentionTuneInputs {
    pub tensors: AttentionTensors,
    pub device: Device,
    pub depth_count: usize,
    pub keep_arrivals: bool,
}

impl AttentionTuneInputs {
    fn key(&self) -> AttentionKey {
        let mut key = self
            .tensors
            .key_at_depth(self.depth_count)
            .expect("Burn tunes attention over a float cache");
        // A candidate can request workspace when it launches.
        key.has_workspace = true;
        key
    }

    fn depth_read(&self) -> usize {
        self.depth_count.min(self.tensors.problem().key_count)
    }
}

fn attach_workspace(
    inputs: AttentionTuneInputs,
    bytes: AttentionWorkspaceBytes,
) -> Result<AttentionTensors, String> {
    if bytes.held_by(inputs.tensors.problem().workspace).is_ok() {
        return Ok(inputs.tensors);
    }
    let partials_bytes = usize::try_from(bytes.partials_bytes.max(4)).map_err(|_| {
        format!(
            "workspace partials size {} exceeds usize",
            bytes.partials_bytes
        )
    })?;
    let words =
        usize::try_from(bytes.arrivals_bytes.div_ceil(size_of::<u32>() as u64)).map_err(|_| {
            format!(
                "workspace arrivals size {} exceeds usize",
                bytes.arrivals_bytes
            )
        })?;
    let query_bytes = usize::try_from(bytes.query_bytes.max(4))
        .map_err(|_| format!("workspace query size {} exceeds usize", bytes.query_bytes))?;
    let client = inputs.tensors.client();
    let partials = client.empty(partials_bytes);
    let arrivals = ArrivalCounterReserver::reserve(
        client,
        &inputs.device,
        &partials,
        words,
        inputs.keep_arrivals,
    );
    let workspace = AttentionWorkspace {
        partials,
        arrivals,
        query: client.empty(query_bytes),
    };
    Ok(inputs.tensors.with_workspace(workspace))
}

type ForwardAutotune = Autotune<AttentionKey, AttentionTuneInputs, ()>;

/// Measures at the attended depth even if the cache holds fewer keys when tuning begins,
/// pre-attaching one workspace covering every candidate so no timed candidate allocates.
fn raced_at_depth(
    inputs: &AttentionTuneInputs,
    candidates: &[AttentionCandidate],
) -> AttentionTuneInputs {
    let tensors = &inputs.tensors;
    let lengths = PlainTensor::from_u32s(tensors.client(), &[1], &[inputs.depth_read() as u32]);
    let raced = AttentionTuneInputs {
        tensors: tensors
            .clone()
            .with_lengths(lengths)
            .expect("one u32 length serves every sequence"),
        ..inputs.clone()
    };
    let required = candidates
        .iter()
        .filter_map(|candidate| candidate.workspace_bytes(&raced.tensors).ok().flatten())
        .fold(
            Attention::new(AttentionStrategy::Specific(AttentionKernel::Unit))
                .workspace_bytes(&raced.tensors),
            AttentionWorkspaceBytes::covering,
        );
    match attach_workspace(raced.clone(), required) {
        Ok(tensors) => AttentionTuneInputs { tensors, ..raced },
        Err(_) => raced,
    }
}

fn kernels_for_race(race: AttentionRace, predictor: &Predictor) -> Vec<AttentionKernel> {
    use AttentionKernel::*;
    let mut kernels = match race {
        AttentionRace::ManyQueries => vec![
            CubeStaged,
            CubeShuffle,
            HypercubeLastArrivalShuffle,
            HypercubeShufflePartial,
            HypercubeFragmentPartial,
            HypercubeStreamFragment,
        ],
        AttentionRace::OneQuery => vec![
            HypercubeLastArrivalShuffle,
            HypercubeShufflePartial,
            CubeShuffle,
        ],
    };
    if predictor.hardware().plane_dim().is_err() {
        kernels.push(Unit);
    }
    kernels
}

fn tunables(
    race: AttentionRace,
    predictor: &Predictor,
    priority: GroupPriority,
) -> TunableSet<AttentionKey, AttentionTuneInputs, ()> {
    let kernels = kernels_for_race(race, predictor);
    let launchers = AttentionCandidateLauncher::list(&kernels, predictor);
    let race_candidates: Vec<_> = launchers
        .iter()
        .map(|launcher| launcher.candidate.clone())
        .collect();
    let mut autotune = ForwardAutotune::measured_on(
        AttentionTuneInputs::key,
        "at-depth",
        move |_key: &AttentionKey, inputs: &AttentionTuneInputs| {
            raced_at_depth(inputs, &race_candidates)
        },
    );
    let routines = autotune.group("microkernel", priority);
    if race == AttentionRace::OneQuery {
        autotune = autotune.read_cold(one_query_roofline);
    }
    autotune
        .prioritized(&routines, launchers, AttentionCandidateLauncher::launch)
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
        let tensors = attach_workspace(inputs, bytes)?;
        attention
            .execute(&tensors)
            .map_err(|why| format!("the unit routine's lead does not serve this problem: {why:?}"))
    })
}

/// One attention kernel and setting, with its estimates timed at the device's peaks.
#[derive(Debug, Clone)]
struct AttentionCandidateLauncher {
    candidate: AttentionCandidate,
    predictor: Predictor,
}

impl AttentionCandidateLauncher {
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
        let tensors = attach_workspace(inputs, bytes)?;
        self.candidate.launch(&tensors).map_err(declined)
    }

    fn warn_estimate_failed(&self, why: impl core::fmt::Debug) -> CandidatePriority {
        log::warn!("could not estimate {}: {why:?}", self.strategy());
        CandidatePriority::LAST
    }

    fn warn_prepare_failed(&self, why: impl core::fmt::Debug) -> Option<AttentionPrepared> {
        log::warn!("could not prepare {}: {why:?}", self.strategy());
        None
    }
}

impl TuneCandidate for AttentionCandidateLauncher {
    type Strategy = AttentionRoutineSettings;
    type Key = AttentionKey;
    type Blueprint = AttentionPrepared;

    fn strategy(&self) -> &Self::Strategy {
        self.candidate.settings()
    }

    fn priority(&self, key: &AttentionKey) -> CandidatePriority {
        let estimate = match self.candidate.estimate(key) {
            Ok(Some(estimate)) => estimate,
            Ok(None) => return CandidatePriority::LAST,
            Err(why) => return self.warn_estimate_failed(why),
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
        match self.candidate.prepare(key) {
            Ok(prepared) => prepared,
            Err(why) => self.warn_prepare_failed(why),
        }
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
            false,
            QueryLayout::Dense {
                dimension: QueryDimension::new(seq, visibility),
            },
            true,
        )
    }

    #[test]
    fn groups_of_selects_race_priority() {
        let groups = AttentionAutotuneGroups {
            prefill: GroupPriority::ABOVE_DEFAULT,
            decode: GroupPriority::OFF,
        };
        assert_eq!(
            groups.of(AttentionRace::ManyQueries),
            GroupPriority::ABOVE_DEFAULT
        );
        assert_eq!(groups.of(AttentionRace::OneQuery), GroupPriority::OFF);
    }

    #[test]
    fn kernels_for_race_includes_unit_only_without_plane_dim() {
        let with_planes = Predictor::described(devices::h100());
        let without_planes = Predictor::described(devices::wgpu_no_subgroups());
        assert!(
            !kernels_for_race(AttentionRace::OneQuery, &with_planes)
                .contains(&AttentionKernel::Unit)
        );
        assert!(
            kernels_for_race(AttentionRace::OneQuery, &without_planes)
                .contains(&AttentionKernel::Unit)
        );
    }

    /// A key whose query heads do not split over its key heads is declined by every candidate:
    /// tried after every candidate that runs, and claiming no launch.
    #[test]
    fn an_uneven_group_is_tried_last_and_claims_no_launch() {
        let uneven = key(6, 4, 2048);
        for candidate in AttentionCandidateLauncher::list(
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
            AttentionCandidateLauncher::list(&[AttentionKernel::Unit], &predictor).swap_remove(0);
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
            for cube in AttentionCandidateLauncher::list(
                &[AttentionKernel::CubeStaged],
                &Predictor::described(hw),
            ) {
                let declined = cube.blueprint(&key).is_none();
                let last = cube.priority(&key) == CandidatePriority::LAST;
                assert_eq!(declined, last, "{}", cube.strategy());
            }
        }
    }

    #[cfg(feature = "cpu")]
    fn cpu_single_query_tensors() -> (Device, AttentionTensors) {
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
        (device, tensors)
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn a_workspace_that_fits_is_reused() {
        let (device, tensors) = cpu_single_query_tensors();
        let required = AttentionWorkspaceBytes {
            partials_bytes: 256,
            arrivals_bytes: 4,
            query_bytes: 0,
        };
        let workspace = AttentionWorkspace::allocate(
            tensors.client(),
            required.covering(AttentionWorkspaceBytes {
                arrivals_bytes: 4096,
                ..AttentionWorkspaceBytes::ZERO
            }),
        );
        let capacity = workspace.capacity();
        let inputs = AttentionTuneInputs {
            tensors: tensors.with_workspace(workspace),
            device,
            depth_count: 1,
            keep_arrivals: false,
        };

        assert_eq!(
            attach_workspace(inputs, required)
                .expect("workspace fits")
                .problem()
                .workspace,
            Some(capacity)
        );
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn attach_workspace_allocates_when_missing() {
        let (device, tensors) = cpu_single_query_tensors();
        let required = AttentionWorkspaceBytes {
            partials_bytes: 256,
            arrivals_bytes: 8,
            query_bytes: 16,
        };
        let inputs = AttentionTuneInputs {
            tensors,
            device,
            depth_count: 1,
            keep_arrivals: false,
        };

        let attached = attach_workspace(inputs, required).expect("workspace allocates");
        assert!(required.held_by(attached.problem().workspace).is_ok());
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn attach_workspace_replaces_undersized_workspace() {
        let (device, tensors) = cpu_single_query_tensors();
        let small = AttentionWorkspaceBytes {
            partials_bytes: 16,
            arrivals_bytes: 4,
            query_bytes: 0,
        };
        let large = AttentionWorkspaceBytes {
            partials_bytes: 512,
            arrivals_bytes: 16,
            query_bytes: 32,
        };
        let workspace = AttentionWorkspace::allocate(tensors.client(), small);
        let inputs = AttentionTuneInputs {
            tensors: tensors.with_workspace(workspace),
            device,
            depth_count: 1,
            keep_arrivals: false,
        };

        let attached = attach_workspace(inputs, large).expect("workspace grows");
        assert!(large.held_by(attached.problem().workspace).is_ok());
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
                depth_count: queries,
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
