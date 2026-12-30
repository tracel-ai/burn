//! Choosing an attention's routine by measurement, in one of two autotunes: a call of many query
//! positions, and a call of one.

use super::super::ArrivalCounterReserver;
use crate::tune::{
    Arithmetic, Autotune, CandidatePriority, Ceiling, GroupPriority, Predictor, Roofline,
    TuneCandidate,
};
use alloc::{vec, vec::Vec};
use cubecl::throughput::MemoryAccess;
use cubecl::tile::launch::Decline;
use cubecl::tune::{LocalTuner, Tunable, TunableSet, local_tuner};
use cubecl::{CubeTuneId, Device};
use cubek::attention::{
    Attention, AttentionCandidate, AttentionEstimate, AttentionKernel, AttentionKey,
    AttentionPagePool, AttentionPrepared, AttentionRace, AttentionRoutineProblem,
    AttentionRoutineSettings, AttentionStrategy, AttentionTensors, AttentionWorkspace,
    AttentionWorkspaceBytes, QueryLayout, QueryOrder,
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
    /// `tensors.problem()` has non-zero batch, query, head, and value extents,
    /// `depth.min(key_count) <= u32::MAX`, `query_count <= u32::MAX`, and for
    /// [`QueryLayout::EndToEnd`] `total_count <= u32::MAX`.
    /// Every operand element type is supported by `device` for arithmetic and buffer usage.
    /// The output and optional logsumexp buffers are disjoint from each other and from all inputs.
    /// Any attached workspace satisfies the [`AttentionWorkspace`] assumptions.
    ///
    /// # Guarantees
    ///
    /// Measures on `device` when no winner is settled for the call's race and writes the output,
    /// and logsumexp when bound, into `tensors`' caller-allocated buffers.
    /// Serves every float KV cache.
    /// Launches nothing when it returns an error.
    ///
    /// # Errors
    ///
    /// Why CubeK's [`AttentionStrategy::Heuristic`] declines a packed KV cache on `device`. Read
    /// the cache as floats instead: the routines left to race, if any, run many times longer.
    ///
    /// # Panics
    ///
    /// Panics for zero problem extents or operand element types unsupported by `device`.
    pub fn execute(
        &self,
        device: &Device,
        tensors: AttentionTensors,
        depth: usize,
    ) -> Result<(), Decline> {
        admit_cache(&tensors)?;
        launch_tuned_race(self.groups, device, tensors, depth);
        Ok(())
    }
}

/// Admits every float cache, which the race's floor serves, and the packed caches CubeK's own rule
/// finds a routine for.
fn admit_cache(tensors: &AttentionTensors) -> Result<(), Decline> {
    match tensors.problem().cache.packed() {
        Some(_) => Attention::new(AttentionStrategy::Heuristic).admit(tensors),
        None => Ok(()),
    }
}

static PREFILL_TUNER: LocalTuner<AttentionKey, CubeTuneId> = local_tuner!("prefill");
static DECODE_TUNER: LocalTuner<AttentionKey, CubeTuneId> = local_tuner!("decode");
static PACKED_DECODE_TUNER: LocalTuner<AttentionKey, CubeTuneId> = local_tuner!("decode-packed");

fn launch_tuned_race(
    groups: AttentionAutotuneGroups,
    device: &Device,
    tensors: AttentionTensors,
    depth_count: usize,
) {
    let problem = tensors.problem();
    let race = AttentionRace::from_problem(problem);
    let packed = problem.cache.packed().is_some();
    let client = tensors.client().clone();
    let id = CubeTuneId::new(&client, device);
    let predictor = Predictor::on_device(&client);
    let routines = groups.of(race);
    let inputs = AttentionTuneInputs {
        tensors,
        device: device.clone(),
        depth_count,
        keep_arrivals: true,
    };
    let tuner = match (race, packed) {
        (AttentionRace::ManyQueries, _) => &PREFILL_TUNER,
        (AttentionRace::OneQuery, false) => &DECODE_TUNER,
        (AttentionRace::OneQuery, true) => &PACKED_DECODE_TUNER,
    };
    let tunables = tuner.init(&id, move || tunables(race, packed, &predictor, routines));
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
        let mut key = self.tensors.key_at_depth(self.depth_raced());
        // A candidate can request workspace when it launches.
        key.has_workspace = true;
        key
    }

    fn depth_read(&self) -> usize {
        self.depth_count.min(self.tensors.problem().key_count)
    }

    /// The keys its race measures it at, which its key states: calls measured alike share a race.
    fn depth_raced(&self) -> usize {
        raced_depth(self.tensors.problem(), self.depth_read())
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

/// Input tag passed to [`Autotune::measured_on`]: names depth-clamped, spread-page,
/// populated-query-ends measurement so persisted winners from earlier measurement layouts are
/// invalidated.
const MEASURED_INPUTS: &str = "at-depth-spread-pages-ends";

const MICROKERNEL_GROUP: &str = "microkernel";
const SHUFFLE_GROUP: &str = "shuffle";
const FRAGMENT_GROUP: &str = "fragment";

/// Fragment-based split-K kernels raced in their own group during single-query decode.
const ONE_QUERY_FRAGMENT_KERNELS: [AttentionKernel; 2] = [
    AttentionKernel::HypercubeLastArrivalFragment,
    AttentionKernel::HypercubeFragmentPartial,
];

/// Builds `[sequence_count * sequence_page_count]` page indices spanning distinct pool pages
/// across every sequence's active window so split-K candidates measure at DRAM bandwidth.
///
/// # Assumptions
///
/// `pool.pool_page_count >= 1`, `pool.sequence_page_count >= 1`, and
/// `pool.page_position_count >= 1`.
fn spread_page_entries(pool: AttentionPagePool, depth_count: usize) -> Vec<u32> {
    let active_page_count = depth_count
        .div_ceil(pool.page_position_count)
        .clamp(1, pool.sequence_page_count);
    let pool_page_count = pool.pool_page_count.min(u32::MAX as usize);
    (0..pool.sequence_count)
        .flat_map(|sequence| {
            (0..pool.sequence_page_count).map(move |column| {
                ((sequence * active_page_count + column) % pool_page_count) as u32
            })
        })
        .collect()
}

/// Replaces a multi-page paged cache's page table with [`spread_page_entries`] so autotune does
/// not measure repeated hits on a single page.
fn spread_pages(tensors: AttentionTensors, depth_count: usize) -> AttentionTensors {
    let Some(pool) = tensors.page_pool() else {
        return tensors;
    };
    if pool.pool_page_count <= 1 || pool.sequence_count == 0 {
        return tensors;
    }
    let entries = spread_page_entries(pool, depth_count);
    let pages = PlainTensor::from_u32s(
        tensors.client(),
        &[pool.sequence_count, pool.sequence_page_count],
        &entries,
    );
    tensors
        .with_pages(pages)
        .expect("spread page table matches the admitted paged cache")
}

/// Populates cumulative query ends for [`QueryLayout::EndToEnd`] so null/empty walk spans still
/// race real work; returns `tensors` unchanged for dense layouts.
fn with_raced_query_ends(tensors: AttentionTensors) -> AttentionTensors {
    let problem = tensors.problem();
    let QueryLayout::EndToEnd { total_count } = problem.queries else {
        return tensors;
    };
    let step = problem.query_count as u32;
    let total = total_count as u32;
    let mut cumulative = 0u32;
    let ends: Vec<u32> = (0..problem.batch_count)
        .map(|_| {
            cumulative = cumulative.saturating_add(step).min(total);
            cumulative
        })
        .collect();
    let ends = PlainTensor::from_u32s(tensors.client(), &[problem.batch_count], &ends);
    tensors
        .with_query_ends(ends)
        .expect("cumulative u32 ends matching batch_count serve end-to-end queries")
}

/// The most keys a prompt over a packed cache is measured at. Each cube of a routine that reads one
/// walks every key, so their times grow alike with the depth: a deeper race would elect the same
/// winner, minutes later.
const RACED_KEYS_OF_PACKED_PROMPT: usize = 2048;

/// The most keys one query over a packed cache is measured at: enough that every cube sharing them
/// walks hundreds, past which the times grow alike with the depth.
const RACED_KEYS_OF_PACKED_QUERY: usize = 65_536;

/// The keys a call of `problem` attending `depth` of them is measured at: every one, but over a
/// packed cache no more than [`RACED_KEYS_OF_PACKED_PROMPT`] for a prompt and
/// [`RACED_KEYS_OF_PACKED_QUERY`] for one query.
fn raced_depth(problem: &AttentionRoutineProblem, depth: usize) -> usize {
    let raced = match (problem.cache.packed(), AttentionRace::from_problem(problem)) {
        (Some(_), AttentionRace::ManyQueries) => depth.min(RACED_KEYS_OF_PACKED_PROMPT),
        (Some(_), AttentionRace::OneQuery) => depth.min(RACED_KEYS_OF_PACKED_QUERY),
        (None, _) => depth,
    };
    raced.max(problem.query_count).min(problem.key_count)
}

/// Measures at [`raced_depth`] even if the cache holds fewer keys when tuning begins, spreading
/// multi-page caches across distinct pool pages, populating end-to-end query ends so
/// null/empty walk spans still race real work, and pre-attaching one workspace covering every
/// candidate so no timed candidate allocates.
fn raced_at_depth(
    inputs: &AttentionTuneInputs,
    candidates: &[AttentionCandidate],
) -> AttentionTuneInputs {
    let tensors = &inputs.tensors;
    let depth = inputs.depth_raced();
    let lengths = PlainTensor::from_u32s(tensors.client(), &[1], &[depth as u32]);
    let raced_tensors = tensors
        .clone()
        .with_lengths(lengths)
        .expect("one u32 length serves every sequence");
    let raced_tensors = with_raced_query_ends(raced_tensors);
    let raced = AttentionTuneInputs {
        tensors: spread_pages(raced_tensors, depth),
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

fn with_unit_without_plane(
    mut kernels: Vec<AttentionKernel>,
    predictor: &Predictor,
) -> Vec<AttentionKernel> {
    if predictor.hardware().plane_dim().is_err() {
        kernels.push(AttentionKernel::Unit);
    }
    kernels
}

fn many_queries_kernels(predictor: &Predictor) -> Vec<AttentionKernel> {
    use AttentionKernel::*;
    with_unit_without_plane(
        vec![
            CubeStaged,
            CubeShuffle,
            HypercubeLastArrivalShuffle,
            HypercubeShufflePartial,
            HypercubeFragmentPartial,
            HypercubeStreamFragment,
        ],
        predictor,
    )
}

fn one_query_shuffle_kernels(predictor: &Predictor) -> Vec<AttentionKernel> {
    use AttentionKernel::*;
    with_unit_without_plane(
        vec![
            HypercubeLastArrivalShuffle,
            HypercubeShufflePartial,
            CubeShuffle,
        ],
        predictor,
    )
}

fn one_query_fragment_launchers(predictor: &Predictor) -> Vec<AttentionCandidateLauncher> {
    let mut launchers = AttentionCandidateLauncher::list(&ONE_QUERY_FRAGMENT_KERNELS, predictor);
    let staged_decode = AttentionCandidateLauncher::list(&[AttentionKernel::CubeStaged], predictor)
        .into_iter()
        .filter(|launcher| match launcher.candidate.settings() {
            AttentionRoutineSettings::CubeStaged(s) => {
                s.queries == QueryOrder::LastFirst && s.microkernel.is_decode_held_query()
            }
            _ => false,
        });
    launchers.extend(staged_decode);
    launchers
}

fn candidates_of(launchers: &[AttentionCandidateLauncher]) -> Vec<AttentionCandidate> {
    launchers
        .iter()
        .map(|launcher| launcher.candidate.clone())
        .collect()
}

fn forward_autotune(candidates: Vec<AttentionCandidate>) -> ForwardAutotune {
    ForwardAutotune::measured_on(
        AttentionTuneInputs::key,
        MEASURED_INPUTS,
        move |_key: &AttentionKey, inputs: &AttentionTuneInputs| {
            raced_at_depth(inputs, &candidates)
        },
    )
}

fn many_queries_tunables(
    predictor: &Predictor,
    priority: GroupPriority,
) -> TunableSet<AttentionKey, AttentionTuneInputs, ()> {
    let launchers = AttentionCandidateLauncher::list(&many_queries_kernels(predictor), predictor);
    let mut autotune = forward_autotune(candidates_of(&launchers));
    let routines = autotune.group(MICROKERNEL_GROUP, priority);
    autotune
        .prioritized(&routines, launchers, AttentionCandidateLauncher::launch)
        .floor(unit_lead())
        .finish()
}

/// Builds the single-query decode tunable set, racing shuffle and fragment families in separate
/// `group_ending_alone` groups at equal `priority` so roofline early stopping or patience inside
/// one family never starves the other.
fn one_query_tunables(
    predictor: &Predictor,
    priority: GroupPriority,
) -> TunableSet<AttentionKey, AttentionTuneInputs, ()> {
    let shuffle_launchers =
        AttentionCandidateLauncher::list(&one_query_shuffle_kernels(predictor), predictor);
    let fragment_launchers = one_query_fragment_launchers(predictor);
    let mut race_candidates = candidates_of(&shuffle_launchers);
    race_candidates.extend(candidates_of(&fragment_launchers));
    let mut autotune = forward_autotune(race_candidates).read_cold(one_query_roofline);
    let shuffle = autotune.group_ending_alone(SHUFFLE_GROUP, priority);
    let fragment = autotune.group_ending_alone(FRAGMENT_GROUP, priority);
    autotune
        .prioritized(
            &shuffle,
            shuffle_launchers,
            AttentionCandidateLauncher::launch,
        )
        .prioritized(
            &fragment,
            fragment_launchers,
            AttentionCandidateLauncher::launch,
        )
        .floor(unit_lead())
        .finish()
}

/// Builds the single-query decode tunable set of a packed cache, every family in one group: the
/// cube that decodes its keys into shared memory is the one routine of the fragment family that
/// reads such a cache, too few settings for a group of their own to run out of patience on.
fn one_packed_query_tunables(
    predictor: &Predictor,
    priority: GroupPriority,
) -> TunableSet<AttentionKey, AttentionTuneInputs, ()> {
    let mut launchers =
        AttentionCandidateLauncher::list(&one_query_shuffle_kernels(predictor), predictor);
    launchers.extend(one_query_fragment_launchers(predictor));
    let mut autotune = forward_autotune(candidates_of(&launchers)).read_cold(one_query_roofline);
    let routines = autotune.group(MICROKERNEL_GROUP, priority);
    autotune
        .prioritized(&routines, launchers, AttentionCandidateLauncher::launch)
        .floor(unit_lead())
        .finish()
}

fn tunables(
    race: AttentionRace,
    packed: bool,
    predictor: &Predictor,
    priority: GroupPriority,
) -> TunableSet<AttentionKey, AttentionTuneInputs, ()> {
    match (race, packed) {
        (AttentionRace::ManyQueries, _) => many_queries_tunables(predictor, priority),
        (AttentionRace::OneQuery, false) => one_query_tunables(predictor, priority),
        (AttentionRace::OneQuery, true) => one_packed_query_tunables(predictor, priority),
    }
}

fn one_query_roofline(_key: &AttentionKey, inputs: &AttentionTuneInputs) -> Roofline {
    Roofline {
        client: inputs.tensors.client().clone(),
        ceiling: Ceiling::Memory(MemoryAccess::Read),
        work: inputs.tensors.one_query_work_at_depth(inputs.depth_read()),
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

    /// Where the time `estimate` predicts for `key` places this candidate.
    fn predicted_priority(
        &self,
        key: &AttentionKey,
        estimate: &AttentionEstimate,
    ) -> CandidatePriority {
        let arithmetic = Arithmetic::product(self.predictor.hardware(), key.elements.query);
        let Some(demand) = estimate.attention.demand else {
            return CandidatePriority::UNPREDICTED;
        };
        let launches: Vec<_> = estimate
            .query
            .iter()
            .chain(core::iter::once(&estimate.attention))
            .chain(&estimate.merge)
            .cloned()
            .collect();
        self.predictor
            .priority_of_launches(&launches, demand, arithmetic)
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
        // The settings that spill run up to fifteen times the fastest, so the race would spend
        // itself on them where nothing reports the spill.
        self.predictor.lower_for_unreported_spill(
            self.predicted_priority(key, &estimate),
            &estimate.attention,
        )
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
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    use crate::tune::WorkerLimits;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek::attention::{
        AttentionKeyElements, AttentionVisibility, KeyFixup, KvBitWidths, PackedLayout,
        QueryDimension, QueryLayout, QueryPlacement, ScoreScale,
    };
    use cubek::std::{Hardware, devices};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const FOUR_BITS: PackedLayout = PackedLayout {
        bits: KvBitWidths {
            key_bits: 4,
            value_bits: 4,
        },
        fixup: KeyFixup::RoundOnly,
    };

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
            anchor: QueryPlacement::Last,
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
            None,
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

    /// Only a call over a packed cache is measured short of the keys it attends, a prompt sooner
    /// than one query, and never at fewer keys than it has queries.
    #[test]
    fn only_a_packed_cache_is_raced_short_of_its_depth() {
        let raced = |query_count, packed| {
            let key = AttentionKey {
                key_count: 262_144,
                packed,
                ..key(8, 2, query_count)
            };
            let problem = AttentionRoutineProblem::try_from(&key).expect("a key states a problem");
            raced_depth(&problem, 200_000)
        };

        assert_eq!(raced(512, Some(FOUR_BITS)), 2048);
        assert_eq!(raced(16_384, Some(FOUR_BITS)), 16_384);
        assert_eq!(raced(1, Some(FOUR_BITS)), 65_536);
        for query_count in [1, 512] {
            assert_eq!(raced(query_count, None), 200_000);
        }
    }

    #[test]
    fn one_query_shuffle_kernels_include_unit_only_without_plane_dim() {
        let with_planes = Predictor::described(devices::h100());
        let without_planes = Predictor::described(devices::wgpu_no_subgroups());
        let shuffle = one_query_shuffle_kernels(&with_planes);
        assert!(shuffle.contains(&AttentionKernel::HypercubeLastArrivalShuffle));
        assert!(shuffle.contains(&AttentionKernel::HypercubeShufflePartial));
        assert!(shuffle.contains(&AttentionKernel::CubeShuffle));
        assert!(!shuffle.contains(&AttentionKernel::Unit));
        assert!(one_query_shuffle_kernels(&without_planes).contains(&AttentionKernel::Unit));
    }

    #[test]
    fn many_queries_kernels_include_unit_only_without_plane_dim() {
        let with_planes = Predictor::described(devices::h100());
        let without_planes = Predictor::described(devices::wgpu_no_subgroups());
        assert!(!many_queries_kernels(&with_planes).contains(&AttentionKernel::Unit));
        assert!(many_queries_kernels(&without_planes).contains(&AttentionKernel::Unit));
    }

    #[test]
    fn one_query_tunables_include_fragment_partial_and_invalidate_old_cache() {
        for hw in [
            offering(devices::h100()),
            offering(devices::m2_pro()),
            offering(devices::strix_halo()),
            devices::wgpu_no_subgroups(),
            devices::cpu_12(),
        ] {
            let predictor = Predictor::described(hw);
            let shuffle_count = AttentionCandidateLauncher::list(
                &one_query_shuffle_kernels(&predictor),
                &predictor,
            )
            .len();
            let fragment_count = one_query_fragment_launchers(&predictor).len();
            let built = one_query_tunables(&predictor, GroupPriority::DEFAULT);
            // Candidates: shuffle + fragment + floor (`unit_lead`) + group layout marker.
            assert_eq!(built.len(), shuffle_count + fragment_count + 2);

            let single_group = {
                let launchers = AttentionCandidateLauncher::list(
                    &one_query_shuffle_kernels(&predictor),
                    &predictor,
                );
                let mut autotune = ForwardAutotune::measured_on(
                    AttentionTuneInputs::key,
                    "at-depth",
                    |_key: &AttentionKey, inputs: &AttentionTuneInputs| inputs.clone(),
                );
                let routines = autotune.group(MICROKERNEL_GROUP, GroupPriority::DEFAULT);
                autotune
                    .prioritized(&routines, launchers, AttentionCandidateLauncher::launch)
                    .floor(unit_lead())
                    .finish()
            };
            assert_ne!(built.compute_checksum(), single_group.compute_checksum());
        }
    }

    /// A decode over a packed cache races the settings of a float one, grouped apart from it.
    #[test]
    fn a_packed_decode_races_the_same_settings_grouped_apart() {
        for hw in [offering(devices::h100()), offering(devices::m2_pro())] {
            let predictor = Predictor::described(hw);
            let float = one_query_tunables(&predictor, GroupPriority::DEFAULT);
            let packed = one_packed_query_tunables(&predictor, GroupPriority::DEFAULT);
            assert_eq!(packed.len(), float.len());
            assert_ne!(packed.compute_checksum(), float.compute_checksum());
        }
    }

    #[test]
    fn one_query_fragment_candidates_prepare_with_mma_and_decline_without() {
        let decode_key = key(32, 8, 1);
        for hw in [
            offering(devices::h100()),
            offering(devices::strix_halo()),
            offering(devices::cdna_wave64()),
            offering(devices::m2_pro()),
        ] {
            let predictor = Predictor::described(hw);
            let prepared = one_query_fragment_launchers(&predictor)
                .iter()
                .filter(|launcher| {
                    launcher.blueprint(&decode_key).is_some()
                        && launcher.priority(&decode_key) > CandidatePriority::LAST
                })
                .count();
            assert!(prepared > 0);
        }

        for hw in [
            offering(devices::rdna_range()),
            devices::wgpu_no_subgroups(),
            devices::cpu_12(),
        ] {
            let predictor = Predictor::described(hw);
            for launcher in one_query_fragment_launchers(&predictor) {
                assert!(launcher.blueprint(&decode_key).is_none());
                assert_eq!(launcher.priority(&decode_key), CandidatePriority::LAST);
            }
        }
    }

    #[test]
    fn one_query_fragment_launchers_include_thirty_four_decode_cube_staged_settings_on_manual_mma()
    {
        let mma_hw = devices::offering_mma(
            devices::without_matrix_instructions(devices::h100()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        let mma_predictor = Predictor::described(mma_hw);
        let staged_on_mma: Vec<_> = one_query_fragment_launchers(&mma_predictor)
            .into_iter()
            .filter(|launcher| launcher.strategy().kernel() == AttentionKernel::CubeStaged)
            .collect();
        assert_eq!(staged_on_mma.len(), 34);
        let decode_key = key(32, 8, 1);
        assert!(
            staged_on_mma.iter().all(|launcher| {
                launcher.blueprint(&decode_key).is_some()
                    && launcher.priority(&decode_key) > CandidatePriority::LAST
            }),
            "all thirty-four decode CubeStaged candidates should prepare and rank above LAST"
        );
    }

    #[test]
    fn one_query_fragment_launchers_exclude_cube_staged_settings_without_manual_mma() {
        for non_mma in [
            offering(devices::without_matrix_instructions(devices::m2_pro())),
            devices::wgpu_no_subgroups(),
            devices::cpu_12(),
        ] {
            let predictor = Predictor::described(non_mma);
            let staged_count = one_query_fragment_launchers(&predictor)
                .into_iter()
                .filter(|launcher| launcher.strategy().kernel() == AttentionKernel::CubeStaged)
                .count();
            assert_eq!(staged_count, 0);
        }
    }

    #[test]
    fn spread_page_entries_avoids_batch_aliasing_when_table_matches_pool() {
        let pool = AttentionPagePool {
            pool_page_count: 128,
            sequence_count: 4,
            sequence_page_count: 128,
            page_position_count: 64,
        };
        let entries = spread_page_entries(pool, 1536);
        assert_eq!(entries.len(), 4 * 128);
        let active_pages = 24;
        let mut active = alloc::collections::BTreeSet::new();
        for seq in 0..4 {
            for col in 0..active_pages {
                let page = entries[seq * 128 + col];
                assert!(page < 128);
                assert!(active.insert(page), "duplicate active page {page}");
            }
        }
        assert_eq!(active.len(), 4 * active_pages);
    }

    #[test]
    fn spread_page_entries_wraps_across_two_page_pool() {
        let pool = AttentionPagePool {
            pool_page_count: 2,
            sequence_count: 4,
            sequence_page_count: 4,
            page_position_count: 64,
        };
        let entries = spread_page_entries(pool, 256);
        for seq in 0..4 {
            assert_eq!(&entries[seq * 4..(seq + 1) * 4], &[0, 1, 0, 1]);
        }
        let one_active = spread_page_entries(pool, 64);
        assert_eq!(one_active[0], 0);
        assert_eq!(one_active[4], 1);
    }

    #[test]
    fn spread_page_entries_handles_edge_depths() {
        let pool = AttentionPagePool {
            pool_page_count: 4,
            sequence_count: 3,
            sequence_page_count: 2,
            page_position_count: 64,
        };
        for depth in [0, 1, 65, 512] {
            let entries = spread_page_entries(pool, depth);
            assert_eq!(entries.len(), 6);
            assert!(entries.iter().all(|&page| page < 4));
        }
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

    /// `query_count` queries attending `depth_count` keys of a cache of 131,072, packed at four bits
    /// where `packed` holds and in `f32` elsewhere.
    #[cfg(feature = "cpu")]
    fn cpu_inputs_at_depth(
        query_count: usize,
        depth_count: usize,
        packed: bool,
    ) -> AttentionTuneInputs {
        use cubecl::zspace::striding::row_major_contiguous_strides;
        use cubek::attention::{
            AttentionCache, AttentionQueries, AttentionScoring, KvSource, PackedAttentionCache,
            PackedAttentionOperand,
        };
        const KEYS_COUNT: usize = 131_072;
        const COORDS_COUNT: usize = 8;

        let device = Device::Cpu(Default::default());
        let client = device.client();
        let zeros = |shape: [usize; 4]| {
            PlainTensor::zeros(&client, &shape, row_major_contiguous_strides(shape), F32)
        };
        let floats = || zeros([1, 1, KEYS_COUNT, COORDS_COUNT]);
        let operand = || PackedAttentionOperand {
            words: PlainTensor::from_u32s(&client, &[1, 1, KEYS_COUNT, 1], &vec![0; KEYS_COUNT]),
            norms: zeros([1, 1, KEYS_COUNT, 1]),
            codebook: PlainTensor::zeros(&client, &[16], [1], F32),
        };
        let cache = match packed {
            true => AttentionCache::Packed(PackedAttentionCache::new(
                operand(),
                operand(),
                FOUR_BITS.bits,
                None,
            )),
            false => AttentionCache::float(floats(), floats()),
        };
        let queries = AttentionQueries::Dense {
            query: zeros([1, 1, query_count, COORDS_COUNT]),
            lengths: PlainTensor::from_u32s(&client, &[1], &[depth_count as u32]),
        };
        let visibility = AttentionVisibility::new(query_count > 1, None, QueryPlacement::Last);
        let tensors = AttentionTensors::attention(
            &client,
            queries,
            KvSource::new(cache),
            AttentionScoring::standard(visibility),
            zeros([1, query_count, 1, COORDS_COUNT]),
        )
        .expect("a cache of these widths is read");
        AttentionTuneInputs {
            tensors,
            device,
            depth_count,
            keep_arrivals: false,
        }
    }

    /// Prompts over a packed cache share the race of the most keys one is measured at, however
    /// deep they are, and so do calls of one query. Shallower ones and a float cache keep a race a
    /// depth.
    #[test]
    #[cfg(feature = "cpu")]
    fn calls_deeper_than_they_are_raced_share_a_race() {
        let key = |query_count, depth_count, packed| {
            cpu_inputs_at_depth(query_count, depth_count, packed).key()
        };
        let deepest = 131_072;

        for (query_count, raced) in [
            (512, RACED_KEYS_OF_PACKED_PROMPT),
            (1, RACED_KEYS_OF_PACKED_QUERY),
        ] {
            let at_raced = key(query_count, raced, true);
            assert_eq!(key(query_count, deepest, true), at_raced);
            assert_eq!(at_raced.key_count, raced);
            assert_ne!(key(query_count, raced / 2, true), at_raced);
            assert_ne!(
                key(query_count, deepest, false),
                key(query_count, raced, false)
            );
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
            AttentionScoring::standard(AttentionVisibility::All),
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

    #[cfg(feature = "cpu")]
    fn cpu_paged_tensors(
        pool_pages: usize,
    ) -> (Device, AttentionTensors, cubecl::std::tensor::TensorHandle) {
        use cubecl::std::tensor::TensorHandle;
        use cubek::attention::AttentionScoring;

        let device = Device::Cpu(Default::default());
        let client = device.client();
        let make = |shape: [usize; 4], values: &[f32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let handle = TensorHandle::new_contiguous(shape, client.create_from_slice(&bytes), F32);
            PlainTensor::from_handle(handle)
        };
        let query = make([1, 1, 1, 4], &[0.0; 4]);
        let key = make([pool_pages, 1, 2, 4], &vec![0.0; pool_pages * 8]);
        let mut value_data = Vec::with_capacity(pool_pages * 8);
        for page in 0..pool_pages {
            value_data.extend(core::iter::repeat_n((2 * page + 1) as f32, 8));
        }
        let value = make([pool_pages, 1, 2, 4], &value_data);
        let out = TensorHandle::new_contiguous(
            [1, 1, 1, 4],
            client.create_from_slice(&vec![0u8; 4 * size_of::<f32>()]),
            F32,
        );
        let tensors = AttentionTensors::paged(
            &client,
            query,
            key,
            value,
            PlainTensor::from_u32s(&client, &[1, 2], &[0, 0]),
            PlainTensor::from_u32s(&client, &[1], &[4]),
            AttentionScoring::standard(AttentionVisibility::All),
            PlainTensor::from_handle(out.clone()),
        )
        .expect("paged cpu tensors");
        (device, tensors, out)
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn raced_at_depth_spreads_pages_without_mutating_caller() {
        let (device, tensors, out) = cpu_paged_tensors(2);
        let client = tensors.client().clone();
        let inputs = AttentionTuneInputs {
            tensors,
            device,
            depth_count: 4,
            keep_arrivals: false,
        };
        let raced = raced_at_depth(&inputs, &[]);
        let unit = Attention::new(AttentionStrategy::Specific(AttentionKernel::Unit));
        let read_out = || {
            let bytes = client.read_one(out.handle.clone()).expect("output reads");
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_ne_bytes(*chunk))
                .collect::<Vec<_>>()
        };

        // Raced inputs spread across page 0 (1.0) and page 1 (3.0) -> average 2.0.
        unit.execute(&raced.tensors)
            .expect("unit executes on raced");
        assert_eq!(read_out(), [2.0; 4]);

        // Caller's original tensors still read page 0 twice -> average 1.0.
        let workspace =
            AttentionWorkspace::allocate(&client, unit.workspace_bytes(&inputs.tensors));
        unit.execute(&inputs.tensors.with_workspace(workspace))
            .expect("unit executes on caller");
        assert_eq!(read_out(), [1.0; 4]);
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn raced_at_depth_leaves_single_page_pool_and_sequence_cache_unchanged() {
        let (device, paged, _) = cpu_paged_tensors(1);
        let single_pool = AttentionTuneInputs {
            tensors: paged,
            device,
            depth_count: 4,
            keep_arrivals: false,
        };
        let raced_single = raced_at_depth(&single_pool, &[]);
        assert_eq!(
            raced_single.tensors.page_pool(),
            single_pool.tensors.page_pool()
        );

        let (device, dense) = cpu_single_query_tensors();
        let dense_inputs = AttentionTuneInputs {
            tensors: dense,
            device,
            depth_count: 1,
            keep_arrivals: false,
        };
        let raced_dense = raced_at_depth(&dense_inputs, &[]);
        assert_eq!(raced_dense.tensors.page_pool(), None);
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn raced_at_depth_workspace_covers_fragment_partial_candidates() {
        let (device, tensors, _) = cpu_paged_tensors(2);
        let hw = offering(devices::h100());
        let candidates: Vec<_> = AttentionCandidate::list(&hw)
            .into_iter()
            .filter(|candidate| {
                candidate.settings().kernel() == AttentionKernel::HypercubeFragmentPartial
            })
            .collect();
        let inputs = AttentionTuneInputs {
            tensors,
            device,
            depth_count: 4,
            keep_arrivals: false,
        };
        let raced = raced_at_depth(&inputs, &candidates);
        let mut expected = Attention::new(AttentionStrategy::Specific(AttentionKernel::Unit))
            .workspace_bytes(&raced.tensors);
        for candidate in &candidates {
            if let Ok(Some(bytes)) = candidate.workspace_bytes(&raced.tensors) {
                expected = expected.covering(bytes);
            }
        }
        assert!(expected.held_by(raced.tensors.problem().workspace).is_ok());
    }

    /// A decode's settings race in the order their estimates predict, but for those that spill
    /// on a device whose compiler reports no spill: they go down.
    #[test]
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn a_decode_is_lowered_for_an_unreported_spill() {
        let predictor = Predictor::on_device(&crate::CubeDevice::default().client());
        let spills_unreported = WorkerLimits::of(predictor.hardware())
            .is_some_and(|limits| limits.unreported_spill_registers_count.is_some());
        let launchers =
            AttentionCandidateLauncher::list(&one_query_shuffle_kernels(&predictor), &predictor);
        let lowered_count = |packed| {
            let key = AttentionKey {
                key_count: 65_536,
                packed,
                ..key(8, 2, 1)
            };
            launchers
                .iter()
                .filter_map(|launcher| Some((launcher, launcher.candidate.estimate(&key).ok()??)))
                .filter(|(launcher, estimate)| {
                    launcher.priority(&key) != launcher.predicted_priority(&key, estimate)
                })
                .count()
        };

        for packed in [None, Some(FOUR_BITS)] {
            assert_eq!(lowered_count(packed) > 0, spills_unreported, "{packed:?}");
        }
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
            let raced = tunables(race, false, &predictor, GroupPriority::DEFAULT)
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
