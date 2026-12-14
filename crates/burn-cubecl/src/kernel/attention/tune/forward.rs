//! Choosing an attention's routine by measurement, in one of two autotunes: a call of many query
//! positions, and a call of one.
//!
//! The routines serve GQA natively, each key head read once per box. They attend the first
//! `len` positions of a cache with the queries bottom-right aligned, so a call is raced at the
//! depth its caller states ([`AttentionKey`]), never at how many positions a cache holds.

use super::super::kept_arrivals;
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

/// The priority each autotune's routines ship at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionAutotuneGroups {
    /// The many-positions autotune's.
    pub prefill: GroupPriority,
    /// The one-position autotune's.
    pub decode: GroupPriority,
}

impl AttentionAutotuneGroups {
    /// The priority of the routines in this race.
    pub fn of(self, race: AttentionRace) -> GroupPriority {
        match race {
            AttentionRace::OneQuery => self.decode,
            AttentionRace::ManyQueries => self.prefill,
        }
    }

    /// Run the fastest measured routine on a float cache, writing the caller's output.
    /// The tuning depth describes the attended prefix, which may be shorter than the cache.
    ///
    /// # Panics
    ///
    /// Panics for a packed cache or if no routine can serve the call.
    pub fn launch(self, device: &Device, tensors: AttentionTensors, depth: usize) {
        static PREFILL: LocalTuner<AttentionKey, CubeTuneId> = local_tuner!("prefill");
        static DECODE: LocalTuner<AttentionKey, CubeTuneId> = local_tuner!("decode");
        let race = AttentionRace::from_problem(tensors.problem());
        let tuner = match race {
            AttentionRace::OneQuery => &DECODE,
            AttentionRace::ManyQueries => &PREFILL,
        };
        let client = tensors.client().clone();
        let id = CubeTuneId::new(&client, device);
        let predictor = Predictor::on_device(&client);
        let tunables = tuner.init(&id, move || candidates(race, &predictor, self.of(race)));
        tuner.execute(
            &id,
            &client,
            tunables,
            Inputs {
                tensors,
                device: device.clone(),
                depth,
            },
        );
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

#[derive(Clone)]
struct Inputs {
    tensors: AttentionTensors,
    device: Device,
    depth: usize,
}

impl Inputs {
    fn key(&self) -> AttentionKey {
        let mut key = self
            .tensors
            .key_at_depth(self.depth)
            .expect("Burn tunes float attention");
        // The winning candidate gets its exact workspace at launch.
        key.has_workspace = true;
        key
    }

    /// Measure each sequence at the requested depth without changing the caller's lengths.
    fn raced_at_depth(&self) -> Self {
        let depth = self.depth.min(self.tensors.problem().key_count) as u32;
        let lengths = PlainTensor::from_u32s(self.tensors.client(), &[1], &[depth]);
        let tensors = self
            .tensors
            .clone()
            .with_lengths(lengths)
            .expect("one length for all sequences");
        Self {
            tensors,
            device: self.device.clone(),
            depth: self.depth,
        }
    }
}

fn candidates(
    race: AttentionRace,
    predictor: &Predictor,
    priority: GroupPriority,
) -> TunableSet<AttentionKey, Inputs, ()> {
    let mut autotune = Autotune::<AttentionKey, Inputs, ()>::measured_on(
        Inputs::key,
        "at-depth",
        |_: &AttentionKey, inputs: &Inputs| inputs.raced_at_depth(),
    );
    let routines = autotune.group("microkernel", priority);
    if race == AttentionRace::OneQuery {
        // A decode reads the cache once. A prompt reads warm activations from the previous layer.
        autotune = autotune.read_cold(one_query_roofline);
    }
    let measure_unit = predictor.hardware().plane_dim().is_err();
    let candidates = AttentionTuneCandidate::list(race, predictor)
        .into_iter()
        .filter(|candidate| measure_unit || candidate.strategy().kernel() != AttentionKernel::Unit)
        .collect();
    autotune
        .prioritized(&routines, candidates, AttentionTuneCandidate::launch)
        .floor(Tunable::new("unit-attention-lead", |inputs: Inputs| {
            Attention::new(AttentionStrategy::Specific(AttentionKernel::Unit))
                .execute(&inputs.tensors)
                .map_err(|why| format!("the unit routine does not serve this problem: {why:?}"))
        }))
        .finish()
}

fn one_query_roofline(_key: &AttentionKey, inputs: &Inputs) -> Roofline {
    Roofline {
        client: inputs.tensors.client().clone(),
        ceiling: Ceiling::Memory(MemoryAccess::Read),
        work: inputs
            .tensors
            .one_query_work_at_depth(inputs.depth)
            .expect("Burn tunes float attention"),
    }
}

#[derive(Debug, Clone)]
struct AttentionTuneCandidate {
    candidate: AttentionCandidate,
    predictor: Predictor,
}

impl AttentionTuneCandidate {
    fn list(race: AttentionRace, predictor: &Predictor) -> Vec<Self> {
        AttentionCandidate::list_for(predictor.hardware(), race)
            .into_iter()
            .map(|candidate| Self {
                candidate,
                predictor: predictor.clone(),
            })
            .collect()
    }

    fn launch(&self, inputs: Inputs) -> Result<(), String> {
        let mut tensors = inputs.tensors;
        let bytes = self
            .candidate
            .workspace_bytes(&tensors)
            .map_err(|why| format!("attention preparation failed: {why:?}"))?
            .ok_or_else(|| format!("{} does not serve this problem", self.strategy()))?;
        if bytes != AttentionWorkspaceBytes::ZERO {
            let client = tensors.client();
            let length =
                |bytes: u64| usize::try_from(bytes.max(4)).expect("workspace size fits usize");
            let workspace = AttentionWorkspace {
                partials: client.empty(length(bytes.partials_bytes)),
                query: client.empty(length(bytes.query_bytes)),
                arrivals: kept_arrivals(
                    client,
                    &inputs.device,
                    length(bytes.arrivals_bytes).div_ceil(4),
                )
                .handle,
            };
            tensors = tensors.with_workspace(workspace);
        }
        self.candidate
            .launch(&tensors)
            .map_err(|why| format!("attention launch failed: {why:?}"))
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
        let Some(estimate) = self
            .candidate
            .estimate(key)
            .expect("attention preparation failed")
        else {
            return CandidatePriority::LAST;
        };
        let arithmetic = Arithmetic::product(self.predictor.hardware(), key.elements.query);
        if estimate.query.is_none() && estimate.merge.is_none() {
            return self
                .predictor
                .priority_of(Some(estimate.attention), arithmetic);
        }
        let Some(demand) = estimate.attention.demand else {
            return CandidatePriority::UNPREDICTED;
        };
        let launches = estimate
            .query
            .into_iter()
            .chain([estimate.attention])
            .chain(estimate.merge)
            .collect::<Vec<_>>();
        self.predictor
            .priority_of_launches(&launches, demand, arithmetic)
    }

    fn blueprint(&self, key: &AttentionKey) -> Option<AttentionPrepared> {
        self.candidate
            .prepare(key)
            .expect("attention preparation failed")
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
            AttentionRace::ManyQueries,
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
            AttentionTuneCandidate::list(AttentionRace::ManyQueries, &predictor).swap_remove(0);
        for key in [key(32, 8, 1), key(32, 8, 4096)] {
            assert!(lead.blueprint(&key).is_some());
            assert!(lead.priority(&key) > CandidatePriority::LAST);
        }
    }

    /// On devices a dev machine cannot show, a setting is tried last exactly where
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
            for candidate in
                AttentionTuneCandidate::list(AttentionRace::ManyQueries, &Predictor::described(hw))
            {
                let declined = candidate.blueprint(&key).is_none();
                let last = candidate.priority(&key) == CandidatePriority::LAST;
                assert_eq!(declined, last, "{}", candidate.strategy());
            }
        }
    }

    /// The race writes the caller's output at the tuning depth. The winner must still read
    /// the caller's original lengths.
    #[test]
    #[cfg(any(feature = "cpu", feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn a_race_shares_output_but_preserves_the_calls_lengths() {
        use crate::ops::{from_data, into_data_sync};
        use burn_backend::TensorData;
        use cubek::attention::AttentionScoring;

        let device = Device::default();
        let client = device.client();
        let zeros = |shape: [usize; 4]| from_data(TensorData::zeros::<f32, _>(shape), &device);
        let values = from_data(TensorData::from([[[[0.0f32; 32], [2.0; 32]]]]), &device);
        let predictor = Predictor::on_device(&client);
        for queries in [1, 2] {
            let out = zeros([1, queries, 1, 32]);
            let tensors = AttentionTensors::new(
                &client,
                zeros([1, 1, queries, 32]).plain(),
                zeros([1, 1, 2, 32]).plain(),
                values.clone().plain(),
                PlainTensor::from_u32s(&client, &[1], &[1]),
                AttentionScoring::standard(AttentionVisibility::Attended),
                out.clone().plain(),
            )
            .unwrap();
            let race = AttentionRace::from_problem(tensors.problem());
            let call = Inputs {
                tensors,
                device: device.clone(),
                depth: 2,
            };
            let raced = candidates(race, &predictor, GroupPriority::DEFAULT)
                .generate_inputs(&call.key(), &call);
            let unit = Attention::new(AttentionStrategy::Specific(AttentionKernel::Unit));
            unit.execute(&raced.tensors).unwrap();
            assert_eq!(
                into_data_sync(out.clone()).try_to_vec::<f32>().unwrap(),
                vec![1.0; queries * 32]
            );
            unit.execute(&call.tensors).unwrap();
            assert_eq!(
                into_data_sync(out).try_to_vec::<f32>().unwrap(),
                vec![0.0; queries * 32]
            );
        }
    }
}
