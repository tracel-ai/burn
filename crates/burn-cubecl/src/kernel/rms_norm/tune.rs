//! The RMS-norm autotune: every routine's settings, raced per key, over the cube groups' floor.
//!
//! The autotune is not bounded: a norm reads the activations the step just wrote, so a caller
//! meets it warm, and a round read cold would time a kernel nobody runs.

use crate::tune::{
    Arithmetic, Autotune, CandidateIdentity, CandidatePriority, CheckedOutput, GroupPriority,
    HasDestination, Identity, Predictor, TuneCandidate,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tune::{LocalTuner, TunableSet, local_tuner};
use cubecl::{CubeTuneId, Device};
use cubek::matmul::StoredTensor;
use cubek::rms_norm::kernels::{RmsNormCall, RmsNormCandidate, RmsNormKey, RmsNormPrepared};
use cubek::std::Hardware;
use cubek::std::tensor::PlainTensor;
use std::sync::Arc;

/// What an autotune's candidates run on: the call, and the output every one of them writes into,
/// allocated once before the race.
#[derive(Clone)]
struct RmsNormRace {
    pub call: RmsNormCall,
    pub out: TensorHandle,
}

impl HasDestination for RmsNormRace {
    fn client(&self) -> Client {
        self.call.client.clone()
    }

    fn destination(&self) -> TensorHandle {
        self.out.clone()
    }

    fn with_destination(self, out: TensorHandle) -> Self {
        Self { out, ..self }
    }
}

/// What a candidate of the autotune is identified by: the candidate itself, or the floor by name.
type RmsNormIdentity = CandidateIdentity<RmsNormCandidate>;

/// The autotune's candidates, as the tuner holds them.
type RmsNormTunables = Arc<TunableSet<RmsNormKey, RmsNormRace, CheckedOutput, RmsNormIdentity>>;

static TUNER: LocalTuner<RmsNormKey, CubeTuneId> = local_tuner!("norm");

/// The norm of `call` through the autotune, its candidates grouped at priority `tile` on `device`.
///
/// # Assumptions
///
/// - `call.client` belongs to `device`, and every call for `device` passes the same `tile`.
/// - `call.input` is untiled, has at least one dimension, and holds float elements supported on
///   `call.client`.
/// - `call.weight` holds the same element type as `call.input`, spans the last dimension of
///   `call.input`, and has a row count dividing `call.input`'s row count.
///
/// # Guarantees
///
/// - The output is allocated once, before the race: every candidate of a round writes into it,
///   and so does the winner's run on the call.
/// - An input with no elements launches nothing and is not tuned: it hands back an empty output of
///   the input's shape.
///
/// # Panics
///
/// Panics if a non-empty `call` violates the input or weight assumptions.
pub fn launch_tuned(call: RmsNormCall, device: &Device, tile: GroupPriority) -> TensorHandle {
    let shape = call.input.shape();
    let (out, _) = PlainTensor::empty_contiguous(&call.client, shape, call.input.elem());
    // Nothing to normalize is nothing to tune: an empty input shares the key of a single row,
    // and a round measured on it would time no launch and keep a winner for the decode bucket.
    if out.shape().contains(&0) {
        return out;
    }
    let client = call.client.clone();
    // Keyed by the device: the set is built from what this device supports.
    let id = CubeTuneId::new(&client, device);
    let tunables = tunables(&id, &client, tile);
    race_into(&id, &client, tunables, RmsNormRace { call, out })
}

/// `race`'s call through the autotune, its output left in `race.out`.
fn race_into(
    id: &CubeTuneId,
    client: &Client,
    tunables: RmsNormTunables,
    race: RmsNormRace,
) -> TensorHandle {
    let destination = race.out.clone();
    TUNER
        .execute(id, client, tunables, race)
        .deliver(&destination);
    destination
}

/// The norm of `call` written into `out`, a matrix of its rows as a product reads its lhs
/// ([`RmsNormCandidate::launch_into`]).
///
/// # Assumptions
///
/// - `call.client` belongs to `device`, and every call for `device` passes the same `tile`.
///
/// # Guarantees
///
/// - The norm is written by the routine the autotune elected for the rows, so the output inherits
///   the kernel the unfused round chose, or by the floor where no round has settled or the elected
///   routine cannot write it — the plane routine, whose planes no cube holds, never encodes, and a
///   setting's stage can outgrow the device.
/// - A decline is a launch's before it dispatches, so the floor writes into the same `out`.
///
/// # Errors
///
/// What the floor refuses: a scheme the store does not write, a device without plane
/// instructions, rows in batch entries, a row too long for a cube's stage, an output that is not
/// the rows in tiles.
pub fn launch_into_tuned(
    call: &RmsNormCall,
    device: &Device,
    tile: GroupPriority,
    out: StoredTensor,
) -> Result<(), Decline> {
    if let Some(elected) = fastest_rms_norm_routine(&call.client, device, &call.input, tile)
        && elected.launch_into(call, out.clone()).is_ok()
    {
        return Ok(());
    }
    let hw = Hardware::from_client(&call.client);
    RmsNormCandidate::floor(&hw).launch_into(call, out)
}

/// The routine, at its setting, that the autotune found fastest for the norm of `input`'s rows on
/// `client`'s `device`, its candidates grouped at priority `tile`: what a fused tail runs the norm
/// on, so it inherits the kernel the unfused round chose.
///
/// # Assumptions
///
/// - `client` belongs to `device`, and every call for `device` passes the same `tile`.
///
/// # Guarantees
///
/// `None` where `input` has no dimensions or no elements, no round in this process has settled
/// the key, or the floor named apart won it.
pub fn fastest_rms_norm_routine(
    client: &Client,
    device: &Device,
    input: &PlainTensor,
    tile: GroupPriority,
) -> Option<RmsNormCandidate> {
    let shape = input.shape();
    if shape.is_empty() || shape.contains(&0) {
        return None;
    }
    let id = CubeTuneId::new(client, device);
    let tunables = tunables(&id, client, tile);
    let key = RmsNormKey::from(input);
    TUNER
        .winner_identity(&id, &tunables, &key)
        .and_then(CandidateIdentity::routine)
}

/// The autotune for the device `id` names, built on first touch with every routine's candidates
/// grouped at priority `tile` over the cube groups' lead as the floor. The one place it is built:
/// a tuner caches a set per initializer *type*, so a second `init` site would build a second set.
fn tunables(id: &CubeTuneId, client: &Client, tile: GroupPriority) -> RmsNormTunables {
    let client = client.clone();
    TUNER.init(id, move || {
        build_tunables(Predictor::on_device(&client), tile)
    })
}

/// Builds a fresh RMS-norm tunable set for `predictor`'s device at priority `tile`.
fn build_tunables(
    predictor: Predictor,
    tile: GroupPriority,
) -> TunableSet<RmsNormKey, RmsNormRace, CheckedOutput, RmsNormIdentity> {
    let mut autotune = Autotune::new(|race: &RmsNormRace| RmsNormKey::from(&race.call.input));
    let group = autotune.group("tile", tile);
    let raced = RmsNormTuneCandidate::list(&predictor);
    let floor = RmsNormTuneCandidate::floor(&predictor);
    // The cube groups' lead, which runs everywhere: taking `tile` out of the autotune stops
    // the family being measured, not being served.
    let floor = RmsNormIdentity::named("cube-groups-rms-norm-floor", move |race: RmsNormRace| {
        floor.run(race)
    });
    let autotune = autotune.identified(
        &group,
        raced,
        |raced: &RmsNormTuneCandidate| RmsNormIdentity::Routine(raced.candidate.clone()),
        RmsNormTuneCandidate::run,
    );
    autotune.floor(floor).finish()
}

/// One candidate setting as the RMS-norm autotune races it, on the device it was listed for.
///
/// Its priority is its prepared estimate timed at the device's peaks, against the norm's roofline
/// ([`Predictor::priority_of`]).
struct RmsNormTuneCandidate {
    candidate: RmsNormCandidate,
    predictor: Predictor,
}

impl RmsNormTuneCandidate {
    /// Every setting listed on `predictor`'s device, the floor first.
    fn list(predictor: &Predictor) -> Vec<Self> {
        RmsNormCandidate::list(predictor.hardware())
            .into_iter()
            .map(|candidate| Self {
                candidate,
                predictor: predictor.clone(),
            })
            .collect()
    }

    /// The cube groups at their default: the autotune's floor.
    fn floor(predictor: &Predictor) -> Self {
        let candidate = RmsNormCandidate::floor(predictor.hardware());
        Self {
            candidate,
            predictor: predictor.clone(),
        }
    }

    /// The norm of `race`'s call at this candidate's setting, written into the race's output.
    fn run(&self, race: RmsNormRace) -> Result<CheckedOutput, String> {
        let (RmsNormRace { call, out }, output) = CheckedOutput::swapped(race);
        self.candidate
            .launch_contiguous(&call, out)
            .map_err(|error| error.to_string())?;
        Ok(output)
    }
}

impl TuneCandidate for RmsNormTuneCandidate {
    type Strategy = RmsNormCandidate;
    type Key = RmsNormKey;
    type Blueprint = RmsNormPrepared;

    fn strategy(&self) -> &RmsNormCandidate {
        &self.candidate
    }

    /// Counts arithmetic in `f32`, which the norm computes in.
    fn priority(&self, key: &RmsNormKey) -> CandidatePriority {
        let estimate = self
            .candidate
            .prepared(key)
            .map(|prepared| prepared.estimate().clone());
        let arithmetic = Arithmetic::plain(ElemType::Float(FloatKind::F32));
        self.predictor.priority_of(estimate, arithmetic)
    }

    fn blueprint(&self, key: &RmsNormKey) -> Option<RmsNormPrepared> {
        self.candidate.prepared(key)
    }
}

crate::tune::checks_tests_mod!(race_checks);

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek::std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// The memory `output`'s buffer lies in.
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn output_memory(output: &TensorHandle) -> impl PartialEq + core::fmt::Debug + use<> {
        PlainTensor::from_handle(output.clone())
            .binding()
            .handle
            .memory
            .id()
    }

    /// A race of three rows over 64, its output allocated once.
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn race_of_three_rows() -> RmsNormRace {
        let client = crate::CubeDevice::default().client();
        let f32 = ElemType::Float(FloatKind::F32);
        let call = RmsNormCall {
            client: client.clone(),
            input: PlainTensor::zeros(&client, &[3, 64], [64, 1], f32),
            weight: PlainTensor::zeros(&client, &[64], [1], f32),
            epsilon: 1e-6,
        };
        let (out, _) = PlainTensor::empty_contiguous(&client, [3, 64].into(), f32);
        RmsNormRace { call, out }
    }

    /// **A race runs on the call's buffers.** The autotune hands its candidates the call's own
    /// rows, weight and output, whatever bucket the rows' count is keyed in.
    #[test]
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn a_race_runs_on_the_calls_rows() {
        let race = race_of_three_rows();
        let tunables = build_tunables(
            Predictor::on_device(&race.call.client),
            GroupPriority::DEFAULT,
        );
        let raced = tunables.generate_inputs(&RmsNormKey::from(&race.call.input), &race);
        let memory = |tensor: &PlainTensor| tensor.binding().handle.memory.id();
        assert_eq!(memory(&raced.call.input), memory(&race.call.input));
        assert_eq!(memory(&raced.call.weight), memory(&race.call.weight));
        assert_eq!(output_memory(&raced.out), output_memory(&race.out));
    }

    /// **A race writes the call's output only without the checks.** Every candidate that runs
    /// writes the norm into the race's one output, and under the checks into a buffer of its own.
    #[test]
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn every_candidate_writes_the_races_output() {
        let race = race_of_three_rows();
        let hw = Predictor::on_device(&race.call.client);
        let outputs = RmsNormTuneCandidate::list(&hw)
            .into_iter()
            .filter_map(|candidate| candidate.run(race.clone()).ok())
            .collect::<Vec<_>>();
        assert!(!outputs.is_empty(), "the floor runs everywhere");
        for output in outputs {
            assert_eq!(
                output.is_buffer_of(&race.out),
                cfg!(not(feature = "autotune-checks"))
            );
        }
    }

    /// Empty and zero-dim inputs return cleanly without tuning or panicking.
    #[test]
    #[cfg(any(feature = "cuda", feature = "wgpu", feature = "metal"))]
    fn empty_inputs_bypass_tuning_without_panicking() {
        let device = crate::CubeDevice::default();
        let client = device.client();
        let f32 = ElemType::Float(FloatKind::F32);
        let zero_rows = PlainTensor::zeros(&client, &[0, 64], [64, 1], f32);
        let zero_dim = PlainTensor::zeros(&client, &[4, 0], [1, 1], f32);
        let weight = PlainTensor::zeros(&client, &[64], [1], f32);
        assert!(
            fastest_rms_norm_routine(&client, &device, &zero_rows, GroupPriority::DEFAULT)
                .is_none()
        );
        assert!(
            fastest_rms_norm_routine(&client, &device, &zero_dim, GroupPriority::DEFAULT).is_none()
        );
        let out = launch_tuned(
            RmsNormCall {
                client,
                input: zero_rows,
                weight,
                epsilon: 1e-6,
            },
            &device,
            GroupPriority::DEFAULT,
        );
        assert_eq!(out.shape().as_slice(), &[0, 64]);
    }

    /// On devices a dev machine cannot show: every setting is tried last exactly where it claims
    /// no launch.
    #[test]
    fn a_decline_is_tried_last_and_claims_nothing() {
        for key in [
            RmsNormKey::new(F16, 2560, 1),
            RmsNormKey::new(F16, 128, 512 * 24),
            RmsNormKey::new(F16, 8192, 1),
        ] {
            for hw in [
                devices::rdna_range(),
                devices::cdna_wave64(),
                devices::h100(),
                devices::wgpu_no_subgroups(),
                devices::cpu_12(),
            ] {
                let hw = Predictor::described(hw);
                for candidate in RmsNormTuneCandidate::list(&hw) {
                    let declined = candidate.blueprint(&key).is_none();
                    let last = candidate.priority(&key) == CandidatePriority::LAST;
                    assert_eq!(declined, last, "{}", candidate.strategy());
                }
            }
        }
    }
}
