//! The SwiGLU autotune: the cube routine's settings, raced per key, over its default as the floor.
//!
//! The autotune is not bounded: the gate reads the projection the step just wrote, so a caller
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
use cubek::matmul::kernels::tensor::StoredTensor;
use cubek::std::Hardware;
use cubek::swiglu::kernels::{
    SwigluCall, SwigluCandidate, SwigluKey, SwigluPrepared, SwigluTensors,
};
use std::sync::Arc;

/// What an autotune's candidates run on: the call, and the output every one of them writes into,
/// allocated once before the race.
#[derive(Clone)]
struct SwigluRace {
    pub call: SwigluCall,
    pub out: TensorHandle,
}

impl HasDestination for SwigluRace {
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

/// What a candidate of the autotune is identified by: the candidate itself, so a launch outside a
/// round reads the launches the winner prepared in it, or the floor by name.
type SwigluIdentity = CandidateIdentity<SwigluCandidate>;

/// The autotune's candidates, as the tuner holds them.
type SwigluTunables = Arc<TunableSet<SwigluKey, SwigluRace, CheckedOutput, SwigluIdentity>>;

static TUNER: LocalTuner<SwigluKey, CubeTuneId> = local_tuner!("activation");

/// The gate of `call` through the autotune, its candidates grouped at priority `tile` on `device`.
///
/// # Assumptions
///
/// - `call.client` belongs to `device`, and every call for `device` passes the same `tile`.
/// - `call.both` is untiled, has at least one dimension, an even last dimension holding fused
///   `[gate | up]` halves, and float elements supported on `call.client`.
///
/// # Guarantees
///
/// - The output is allocated once, before the race: every candidate of a round writes into it,
///   and so does the winner's run on the call.
/// - Fused rows with no elements launch nothing and are not tuned: an empty output of the gate's
///   shape is returned.
///
/// # Panics
///
/// Panics if `call.both` has no dimensions or an odd last dimension, or if non-empty rows hold an
/// element type not supported as a float on `call.client`.
pub fn launch_tuned(call: SwigluCall, device: &Device, tile: GroupPriority) -> TensorHandle {
    let out = SwigluTensors::allocate_out(&call.client, &call.both)
        .unwrap_or_else(|why| panic!("no swiglu output serves these rows: {why}"));
    // Nothing to gate is nothing to tune: an empty input shares the key of a single row, and a
    // round measured on it would time no launch and keep a winner for the decode bucket.
    if out.shape().contains(&0) {
        return out;
    }
    let client = call.client.clone();
    // Keyed by the device: the set is built from what this device supports.
    let id = CubeTuneId::new(&client, device);
    let tunables = tunables(&id, &client, tile);
    race_into(&id, &client, tunables, SwigluRace { call, out })
}

/// `race`'s call through the autotune, its output left in `race.out`.
fn race_into(
    id: &CubeTuneId,
    client: &Client,
    tunables: SwigluTunables,
    race: SwigluRace,
) -> TensorHandle {
    let destination = race.out.clone();
    TUNER
        .execute(id, client, tunables, race)
        .deliver(&destination);
    destination
}

/// The gate of `call`'s rows written into `out`, a matrix of its rows as a product reads its lhs
/// ([`SwigluCandidate::launch_into`]).
///
/// # Assumptions
///
/// - `call.client` belongs to `device`, and every call for `device` passes the same `tile`.
///
/// # Guarantees
///
/// - The gate is written at the setting the autotune elected for the rows, so the output inherits
///   the kernel the unfused round chose, or at the default, the floor, where no round has settled
///   or the elected setting cannot write it — a stage that outgrows the device.
/// - A decline is a launch's before it dispatches, so the floor writes into the same `out`.
///
/// # Errors
///
/// What the floor refuses: a scheme the store does not write, a device without plane
/// instructions, a run too long for a cube's stage, an output that is not the rows in tiles.
pub fn launch_into_tuned(
    call: &SwigluCall,
    device: &Device,
    tile: GroupPriority,
    out: StoredTensor,
) -> Result<(), Decline> {
    let shape = call.both.shape();
    if !shape.is_empty() && !shape.contains(&0) {
        let id = CubeTuneId::new(&call.client, device);
        let tunables = tunables(&id, &call.client, tile);
        let key = SwigluKey::from(&call.both);
        if let Some(SwigluIdentity::Routine(elected)) = TUNER.winner_identity(&id, &tunables, &key)
            && elected.launch_into(call, out.clone()).is_ok()
        {
            return Ok(());
        }
    }
    let hw = Hardware::from_client(&call.client);
    SwigluCandidate::floor(&hw).launch_into(call, out)
}

/// The autotune for the device `id` names, built on first touch with the routine's candidates
/// grouped at priority `tile` over its default as the floor. The one place it is built: a tuner
/// caches a set per initializer *type*, so a second `init` site would build a second set.
fn tunables(id: &CubeTuneId, client: &Client, tile: GroupPriority) -> SwigluTunables {
    let client = client.clone();
    TUNER.init(id, move || {
        build_tunables(Predictor::on_device(&client), tile)
    })
}

/// Builds a fresh SwiGLU tunable set for `predictor`'s device at priority `tile`.
fn build_tunables(
    predictor: Predictor,
    tile: GroupPriority,
) -> TunableSet<SwigluKey, SwigluRace, CheckedOutput, SwigluIdentity> {
    let mut autotune = Autotune::new(|race: &SwigluRace| SwigluKey::from(&race.call.both));
    let group = autotune.group("tile", tile);
    let raced = SwigluTuneCandidate::list(&predictor);
    let floor = SwigluTuneCandidate::floor(&predictor);
    // The default, which runs everywhere: taking `tile` out of the autotune stops the family
    // being measured, not being served.
    let floor = SwigluIdentity::named("cube-swiglu-floor", move |race: SwigluRace| floor.run(race));
    let autotune = autotune.identified(
        &group,
        raced,
        |raced: &SwigluTuneCandidate| SwigluIdentity::Routine(raced.candidate.clone()),
        SwigluTuneCandidate::run,
    );
    autotune.floor(floor).finish()
}

/// One setting of a SwiGLU candidate, as the autotune races it, on the device it was listed for.
///
/// Its priority is how far its prepared estimate, timed at the device's peaks, sits above the
/// gate's own roofline ([`Predictor::priority_of`]).
struct SwigluTuneCandidate {
    candidate: SwigluCandidate,
    predictor: Predictor,
}

impl SwigluTuneCandidate {
    /// Every setting listed on `predictor`'s device, the default floor first.
    fn list(predictor: &Predictor) -> Vec<Self> {
        SwigluCandidate::list(predictor.hardware())
            .into_iter()
            .map(|candidate| Self {
                candidate,
                predictor: predictor.clone(),
            })
            .collect()
    }

    /// The cube candidate at its default: the autotune's floor.
    fn floor(predictor: &Predictor) -> Self {
        let candidate = SwigluCandidate::floor(predictor.hardware());
        Self {
            candidate,
            predictor: predictor.clone(),
        }
    }

    /// The gate of `race`'s call at this candidate's setting, written into the race's output.
    fn run(&self, race: SwigluRace) -> Result<CheckedOutput, String> {
        let (SwigluRace { call, out }, output) = CheckedOutput::swapped(race);
        self.candidate
            .launch_contiguous(&call, out)
            .map_err(|error| error.to_string())?;
        Ok(output)
    }
}

impl TuneCandidate for SwigluTuneCandidate {
    type Strategy = SwigluCandidate;
    type Key = SwigluKey;
    type Blueprint = SwigluPrepared;

    fn strategy(&self) -> &SwigluCandidate {
        &self.candidate
    }

    /// Counts arithmetic in `f32`, which the gate computes in.
    fn priority(&self, key: &SwigluKey) -> CandidatePriority {
        let estimate = self
            .candidate
            .prepared(key)
            .map(|prepared| prepared.estimate().clone());
        let arithmetic = Arithmetic::plain(ElemType::Float(FloatKind::F32));
        self.predictor.priority_of(estimate, arithmetic)
    }

    fn blueprint(&self, key: &SwigluKey) -> Option<SwigluPrepared> {
        self.candidate.prepared(key)
    }
}

crate::tune::checks_tests_mod!(race_checks);

#[cfg(all(test, any(feature = "cuda", feature = "wgpu", feature = "metal")))]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek::matmul::kernels::tensor::PlainTensor;

    /// The memory `output`'s buffer lies in.
    fn output_memory(output: &TensorHandle) -> impl PartialEq + core::fmt::Debug + use<> {
        PlainTensor::from_handle(output.clone())
            .binding()
            .handle
            .memory
            .id()
    }

    /// A race of three fused rows of 128, its output allocated once.
    fn race_of_three_rows() -> SwigluRace {
        let client = crate::CubeDevice::default().client();
        let f32 = ElemType::Float(FloatKind::F32);
        let call = SwigluCall {
            client: client.clone(),
            both: PlainTensor::zeros(&client, &[3, 128], [128, 1], f32),
        };
        let out = SwigluTensors::allocate_out(&client, &call.both).expect("an f32 row is gated");
        SwigluRace { call, out }
    }

    /// **A race runs on the call's buffers.** The autotune hands its candidates the call's own
    /// fused rows and output, whatever bucket the rows' count is keyed in.
    #[test]
    fn a_race_runs_on_the_calls_rows() {
        let race = race_of_three_rows();
        let tunables = build_tunables(
            Predictor::on_device(&race.call.client),
            GroupPriority::DEFAULT,
        );
        let raced = tunables.generate_inputs(&SwigluKey::from(&race.call.both), &race);
        let memory = |tensor: &PlainTensor| tensor.binding().handle.memory.id();
        assert_eq!(memory(&raced.call.both), memory(&race.call.both));
        assert_eq!(output_memory(&raced.out), output_memory(&race.out));
    }

    /// **A race writes the call's output only without the checks.** Every candidate that runs
    /// writes the gate into the race's one output, and under the checks into a buffer of its own.
    #[test]
    fn every_candidate_writes_the_races_output() {
        let race = race_of_three_rows();
        let predictor = Predictor::on_device(&race.call.client);
        let outputs = SwigluTuneCandidate::list(&predictor)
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

    /// Empty inputs return the halved gate shape without tuning.
    #[test]
    fn empty_input_returns_gated_shape_without_tuning() {
        let device = crate::CubeDevice::default();
        let client = device.client();
        let f32 = ElemType::Float(FloatKind::F32);
        let out = launch_tuned(
            SwigluCall {
                client: client.clone(),
                both: PlainTensor::zeros(&client, &[0, 128], [128, 1], f32),
            },
            &device,
            GroupPriority::DEFAULT,
        );
        assert_eq!(out.shape().as_slice(), &[0, 64]);
    }

    /// Odd last dimension panics before launching.
    #[test]
    #[should_panic(expected = "no swiglu output serves these rows")]
    fn odd_last_dim_panics_in_launch_tuned() {
        let device = crate::CubeDevice::default();
        let client = device.client();
        let f32 = ElemType::Float(FloatKind::F32);
        let _ = launch_tuned(
            SwigluCall {
                client: client.clone(),
                both: PlainTensor::zeros(&client, &[2, 7], [7, 1], f32),
            },
            &device,
            GroupPriority::DEFAULT,
        );
    }
}
