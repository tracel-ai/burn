//! The SwiGLU autotune under the autotune checks, on a device.

use super::*;
use crate::tune::{
    check_equivalent,
    flagged::{flagged_tests, f32_tensor, ramp, unwritten_like},
};
use cubek::matmul::kernels::tensor::PlainTensor;

const ROWS: usize = 3;
const WIDTH: usize = 128;

/// Fused rows of a ramp of `scale`, and an unwritten output for their gate.
fn race(scale: f32) -> SwigluRace {
    let client = crate::CubeDevice::default().client();
    let both = f32_tensor(&client, &[ROWS, WIDTH], &ramp(ROWS * WIDTH, scale));
    let call = SwigluCall {
        both: PlainTensor::from_handle(both),
        client: client.clone(),
    };
    let out = SwigluTensors::allocate_out(&client, &call.both).expect("an f32 row is gated");
    SwigluRace {
        out: unwritten_like(&client, &out),
        call,
    }
}

fn floor_run(race: SwigluRace) -> Result<CheckedOutput, String> {
    let predictor = Predictor::on_device(&race.call.client);
    SwigluTuneCandidate::floor(&predictor).run(race)
}

fn writes_nothing(race: SwigluRace) -> Result<CheckedOutput, String> {
    Ok(CheckedOutput::swapped(race).1)
}

fn writes_wrong_values(race: SwigluRace) -> Result<CheckedOutput, String> {
    let zeros = self::race(0.0);
    floor_run(SwigluRace {
        call: zeros.call,
        out: race.out,
    })
}

fn flagged(
    tuner: &'static LocalTuner<SwigluKey, CubeTuneId>,
    second: fn(SwigluRace) -> Result<CheckedOutput, String>,
) {
    let race = race(1.0);
    let client = race.call.client.clone();
    let id = CubeTuneId::new(&client, &crate::CubeDevice::default());
    let tunables = tuner.init(&id, move || {
        let mut autotune = Autotune::<SwigluKey, SwigluRace, CheckedOutput, SwigluIdentity>::new(
            |race: &SwigluRace| SwigluKey::from(&race.call.both),
        );
        let group = autotune.group("tile", GroupPriority::DEFAULT);
        autotune
            .candidate(&group, SwigluIdentity::named("correct", floor_run))
            .candidate_after(&group, SwigluIdentity::named("second", second))
            .finish()
    });
    tuner.execute(&id, &client, tunables, race);
}

flagged_tests!(SwigluKey, flagged, writes_nothing, writes_wrong_values);

#[test]
fn race_delivers_the_gate_to_its_output() {
    let race = race(1.0);
    let client = race.call.client.clone();
    let hw = Hardware::from_client(&client);
    let expected = SwigluRoutineCandidate::floor(&hw)
        .launch(&race.call)
        .expect("the floor gates every float row");
    let id = CubeTuneId::new(&client, &crate::CubeDevice::default());
    let tunables = tunables(&id, &client, GroupPriority::DEFAULT);
    let delivered = race_into(&id, &client, tunables, race);
    check_equivalent(&client, delivered, expected).expect("the output holds the gate");
}
