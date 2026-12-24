//! The RMS-norm autotune under the autotune checks, on a device.

use super::*;
use crate::tune::{
    check_equivalent,
    flagged::{flagged_tests, f32_tensor, ramp, unwritten_like},
};

const ROWS: usize = 3;
const WIDTH: usize = 64;

/// Rows of a ramp of `scale`, a unit weight, and an unwritten output for their norm.
fn race(scale: f32) -> RmsNormRace {
    let client = crate::CubeDevice::default().client();
    let tensor = |shape: &[usize], values: Vec<f32>| {
        PlainTensor::from_handle(f32_tensor(&client, shape, &values))
    };
    let call = RmsNormCall {
        input: tensor(&[ROWS, WIDTH], ramp(ROWS * WIDTH, scale)),
        weight: tensor(&[WIDTH], vec![1.0; WIDTH]),
        client: client.clone(),
        epsilon: 1e-6,
    };
    let (out, _) = PlainTensor::empty_contiguous(&client, [ROWS, WIDTH].into(), ElemType::Float(FloatKind::F32));
    RmsNormRace {
        out: unwritten_like(&client, &out),
        call,
    }
}

fn floor_run(race: RmsNormRace) -> Result<CheckedOutput, String> {
    let predictor = Predictor::on_device(&race.call.client);
    RmsNormTuneCandidate::floor(&predictor).run(race)
}

fn writes_nothing(race: RmsNormRace) -> Result<CheckedOutput, String> {
    Ok(CheckedOutput::swapped(race).1)
}

fn writes_wrong_values(race: RmsNormRace) -> Result<CheckedOutput, String> {
    let rescaled = self::race(3.0);
    floor_run(RmsNormRace {
        call: rescaled.call,
        out: race.out,
    })
}

fn flagged(
    tuner: &'static LocalTuner<RmsNormKey, CubeTuneId>,
    second: fn(RmsNormRace) -> Result<CheckedOutput, String>,
) {
    let race = race(1.0);
    let client = race.call.client.clone();
    let id = CubeTuneId::new(&client, &crate::CubeDevice::default());
    let tunables = tuner.init(&id, move || {
        let mut autotune = Autotune::<RmsNormKey, RmsNormRace, CheckedOutput, RmsNormIdentity>::new(
            |race: &RmsNormRace| RmsNormKey::from(&race.call.input),
        );
        let group = autotune.group("tile", GroupPriority::DEFAULT);
        autotune
            .candidate(&group, RmsNormIdentity::named("correct", floor_run))
            .candidate_after(&group, RmsNormIdentity::named("second", second))
            .finish()
    });
    tuner.execute(&id, &client, tunables, race);
}

flagged_tests!(RmsNormKey, flagged, writes_nothing, writes_wrong_values);

#[test]
fn race_delivers_the_norm_to_its_output() {
    let race = race(1.0);
    let client = race.call.client.clone();
    let hw = Hardware::from_client(&client);
    let expected = RmsNormRoutineCandidate::floor(&hw)
        .launch(&race.call)
        .expect("the floor norms every float row");
    let id = CubeTuneId::new(&client, &crate::CubeDevice::default());
    let tunables = tunables(&id, &client, GroupPriority::DEFAULT);
    let delivered = race_into(&id, &client, tunables, race);
    check_equivalent(&client, delivered, expected).expect("the output holds the norm");
}
