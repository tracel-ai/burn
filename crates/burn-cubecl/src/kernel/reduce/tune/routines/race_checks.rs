//! The reduce autotune under the autotune checks, on a device.

use super::*;
use crate::tune::{
    check_equivalent,
    flagged::{f32_tensor, flagged_tests, overwrite, ramp, unwritten_like},
};
use cubek::reduce::{ReduceElements, ReduceOperation, ReduceOutputMode};

const ROWS: usize = 3;
const ROW_LEN: usize = 16;
const WRONG_VALUE: f32 = 777.0;
const OPERATION: ReduceOperation = ReduceOperation::Sum;

fn elements() -> ReduceElements {
    ReduceElements::for_operation(OPERATION, ElemType::Float(FloatKind::F32), None)
}

/// An unwritten output for the sum of each of [`ROWS`] rows.
fn unwritten_sums(client: &Client) -> TensorHandle {
    unwritten_like(client, &f32_tensor(client, &[ROWS, 1], &[0.0; ROWS]))
}

/// The sums of rows of a ramp, into `out`.
fn race(client: &Client, out: &TensorHandle) -> ReduceTuneInputs {
    let input = f32_tensor(client, &[ROWS, ROW_LEN], &ramp(ROWS * ROW_LEN, 1.0));
    ReduceTuneInputs {
        tensors: ReduceTensors::new(
            client,
            input.binding(),
            out.clone().binding(),
            1,
            OPERATION,
            elements(),
        )
        .expect("rows of floats are in the reduction's domain"),
        scratch: ReduceScratch {
            shape: vec![ROWS, ROW_LEN],
            axis: 1,
            operation: OPERATION,
            elements: elements(),
            output_mode: ReduceOutputMode::Single,
        },
        outputs: vec![out.clone()],
    }
}

fn writes_nothing(inputs: ReduceTuneInputs) -> Result<CheckedOutput, String> {
    let client = inputs.tensors.client().clone();
    CheckedOutput::written_by(&client, &inputs.outputs, || Ok(()))
}

fn writes_wrong_values(inputs: ReduceTuneInputs) -> Result<CheckedOutput, String> {
    let client = inputs.tensors.client().clone();
    CheckedOutput::written_by(&client, &inputs.outputs, || {
        overwrite(&client, &inputs.outputs[0], WRONG_VALUE);
        Ok(())
    })
}

fn flagged(
    tuner: &'static LocalTuner<ReduceKey, CubeTuneId>,
    second: fn(ReduceTuneInputs) -> Result<CheckedOutput, String>,
) {
    let client = crate::CubeDevice::default().client();
    let inputs = race(&client, &unwritten_sums(&client));
    let id = CubeTuneId::new(&client, &crate::CubeDevice::default());
    let tunables = tuner.init(&id, move || {
        let mut autotune =
            Autotune::<ReduceKey, ReduceTuneInputs, CheckedOutput, ReduceIdentity>::new(
                ReduceTuneInputs::key,
            );
        let group = autotune.group("tile", GroupPriority::DEFAULT);
        autotune
            .candidate(&group, ReduceIdentity::named("correct", unit_floor))
            .candidate_after(&group, ReduceIdentity::named("second", second))
            .finish()
    });
    tuner.execute(&id, &client, tunables, inputs);
}

flagged_tests!(ReduceKey, flagged, writes_nothing, writes_wrong_values);

#[test]
fn race_leaves_the_sums_in_its_output() {
    let client = crate::CubeDevice::default().client();
    let out = unwritten_sums(&client);
    let expected = unwritten_sums(&client);
    unit_floor(race(&client, &expected)).expect("the unit routine sums every float row");
    let id = CubeTuneId::new(&client, &crate::CubeDevice::default());
    let tunables = tunables(&id, &client);
    TUNER.execute(&id, &client, tunables, race(&client, &out));
    check_equivalent(&client, out, expected).expect("the output holds the sums");
}
