//! The attention backward autotune under the autotune checks, on a device.

use super::*;
use crate::{
    CubeDevice,
    tune::{
        check_equivalent,
        flagged::{f32_tensor, flagged_tests, overwrite, ramp},
    },
};
use cubek::microkernel::attention::AttentionVisibility;
use cubek::std::tensor::PlainTensor;

const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const QUERIES: usize = 8;
const KEYS: usize = 8;
const DIM: usize = 16;
const WRONG_VALUE: f32 = 777.0;

/// The backward pass of a small attention, its gradients unwritten.
fn backward() -> BackwardInputs {
    let client = CubeDevice::default().client();
    let plain = |shape: &[usize], scale: f32| {
        let count = shape.iter().product();
        PlainTensor::from_handle(f32_tensor(&client, shape, &ramp(count, scale)))
    };
    let tensors = AttentionBackwardTensors::new(
        &client,
        plain(&[1, HEADS, QUERIES, DIM], 1.0),
        plain(&[1, KV_HEADS, KEYS, DIM], 0.5),
        plain(&[1, KV_HEADS, KEYS, DIM], 2.0),
        plain(&[1, HEADS, QUERIES, DIM], 1.5),
        plain(&[1, HEADS, QUERIES, DIM], 0.25),
        plain(&[1, HEADS, QUERIES], 0.1),
        0.25,
        AttentionVisibility::Attended,
    )
    .expect("a small f32 attention is in the backward pass's domain");
    let gradients = tensors.clone().into_gradients();
    Written {
        operands: tensors,
        outputs: vec![gradients.query, gradients.key, gradients.value],
    }
}

fn lead(inputs: BackwardInputs) -> Result<CheckedOutput, String> {
    let hw = Hardware::from_client(inputs.operands.client());
    run_unit_lead(&hw, inputs)
}

fn writes_nothing(inputs: BackwardInputs) -> Result<CheckedOutput, String> {
    let client = inputs.operands.client().clone();
    inputs.run(&client, |_| Ok(()))
}

fn writes_wrong_values(inputs: BackwardInputs) -> Result<CheckedOutput, String> {
    let client = inputs.operands.client().clone();
    let outputs = inputs.outputs.clone();
    inputs.run(&client, |_| {
        outputs
            .iter()
            .for_each(|output| overwrite(&client, output, WRONG_VALUE));
        Ok(())
    })
}

/// Only the key gradient is wrong: one of three outputs disagreeing is flagged too.
fn writes_wrong_key_gradient(inputs: BackwardInputs) -> Result<CheckedOutput, String> {
    let client = inputs.operands.client().clone();
    let hw = Hardware::from_client(&client);
    let key_gradient = inputs.outputs[1].clone();
    inputs.run(&client, |tensors| {
        launch_unit_lead(&hw, tensors)?;
        overwrite(&client, &key_gradient, WRONG_VALUE);
        Ok(())
    })
}

fn flagged(
    tuner: &'static LocalTuner<AttentionBackwardKey, CubeTuneId>,
    second: fn(BackwardInputs) -> Result<CheckedOutput, String>,
) {
    let inputs = backward();
    let client = inputs.operands.client().clone();
    let id = CubeTuneId::new(&client, &CubeDevice::default());
    let tunables = tuner.init(&id, move || {
        let mut autotune = AttentionBackwardAutotune::new(|inputs: &BackwardInputs| {
            AttentionBackwardKey::from(&inputs.operands.problem())
        });
        let group = autotune.group("microkernel", GroupPriority::DEFAULT);
        autotune
            .candidate(&group, Tunable::new("correct", lead))
            .candidate_after(&group, Tunable::new("second", second))
            .finish()
    });
    tuner.execute(&id, &client, tunables, inputs);
}

flagged_tests!(AttentionBackwardKey, flagged, writes_nothing, writes_wrong_values);

#[test]
#[should_panic(expected = "should match the reference output")]
fn a_candidate_wrong_in_one_gradient_is_flagged() {
    static ONE: LocalTuner<AttentionBackwardKey, CubeTuneId> = local_tuner!("one-gradient");
    flagged(&ONE, writes_wrong_key_gradient);
}

#[test]
fn race_leaves_the_gradients_in_their_buffers() {
    let (race, reference) = (backward(), backward());
    let client = race.operands.client().clone();
    let expected = reference.outputs.clone();
    lead(reference).expect("the unit strategy's lead serves a small attention");
    let gradients = launch_backward_tuned(&CubeDevice::default(), race.operands);
    for (gradient, expected) in [gradients.query, gradients.key, gradients.value]
        .into_iter()
        .zip(expected)
    {
        check_equivalent(&client, gradient, expected).expect("the gradient holds the pass's");
    }
}
