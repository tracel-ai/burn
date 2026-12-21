//! The forward attention autotune under the autotune checks, on a device.

use super::*;
use crate::{
    CubeDevice,
    tune::{
        check_equivalent,
        flagged::{f32_tensor, flagged_tests, overwrite, ramp, unwritten_like},
    },
};
use cubek::attention::AttentionScoring;
use cubek::microkernel::attention::AttentionVisibility;

const QUERIES: usize = 4;
const KEYS: usize = 8;
const DIM: usize = 16;
const WRONG_VALUE: f32 = 777.0;

/// A small attention writing an unwritten output and an unwritten logsumexp.
fn attention() -> AttentionTuneInputs {
    let device = CubeDevice::default();
    let client = device.client();
    let plain = |shape: &[usize], scale: f32| {
        let count = shape.iter().product();
        PlainTensor::from_handle(f32_tensor(&client, shape, &ramp(count, scale)))
    };
    let out = unwritten_like(&client, &f32_tensor(&client, &[1, QUERIES, 1, DIM], &[0.0; QUERIES * DIM]));
    let logsumexp = unwritten_like(&client, &f32_tensor(&client, &[1, 1, QUERIES], &[0.0; QUERIES]));
    let tensors = AttentionTensors::new(
        &client,
        plain(&[1, 1, QUERIES, DIM], 1.0),
        plain(&[1, 1, KEYS, DIM], 0.5),
        plain(&[1, 1, KEYS, DIM], 2.0),
        PlainTensor::from_u32s(&client, &[1], &[KEYS as u32]),
        AttentionScoring::standard(AttentionVisibility::Attended),
        PlainTensor::from_handle(out.clone()),
    )
    .and_then(|tensors| tensors.with_logsumexp(PlainTensor::from_handle(logsumexp.clone())))
    .expect("a small f32 attention is served");
    AttentionTuneInputs {
        tensors,
        outputs: vec![out, logsumexp],
        device,
        depth_count: KEYS,
        keep_arrivals: false,
    }
}

fn writes_nothing(inputs: AttentionTuneInputs) -> Result<CheckedOutput, String> {
    let client = inputs.tensors.client().clone();
    CheckedOutput::written_by(&client, &inputs.outputs, || Ok(()))
}

fn writes_wrong_values(inputs: AttentionTuneInputs) -> Result<CheckedOutput, String> {
    let client = inputs.tensors.client().clone();
    CheckedOutput::written_by(&client, &inputs.outputs, || {
        inputs
            .outputs
            .iter()
            .for_each(|output| overwrite(&client, output, WRONG_VALUE));
        Ok(())
    })
}

/// Only the logsumexp is wrong: the second of the two outputs disagreeing is flagged too.
fn writes_wrong_logsumexp(inputs: AttentionTuneInputs) -> Result<CheckedOutput, String> {
    let client = inputs.tensors.client().clone();
    let logsumexp = inputs.outputs[1].clone();
    let outputs = inputs.outputs.clone();
    CheckedOutput::written_by(&client, &outputs, || {
        let unit = Attention::new(AttentionStrategy::Specific(AttentionKernel::Unit));
        let bytes = unit.workspace_bytes(&inputs.tensors);
        let tensors = attach_workspace(inputs, bytes)?;
        unit.execute(&tensors).map_err(|why| format!("{why:?}"))?;
        overwrite(&client, &logsumexp, WRONG_VALUE);
        Ok(())
    })
}

fn flagged(
    tuner: &'static LocalTuner<AttentionKey, CubeTuneId>,
    second: fn(AttentionTuneInputs) -> Result<CheckedOutput, String>,
) {
    let inputs = attention();
    let client = inputs.tensors.client().clone();
    let id = CubeTuneId::new(&client, &inputs.device);
    let tunables = tuner.init(&id, move || {
        let mut autotune = ForwardAutotune::new(AttentionTuneInputs::key);
        let group = autotune.group(MICROKERNEL_GROUP, GroupPriority::DEFAULT);
        autotune
            .candidate(&group, unit_lead())
            .candidate_after(&group, Tunable::new("second", second))
            .finish()
    });
    tuner.execute(&id, &client, tunables, inputs);
}

flagged_tests!(AttentionKey, flagged, writes_nothing, writes_wrong_values);

#[test]
#[should_panic(expected = "should match the reference output")]
fn a_candidate_wrong_in_the_logsumexp_alone_is_flagged() {
    static ONE: LocalTuner<AttentionKey, CubeTuneId> = local_tuner!("wrong-logsumexp");
    flagged(&ONE, writes_wrong_logsumexp);
}

#[test]
fn race_leaves_the_attention_in_its_buffers() {
    let (race, reference) = (attention(), attention());
    let client = race.tensors.client().clone();
    let (written, expected) = (race.outputs.clone(), reference.outputs.clone());
    AttentionAutotune::default().execute(&race.device, race.tensors, race.outputs, KEYS);
    run_unit_lead(reference).expect("the unit routine serves a small attention");
    for (written, expected) in written.into_iter().zip(expected) {
        check_equivalent(&client, written, expected).expect("the buffer holds the attention");
    }
}
