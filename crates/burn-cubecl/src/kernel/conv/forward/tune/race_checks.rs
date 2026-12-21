//! The forward race under the autotune checks, on a device: a candidate that writes nothing must
//! not pass the check by handing back what the candidate before it wrote.
#![cfg(all(
    feature = "autotune-checks",
    any(
        feature = "wgpu",
        feature = "metal",
        feature = "cpu",
        feature = "cuda",
        feature = "hip"
    )
))]

use super::{
    base::{ConvCandidates, ConvForwardCall, ConvIdentity, ConvProduct, conv_race},
    key::create_key,
};
use crate::{
    CubeDevice, CubeTuneId,
    kernel::conv::{ConvForwardKey, conv_direct},
    ops::{from_data, numeric::empty_device_contiguous_dtype},
    tune::{GroupPriority, Identity},
};
use burn_backend::{DType, ops::ConvOptions};
use burn_std::{Shape, TensorData};
use cubecl::tune::{LocalTuner, TunableSet, local_tuner};

const HEIGHT: usize = 13;
const WIDTH: usize = 11;
const CHANNELS: usize = 6;
const KERNEL: usize = 3;

static TUNER: LocalTuner<ConvForwardKey, CubeTuneId> = local_tuner!("conv-forward-silent");

fn values(count: usize) -> Vec<f32> {
    (0..count).map(|i| (i % 13) as f32 * 0.1 - 0.5).collect()
}

/// A same-padded 3x3 convolution of channels-last operands, writing into an unzeroed `out`.
fn convolution() -> ConvForwardCall<2> {
    let device = CubeDevice::default();
    let input_shape = [1, HEIGHT, WIDTH, CHANNELS];
    let weight_shape = [CHANNELS, KERNEL, KERNEL, CHANNELS];
    let input = from_data(
        TensorData::new(values(input_shape.iter().product()), input_shape),
        &device,
    );
    let weight = from_data(
        TensorData::new(values(weight_shape.iter().product()), weight_shape),
        &device,
    );
    let out = empty_device_contiguous_dtype(
        input.client.clone(),
        device,
        Shape::from(input_shape),
        DType::F32,
    );
    ConvForwardCall {
        input,
        weight,
        bias: None,
        options: ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        out,
    }
}

/// `conv_direct`, then a candidate that launches nothing and so writes none of `out`.
fn correct_then_silent() -> TunableSet<ConvForwardKey, ConvForwardCall<2>, ConvProduct, ConvIdentity>
{
    let mut autotune = ConvCandidates::<2>::new(create_key::<2>);
    let group = autotune.group("conv", GroupPriority::DEFAULT);
    autotune
        .candidate(
            &group,
            ConvIdentity::named("conv_direct", |call: ConvForwardCall<2>| {
                call.produce(|call| {
                    conv_direct::<2>(call.input, call.weight, call.bias, call.options, call.out)
                        .map_err(|why| format!("{why:?}"))
                })
            }),
        )
        .candidate_after(
            &group,
            ConvIdentity::named("writes_nothing", |call: ConvForwardCall<2>| {
                call.produce(|_| Ok(()))
            }),
        )
        .finish()
}

/// With a tune decisions sink enabled, cubecl collects a mismatch instead of panicking, so this
/// test then fails on "did not panic": a loud failure, never a false pass.
#[test]
#[should_panic(expected = "disagree")]
fn silent_candidate_is_flagged() {
    let call = convolution();
    let client = call.input.client.clone();
    let tune_id = CubeTuneId::new(&client, &call.input.device);
    let tunables = TUNER.init(&tune_id, correct_then_silent);
    TUNER.execute(&tune_id, &client, tunables, call);
}

#[test]
fn real_race_passes_with_poisoned_output() {
    conv_race::<2>(convolution());
}
