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
    ops::{
        from_data,
        numeric::{empty_device_contiguous_dtype, fill_device_dtype},
    },
    tune::{GroupPriority, Identity},
};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::{DType, ops::ConvOptions};
use burn_std::{Shape, TensorData};
use cubecl::{
    prelude::InputScalar,
    tune::{LocalTuner, TunableSet, local_tuner},
};

const HEIGHT: usize = 13;
const WIDTH: usize = 11;
const CHANNELS: usize = 6;
const KERNEL: usize = 3;

static SILENT: LocalTuner<ConvForwardKey, CubeTuneId> = local_tuner!("conv-forward-silent");
static WRONG: LocalTuner<ConvForwardKey, CubeTuneId> = local_tuner!("conv-forward-wrong");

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

const WRONG_VALUE: f32 = 777.0;

/// `conv_direct`, then the candidate `second`.
fn correct_then(
    second: fn(ConvForwardCall<2>) -> Result<ConvProduct, String>,
) -> TunableSet<ConvForwardKey, ConvForwardCall<2>, ConvProduct, ConvIdentity> {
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
            ConvIdentity::named("second", move |call: ConvForwardCall<2>| second(call)),
        )
        .finish()
}

fn writes_nothing(call: ConvForwardCall<2>) -> Result<ConvProduct, String> {
    call.produce(|_| Ok(()))
}

fn writes_wrong_values(call: ConvForwardCall<2>) -> Result<ConvProduct, String> {
    call.produce(|call| {
        let wrong = InputScalar::new(WRONG_VALUE, dtype_to_storage_type(call.out.dtype));
        fill_device_dtype(call.out, wrong);
        Ok(())
    })
}

fn race(
    tuner: &'static LocalTuner<ConvForwardKey, CubeTuneId>,
    second: fn(ConvForwardCall<2>) -> Result<ConvProduct, String>,
) {
    let call = convolution();
    let client = call.input.client.clone();
    let tune_id = CubeTuneId::new(&client, &call.input.device);
    let tunables = tuner.init(&tune_id, move || correct_then(second));
    tuner.execute(&tune_id, &client, tunables, call);
}

/// With a tune decisions sink enabled, cubecl collects a mismatch instead of panicking, so the
/// two flagged tests then fail on "did not panic": a loud failure, never a false pass.
#[test]
#[should_panic(expected = "should match the reference output")]
fn candidate_that_writes_nothing_is_flagged() {
    race(&SILENT, writes_nothing);
}

#[test]
#[should_panic(expected = "should match the reference output")]
fn candidate_that_writes_wrong_values_is_flagged() {
    race(&WRONG, writes_wrong_values);
}

/// The destination holds the convolution once the race is over, though no candidate wrote it.
#[test]
fn real_race_delivers_the_convolution_to_its_destination() {
    let call = convolution();
    let expected = convolution();
    conv_direct::<2>(
        expected.input,
        expected.weight,
        None,
        expected.options,
        expected.out.clone(),
    )
    .expect("the direct kernel serves");
    let client = call.input.client.clone();
    let out = call.out.clone();
    conv_race::<2>(call);
    crate::tune::check_equivalent(&client, out.into(), expected.out.into())
        .expect("the destination holds the convolution");
}
