//! The weight gradient race under the autotune checks, on a device.

use super::{
    base::{ConvWeightCall, conv_weight_race},
    key::create_key,
};
use crate::{
    CubeDevice, CubeTuneId,
    kernel::conv::{ConvCandidates, ConvIdentity, ConvRaceKey, backward_weight::wgrad_direct},
    ops::{
        from_data,
        numeric::{empty_device_contiguous_dtype, fill_device_dtype},
    },
    tensor::CubeTensor,
    tune::{
        CheckedOutput, GroupPriority, HasDestination, Identity, check_equivalent,
        flagged::{flagged_tests, ramp, unwritten_like},
    },
};
use burn_backend::{DType, cubecl::dtype_to_storage_type, ops::ConvOptions};
use burn_std::{Shape, TensorData};
use cubecl::{
    prelude::InputScalar,
    tune::{LocalTuner, TunableSet},
};

const HEIGHT: usize = 13;
const WIDTH: usize = 11;
const CHANNELS: usize = 6;
const KERNEL: usize = 3;
const WRONG_VALUE: f32 = 777.0;

/// A same-padded 3x3 weight gradient of channels-last operands, writing into an unwritten
/// `weight_grad`.
fn weight_gradient() -> ConvWeightCall<2> {
    let device = CubeDevice::default();
    let image_shape = [1, HEIGHT, WIDTH, CHANNELS];
    let operand = |shape: [usize; 4]| {
        let count = shape.iter().product();
        from_data(TensorData::new(ramp(count, 1.0), shape), &device)
    };
    let (input, out_grad) = (operand(image_shape), operand(image_shape));
    let weight_grad = empty_device_contiguous_dtype(
        input.client.clone(),
        device,
        Shape::from([CHANNELS, KERNEL, KERNEL, CHANNELS]),
        DType::F32,
    );
    let unwritten = unwritten_like(&input.client, &weight_grad.clone().into());
    ConvWeightCall {
        input,
        out_grad,
        weight_grad: CubeTensor {
            handle: unwritten.handle,
            ..weight_grad
        },
        options: ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
    }
}

/// `wgrad_direct`, then the candidate `second`.
fn correct_then(
    second: fn(ConvWeightCall<2>) -> Result<CheckedOutput, String>,
) -> TunableSet<ConvRaceKey, ConvWeightCall<2>, CheckedOutput, ConvIdentity> {
    let mut autotune = ConvCandidates::<ConvWeightCall<2>>::new(create_key::<2>);
    let group = autotune.group("conv", GroupPriority::DEFAULT);
    autotune
        .candidate(
            &group,
            ConvIdentity::named("wgrad_direct", |call: ConvWeightCall<2>| {
                call.produce(|call| {
                    wgrad_direct::<2>(call.input, call.out_grad, call.weight_grad, call.options)
                        .map_err(|why| format!("{why:?}"))
                })
            }),
        )
        .candidate_after(
            &group,
            ConvIdentity::named("second", move |call: ConvWeightCall<2>| second(call)),
        )
        .finish()
}

fn writes_nothing(call: ConvWeightCall<2>) -> Result<CheckedOutput, String> {
    call.produce(|_| Ok(()))
}

fn writes_wrong_values(call: ConvWeightCall<2>) -> Result<CheckedOutput, String> {
    call.produce(|call| {
        let wrong = InputScalar::new(WRONG_VALUE, dtype_to_storage_type(call.weight_grad.dtype));
        fill_device_dtype(call.weight_grad, wrong);
        Ok(())
    })
}

fn race(
    tuner: &'static LocalTuner<ConvRaceKey, CubeTuneId>,
    second: fn(ConvWeightCall<2>) -> Result<CheckedOutput, String>,
) {
    let call = weight_gradient();
    let client = call.input.client.clone();
    let tune_id = CubeTuneId::new(&client, &call.input.device);
    let tunables = tuner.init(&tune_id, move || correct_then(second));
    tuner.execute(&tune_id, &client, tunables, call);
}

flagged_tests!(ConvRaceKey, race, writes_nothing, writes_wrong_values);

#[test]
fn race_delivers_the_weight_gradient_to_its_destination() {
    let (call, expected) = (weight_gradient(), weight_gradient());
    wgrad_direct::<2>(
        expected.input,
        expected.out_grad,
        expected.weight_grad.clone(),
        expected.options,
    )
    .expect("the direct kernel serves");
    let client = call.input.client.clone();
    let out = call.weight_grad.clone();
    conv_weight_race::<2>(call);
    check_equivalent(&client, out.into(), expected.weight_grad.into())
        .expect("the destination holds the weight gradient");
}
