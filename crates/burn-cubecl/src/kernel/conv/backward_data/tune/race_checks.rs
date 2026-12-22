//! The data gradient race under the autotune checks, on a device.

use super::{
    base::{ConvDataCall, conv_data_race},
    key::create_key,
};
use crate::{
    CubeDevice, CubeTuneId,
    kernel::conv::{ConvCandidates, ConvIdentity, ConvRaceKey, backward_data::dgrad_direct},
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

/// A same-padded 3x3 data gradient of channels-last operands, writing into an unwritten
/// `in_grad`.
fn data_gradient() -> ConvDataCall<2> {
    let device = CubeDevice::default();
    let image_shape = [1, HEIGHT, WIDTH, CHANNELS];
    let operand = |shape: [usize; 4]| {
        let count = shape.iter().product();
        from_data(TensorData::new(ramp(count, 1.0), shape), &device)
    };
    let (out_grad, weights) = (operand(image_shape), operand([CHANNELS, KERNEL, KERNEL, CHANNELS]));
    let in_grad = empty_device_contiguous_dtype(
        out_grad.client.clone(),
        device,
        Shape::from(image_shape),
        DType::F32,
    );
    let unwritten = unwritten_like(&out_grad.client, &in_grad.clone().into());
    ConvDataCall {
        out_grad,
        weights,
        in_grad: CubeTensor {
            handle: unwritten.handle,
            ..in_grad
        },
        options: ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
    }
}

/// `dgrad_direct`, then the candidate `second`.
fn correct_then(
    second: fn(ConvDataCall<2>) -> Result<CheckedOutput, String>,
) -> TunableSet<ConvRaceKey, ConvDataCall<2>, CheckedOutput, ConvIdentity> {
    let mut autotune = ConvCandidates::<ConvDataCall<2>>::new(create_key::<2>);
    let group = autotune.group("conv", GroupPriority::DEFAULT);
    autotune
        .candidate(
            &group,
            ConvIdentity::named("dgrad_direct", |call: ConvDataCall<2>| {
                call.produce(|call| {
                    dgrad_direct::<2>(call.out_grad, call.weights, call.in_grad, call.options)
                        .map_err(|why| format!("{why:?}"))
                })
            }),
        )
        .candidate_after(
            &group,
            ConvIdentity::named("second", move |call: ConvDataCall<2>| second(call)),
        )
        .finish()
}

fn writes_nothing(call: ConvDataCall<2>) -> Result<CheckedOutput, String> {
    call.produce(|_| Ok(()))
}

fn writes_wrong_values(call: ConvDataCall<2>) -> Result<CheckedOutput, String> {
    call.produce(|call| {
        let wrong = InputScalar::new(WRONG_VALUE, dtype_to_storage_type(call.in_grad.dtype));
        fill_device_dtype(call.in_grad, wrong);
        Ok(())
    })
}

fn race(
    tuner: &'static LocalTuner<ConvRaceKey, CubeTuneId>,
    second: fn(ConvDataCall<2>) -> Result<CheckedOutput, String>,
) {
    let call = data_gradient();
    let client = call.out_grad.client.clone();
    let tune_id = CubeTuneId::new(&client, &call.out_grad.device);
    let tunables = tuner.init(&tune_id, move || correct_then(second));
    tuner.execute(&tune_id, &client, tunables, call);
}

flagged_tests!(ConvRaceKey, race, writes_nothing, writes_wrong_values);

#[test]
fn race_delivers_the_data_gradient_to_its_destination() {
    let (call, expected) = (data_gradient(), data_gradient());
    dgrad_direct::<2>(
        expected.out_grad,
        expected.weights,
        expected.in_grad.clone(),
        expected.options,
    )
    .expect("the direct kernel serves");
    let client = call.out_grad.client.clone();
    let out = call.in_grad.clone();
    conv_data_race::<2>(call);
    check_equivalent(&client, out.into(), expected.in_grad.into())
        .expect("the destination holds the data gradient");
}
