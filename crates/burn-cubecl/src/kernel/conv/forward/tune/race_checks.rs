//! The forward race under the autotune checks, on a device.

use super::{
    base::{ConvForwardCall, conv_forward_race},
    key::create_key,
};
use crate::{
    CubeDevice, CubeTuneId,
    kernel::conv::{ConvCandidates, ConvIdentity, ConvRaceKey, conv_direct},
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

/// A same-padded 3x3 convolution of channels-last operands, writing into an unwritten `out`.
fn convolution() -> ConvForwardCall<2> {
    let device = CubeDevice::default();
    let input_shape = [1, HEIGHT, WIDTH, CHANNELS];
    let weight_shape = [CHANNELS, KERNEL, KERNEL, CHANNELS];
    let operand = |shape: [usize; 4]| {
        let count = shape.iter().product();
        from_data(TensorData::new(ramp(count, 1.0), shape), &device)
    };
    let (input, weight) = (operand(input_shape), operand(weight_shape));
    let out = empty_device_contiguous_dtype(
        input.client.clone(),
        device,
        Shape::from(input_shape),
        DType::F32,
    );
    let unwritten = unwritten_like(&input.client, &out.clone().into());
    ConvForwardCall {
        input,
        weight,
        bias: None,
        options: ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        out: CubeTensor {
            handle: unwritten.handle,
            ..out
        },
    }
}

/// `conv_direct`, then the candidate `second`.
fn correct_then(
    second: fn(ConvForwardCall<2>) -> Result<CheckedOutput, String>,
) -> TunableSet<ConvRaceKey, ConvForwardCall<2>, CheckedOutput, ConvIdentity> {
    let mut autotune = ConvCandidates::<ConvForwardCall<2>>::new(create_key::<2>);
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

fn writes_nothing(call: ConvForwardCall<2>) -> Result<CheckedOutput, String> {
    call.produce(|_| Ok(()))
}

fn writes_wrong_values(call: ConvForwardCall<2>) -> Result<CheckedOutput, String> {
    call.produce(|call| {
        let wrong = InputScalar::new(WRONG_VALUE, dtype_to_storage_type(call.out.dtype));
        fill_device_dtype(call.out, wrong);
        Ok(())
    })
}

fn race(
    tuner: &'static LocalTuner<ConvRaceKey, CubeTuneId>,
    second: fn(ConvForwardCall<2>) -> Result<CheckedOutput, String>,
) {
    let call = convolution();
    let client = call.input.client.clone();
    let tune_id = CubeTuneId::new(&client, &call.input.device);
    let tunables = tuner.init(&tune_id, move || correct_then(second));
    tuner.execute(&tune_id, &client, tunables, call);
}

flagged_tests!(ConvRaceKey, race, writes_nothing, writes_wrong_values);

#[test]
fn race_delivers_the_convolution_to_its_destination() {
    let (call, expected) = (convolution(), convolution());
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
    conv_forward_race::<2>(call);
    check_equivalent(&client, out.into(), expected.out.into())
        .expect("the destination holds the convolution");
}
