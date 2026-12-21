//! The tile convolution autotune under the autotune checks, on a device.

use super::*;
use crate::{
    CubeDevice,
    kernel::{cast, conv::tile::{elems, windows}},
    ops::{from_data, numeric::empty_device_contiguous_dtype},
    tensor::CubeTensor,
    tune::{
        check_equivalent,
        flagged::{flagged_tests, overwrite, ramp, unwritten_like},
    },
};
use burn_backend::{DType, cubecl::dtype_to_storage_type};
use burn_std::{Shape, TensorData};
use cubek::std::InputBinding;

const HEIGHT: usize = 13;
const WIDTH: usize = 11;
const CHANNELS: usize = 6;
const KERNEL: usize = 3;
const WRONG_VALUE: f32 = 777.0;

fn binding(tensor: &CubeTensor) -> InputBinding {
    InputBinding::new(
        tensor.clone().binding(),
        dtype_to_storage_type(tensor.dtype),
    )
}

/// The weight gradient of a same-padded 3x3 convolution of channels-last operands, into an
/// unwritten buffer.
fn weight_gradient(dtype: DType) -> TileConvInputs {
    let device = CubeDevice::default();
    let operand = |shape: [usize; 4]| {
        let count = shape.iter().product();
        cast(from_data(TensorData::new(ramp(count, 1.0), shape), &device), dtype)
    };
    let shape = [1, HEIGHT, WIDTH, CHANNELS];
    let (input, out_grad) = (operand(shape), operand(shape));
    let empty = empty_device_contiguous_dtype(
        input.client.clone(),
        device,
        Shape::from([CHANNELS, KERNEL, KERNEL, CHANNELS]),
        dtype,
    );
    let unwritten = unwritten_like(&input.client, &empty.clone().into());
    let weight_grad = CubeTensor {
        handle: unwritten.handle,
        ..empty
    };
    let windows = windows(&[1; 2], &[(1, 1); 2], &[1; 2]).expect("same padding is a window");
    let tensors = ConvTensors::backward_weight(
        &input.client,
        binding(&input),
        binding(&out_grad),
        weight_grad.clone().binding(),
        &windows,
        elems(dtype, dtype, dtype),
    )
    .expect("the weight gradient of this convolution is stated");
    Written::new(tensors, weight_grad.into())
}

fn floor_run(inputs: TileConvInputs) -> Result<CheckedOutput, String> {
    let client = inputs.operands.client().clone();
    let dev = device(&client);
    inputs.run(&client, |tensors| {
        launch_floor(&dev.list, &dev.hw, tensors).map_err(|refusal| format!("{refusal:?}"))
    })
}

fn writes_nothing(inputs: TileConvInputs) -> Result<CheckedOutput, String> {
    let client = inputs.operands.client().clone();
    inputs.run(&client, |_| Ok(()))
}

fn writes_wrong_values(inputs: TileConvInputs) -> Result<CheckedOutput, String> {
    let client = inputs.operands.client().clone();
    let target = inputs.outputs[0].clone();
    inputs.run(&client, |_| {
        overwrite(&client, &target, WRONG_VALUE);
        Ok(())
    })
}

fn flagged(
    tuner: &'static LocalTuner<CubeStagedConvTuneKey, ServiceId>,
    second: fn(TileConvInputs) -> Result<CheckedOutput, String>,
) {
    let inputs = weight_gradient(DType::F32);
    let client = inputs.operands.client().clone();
    let id = client.service_id();
    let hw = device(&client).hw.clone();
    let tunables = tuner.init(&id, move || {
        let hw = hw.clone();
        let mut autotune = TileConvAutotune::new(move |inputs: &TileConvInputs| {
            CubeStagedConvTuneKey::of(&inputs.operands, &hw)
        });
        let group = autotune.group(TILE_GROUP, GroupPriority::DEFAULT);
        autotune
            .candidate(
                &group,
                <TileConvIdentity as Identity>::named("correct", floor_run),
            )
            .candidate_after(
                &group,
                <TileConvIdentity as Identity>::named("second", second),
            )
            .finish()
    });
    tuner.execute(&id, &client, tunables, inputs);
}

flagged_tests!(
    CubeStagedConvTuneKey,
    ServiceId,
    flagged,
    writes_nothing,
    writes_wrong_values
);

/// Needs a matrix instruction for `f16`, which the staged settings require; a device without one
/// serves no staged setting, so there is no race to run.
#[test]
fn race_leaves_the_weight_gradient_in_its_buffer() {
    let (race, reference) = (weight_gradient(DType::F16), weight_gradient(DType::F16));
    let client = race.operands.client().clone();
    if !staged_supports_elements(&client, &elems(DType::F16, DType::F16, DType::F16)) {
        eprintln!("no matrix instruction for f16 on this device: the tile path serves nothing");
        return;
    }
    let (out, expected) = (race.outputs[0].clone(), reference.outputs[0].clone());
    floor_run(reference).expect("the floor serves the weight gradient");
    conv_tile_autotune(race.operands, out.clone()).expect("the tile path serves it");
    check_equivalent(&client, out, expected).expect("the weight gradient holds the convolution's");
}
