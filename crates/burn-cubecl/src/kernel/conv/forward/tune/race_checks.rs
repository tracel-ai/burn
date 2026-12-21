//! The forward race under the autotune checks, on a device: a candidate that writes nothing must
//! not pass the check by handing back what the candidate before it wrote.

use super::{
    base::{ConvCandidates, ConvForwardCall, ConvIdentity},
    key::create_key,
};
use crate::{
    CubeDevice, CubeTuneId,
    kernel::conv::{ConvForwardKey, ConvStrategy, conv_direct, conv_forward},
    ops::{from_data, numeric::empty_device_contiguous_dtype},
    tune::{GroupPriority, Identity},
};
use burn_backend::{DType, ops::ConvOptions};
use burn_std::{Shape, TensorData};
use cubecl::tune::{LocalTuner, TunableSet, local_tuner};

use super::base::ConvProduct;

static TUNER: LocalTuner<ConvForwardKey, CubeTuneId> = local_tuner!("conv-forward-silent");

fn data(count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 7919) % 13) as f32 * 0.1 - 0.5)
        .collect()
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

#[test]
#[should_panic(expected = "disagree")]
fn a_candidate_that_writes_nothing_is_flagged_by_the_checks() {
    let device = CubeDevice::default();
    let input = from_data(
        TensorData::new(data(16 * 16 * 16), [1, 16, 16, 16]),
        &device,
    );
    let weight = from_data(
        TensorData::new(data(16 * 3 * 3 * 16), [16, 3, 3, 16]),
        &device,
    );
    let client = input.client.clone();
    let out = empty_device_contiguous_dtype(
        client.clone(),
        device.clone(),
        Shape::from([1, 16, 16, 16]),
        DType::F32,
    );
    let call = ConvForwardCall {
        input,
        weight,
        bias: None,
        options: ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        out,
    };
    let tune_id = CubeTuneId::new(&client, &device);
    let tunables = TUNER.init(&tune_id, correct_then_silent);
    TUNER.execute(&tune_id, &client, tunables, call);
}

#[test]
fn the_real_race_passes_the_checks_with_the_output_poisoned() {
    let device = CubeDevice::default();
    let input = from_data(
        TensorData::new(data(16 * 16 * 16), [1, 16, 16, 16]),
        &device,
    );
    let weight = from_data(
        TensorData::new(data(16 * 3 * 3 * 16), [16, 16, 3, 3]),
        &device,
    );
    conv_forward::<2>(
        input,
        weight,
        None,
        ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        ConvStrategy::Autotune,
    )
    .expect("the race computes the convolution");
}
