use super::base::ConvWeightCall;
use crate::kernel::conv::{ConvRaceKey, conv_key};

/// The key of the weight gradient `call` states.
pub fn create_key<const N: usize>(call: &ConvWeightCall<N>) -> ConvRaceKey {
    let ConvWeightCall {
        input,
        out_grad,
        weight_grad,
        options,
    } = call;
    let out_channels = weight_grad.meta.shape()[0];
    conv_key(
        input,
        weight_grad,
        out_grad,
        out_channels,
        options.groups,
        false,
        options,
    )
}
