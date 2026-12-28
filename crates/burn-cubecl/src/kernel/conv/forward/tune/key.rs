use super::base::ConvForwardCall;
use crate::kernel::conv::{ConvRaceKey, conv_key};

/// The key of the convolution `call` states.
pub fn create_key<const N: usize>(call: &ConvForwardCall<N>) -> ConvRaceKey {
    let ConvForwardCall {
        input,
        weight,
        bias,
        options,
        ..
    } = call;
    let in_channels = input.meta.shape()[input.meta.shape().num_dims() - 1];
    conv_key(
        input,
        weight,
        weight,
        in_channels,
        1,
        bias.is_some(),
        options,
    )
}
