use super::base::ConvForwardCall;
use crate::kernel::conv::{ConvRaceKey, conv_key};

/// The key of the convolution `call` states.
pub(super) fn create_key<const N: usize>(call: &ConvForwardCall<N>) -> ConvRaceKey {
    let ConvForwardCall {
        input,
        weight,
        bias,
        options,
        ..
    } = call;
    let in_channels = input.meta.shape()[input.meta.shape().num_dims() - 1];
    ConvRaceKey {
        has_bias: bias.is_some(),
        ..conv_key(input, weight, weight, in_channels, 1, options)
    }
}
