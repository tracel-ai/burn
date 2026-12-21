use super::base::ConvDataCall;
use crate::kernel::conv::{ConvRaceKey, data_key};

/// The key of the data gradient `call` states.
pub(super) fn create_key<const N: usize>(call: &ConvDataCall<N>) -> ConvRaceKey {
    let ConvDataCall {
        out_grad,
        weights,
        in_grad,
        options,
    } = call;
    data_key(out_grad, weights, in_grad, options)
}
