//! The floor under the forward race: `conv_direct`, which serves every convolution.

use super::base::ConvForwardCall;
use crate::{
    kernel::conv::{ConvCandidates, ConvIdentity, cause, conv_direct},
    tune::{HasDestination, Identity},
};

pub fn register<const N: usize>(
    autotune: ConvCandidates<ConvForwardCall<N>>,
) -> ConvCandidates<ConvForwardCall<N>> {
    autotune.floor(ConvIdentity::named(
        "conv_direct_floor",
        |call: ConvForwardCall<N>| {
            call.produce(|call| {
                conv_direct::<N>(call.input, call.weight, call.bias, call.options, call.out)
                    .map_err(cause)
            })
        },
    ))
}
