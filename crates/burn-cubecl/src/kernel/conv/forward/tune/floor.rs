//! The floor under the forward race: `conv_direct`, which serves every convolution.

use super::base::{ConvCandidates, ConvForwardCall};
use crate::{
    kernel::conv::{ConvIdentity, conv_direct},
    tune::Identity,
};

pub(super) fn register<const N: usize>(autotune: ConvCandidates<N>) -> ConvCandidates<N> {
    autotune.floor(ConvIdentity::named(
        "conv_direct_floor",
        |call: ConvForwardCall<N>| {
            call.produce(|call| {
                conv_direct::<N>(call.input, call.weight, call.bias, call.options, call.out)
                    .map_err(|why| format!("{why:?}"))
            })
        },
    ))
}
