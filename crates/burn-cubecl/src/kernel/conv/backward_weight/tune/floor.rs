//! The floor under the weight gradient race: `wgrad_direct`, which serves every weight gradient.

use super::base::ConvWeightCall;
use crate::{
    kernel::conv::{ConvCandidates, ConvIdentity, backward_weight::wgrad_direct, cause},
    tune::{HasDestination, Identity},
};

pub fn register<const N: usize>(
    autotune: ConvCandidates<ConvWeightCall<N>>,
) -> ConvCandidates<ConvWeightCall<N>> {
    autotune.floor(ConvIdentity::named(
        "wgrad_direct_floor",
        |call: ConvWeightCall<N>| {
            call.produce(|call| {
                wgrad_direct::<N>(call.input, call.out_grad, call.weight_grad, call.options)
                    .map_err(cause)
            })
        },
    ))
}
