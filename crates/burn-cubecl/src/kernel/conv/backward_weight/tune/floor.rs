//! The floor under the weight gradient race: `wgrad_direct`, which serves every weight gradient.

use super::base::{ConvCandidates, ConvWeightCall};
use crate::{
    kernel::conv::{ConvIdentity, backward_weight::wgrad_direct},
    tune::Identity,
};

pub(super) fn register<const N: usize>(autotune: ConvCandidates<N>) -> ConvCandidates<N> {
    autotune.floor(ConvIdentity::named(
        "wgrad_direct_floor",
        |call: ConvWeightCall<N>| {
            call.produce(|call| {
                wgrad_direct::<N>(call.input, call.out_grad, call.weight_grad, call.options)
                    .map_err(|why| format!("{why:?}"))
            })
        },
    ))
}
