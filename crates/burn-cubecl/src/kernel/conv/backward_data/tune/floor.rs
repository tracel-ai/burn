//! The floor under the data gradient race: `dgrad_direct`, which serves every data gradient.

use super::base::ConvDataCall;
use crate::{
    kernel::conv::{ConvCandidates, ConvIdentity, backward_data::dgrad_direct, cause},
    tune::{HasDestination, Identity},
};

pub(super) fn register<const N: usize>(
    autotune: ConvCandidates<ConvDataCall<N>>,
) -> ConvCandidates<ConvDataCall<N>> {
    autotune.floor(ConvIdentity::named(
        "dgrad_direct_floor",
        |call: ConvDataCall<N>| {
            call.produce(|call| {
                dgrad_direct::<N>(call.out_grad, call.weights, call.in_grad, call.options)
                    .map_err(cause)
            })
        },
    ))
}
