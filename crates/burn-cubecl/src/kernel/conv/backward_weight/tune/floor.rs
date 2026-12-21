//! The candidate under the weight gradient race that serves every problem.

use super::base::{ConvProduct, ConvWeightCall};
use crate::kernel::conv::backward_weight::fallback::wgrad_direct;

/// [`wgrad_direct`], which asks nothing of the device or the shapes.
pub(super) fn launch_floor<const N: usize>(call: ConvWeightCall<N>) -> Result<ConvProduct, String> {
    let product = ConvProduct::of(&call);
    let ConvWeightCall {
        input,
        out_grad,
        weight_grad,
        options,
    } = call;
    wgrad_direct::<N>(input, out_grad, weight_grad, options)
        .map_err(|why| format!("the direct floor failed: {why:?}"))?;
    Ok(product)
}
