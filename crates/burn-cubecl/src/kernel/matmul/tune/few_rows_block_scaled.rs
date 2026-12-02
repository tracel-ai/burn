use super::base::{MatmulAutotuneGroups, MatmulTunables, candidate_list};
use super::{block_scaled, few_rows, floor, roofline};
use crate::tune::Predictor;

/// The few-rows block-scaled autotune's candidates on `hw`: a decode's product of two inputs the
/// block-scaled tensor cores read as stored, raced over both bodies, since which one is faster
/// at a few rows depends on the product's shape and the device. The few-rows candidates and the
/// block-scaled kernel's settings share one group, at the few-rows autotune's priority, so a
/// round measures them together.
///
/// Bounded by the few-rows roofline, the bytes the product reads: at a few rows the block-scaled
/// kernel is bound by those bytes as the shuffles are, so a candidate that reaches them ends the
/// round fairly.
pub(super) fn candidates(predictor: Predictor, groups: MatmulAutotuneGroups) -> MatmulTunables {
    let hw = predictor.hardware().clone();
    let mut autotune = candidate_list();
    let microkernel = autotune.group("microkernel", groups.few_rows);
    let autotune = few_rows::listed(
        autotune.bounded(roofline::few_rows),
        &microkernel,
        &predictor,
    );
    block_scaled::listed(autotune, &microkernel, &hw)
        .floor(floor::decoded(&hw))
        .finish()
}
