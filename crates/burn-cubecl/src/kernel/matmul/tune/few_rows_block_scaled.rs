use super::base::{MatmulAutotuneGroups, MatmulTunables, candidate_list};
use super::{block_scaled, few_rows, floor, roofline};
use crate::tune::Predictor;

/// The few-rows block-scaled autotune's candidates on the predictor's device: a decode's product of
/// two inputs the block-scaled tensor cores read as stored, raced over both bodies, since which one
/// is faster at a few rows depends on the product's shape and the device. The block-scaled kernel's
/// settings join the few-rows candidates' group, at the few-rows autotune's priority, after every
/// one of them.
///
/// Bounded by the few-rows roofline, the bytes the product reads: at a few rows the block-scaled
/// kernel is bound by those bytes as the shuffles are, so a few-rows candidate that reaches them
/// ends the round before a block-scaled setting compiles, and one that falls short leaves the round
/// to them.
pub(super) fn candidates(predictor: Predictor, groups: MatmulAutotuneGroups) -> MatmulTunables {
    let hw = predictor.hardware().clone();
    let mut autotune = candidate_list();
    let microkernel = autotune.group("microkernel", groups.few_rows);
    let autotune = few_rows::listed(
        autotune.bounded(roofline::few_rows),
        &microkernel,
        &predictor,
    );
    block_scaled::listed(&hw)
        .fold(autotune, |autotune, tunable| {
            autotune.candidate_after(&microkernel, tunable)
        })
        .floor(floor::decoded(&hw))
        .finish()
}
