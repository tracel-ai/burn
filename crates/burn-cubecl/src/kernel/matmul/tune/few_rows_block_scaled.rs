use super::base::{MatmulAutotuneGroups, MatmulTunables, candidate_list};
use super::{block_scaled, few_rows, floor, roofline};
use crate::tune::Predictor;

/// The few-rows block-scaled autotune's candidates on the predictor's device: a decode's product of
/// two inputs the block-scaled tensor cores read as stored, raced over both bodies, since which one
/// is faster at a few rows depends on the product's shape and the device. The block-scaled kernel's
/// settings are a group of their own beside the few-rows candidates', at the few-rows autotune's
/// priority, so both race in one round, the block-scaled settings after every few-rows candidate,
/// and each group stops on its own patience: the few-rows group running out of it skips none of
/// the block-scaled settings.
///
/// Bounded by the few-rows roofline, the bytes the product reads: at a few rows the block-scaled
/// kernel is bound by those bytes as the shuffles are, and both come close to them, so a candidate
/// of one body reaching the bound says nothing of the other. Each group's bound therefore ends that
/// group alone ([`group_ending_alone`](crate::tune::Autotune::group_ending_alone)): both bodies are
/// measured to their own stop on every key, and the faster candidate under the bound wins it.
pub(super) fn candidates(predictor: Predictor, groups: MatmulAutotuneGroups) -> MatmulTunables {
    let hw = predictor.hardware().clone();
    let mut autotune = candidate_list();
    let shuffles = autotune.group_ending_alone("microkernel", groups.few_rows);
    let staged = autotune.group_ending_alone("staged", groups.few_rows);
    let block_scaled_group = autotune.group_ending_alone("block-scaled", groups.few_rows);
    let autotune = few_rows::listed(
        autotune.bounded(roofline::few_rows),
        &shuffles,
        &staged,
        &predictor,
    );
    block_scaled::listed(&hw)
        .fold(autotune, |autotune, tunable| {
            autotune.candidate_after(&block_scaled_group, tunable)
        })
        .floor(floor::decoded(&hw))
        .finish()
}
