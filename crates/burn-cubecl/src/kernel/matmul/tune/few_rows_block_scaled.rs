use super::base::{MatmulAutotuneGroups, MatmulTunables, candidate_list};
use super::{block_scaled, few_rows, floor, roofline};
use crate::tune::Predictor;

/// The few-rows block-scaled autotune's candidates on the predictor's device: a decode's product of
/// two inputs the block-scaled tensor cores read as stored, raced over both bodies, since which one
/// is faster at a few rows depends on the product's shape and the device. The block-scaled
/// candidates are a group of their own beside the few-rows candidates', at the few-rows autotune's
/// priority, each prioritized by `predictor` and stopping on its own patience: the few-rows group
/// running out of it skips none of the block-scaled candidates.
///
/// Bounded by the few-rows roofline, the bytes the product reads: at a few rows the block-scaled
/// kernels are bound by those bytes as the shuffles are, and both come close to them, so a
/// candidate of one body reaching the bound says nothing of the other. Each group's bound
/// therefore ends that group alone ([`group_ending_alone`](crate::tune::Autotune::group_ending_alone)):
/// both bodies are measured to their own stop on every key, and the faster candidate under the
/// bound wins it.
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
    block_scaled::listed(autotune, &block_scaled_group, &predictor)
        .floor(floor::decoded(&hw))
        .finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek::std::devices;

    #[test]
    fn combines_few_rows_and_block_scaled_candidates() {
        let predictor = Predictor::described(devices::offering_nvfp4(devices::h100()));
        let groups = MatmulAutotuneGroups::default();
        let few_rows = few_rows::candidates(predictor.clone(), groups);
        let block_scaled = block_scaled::candidates(predictor.clone(), groups);
        let combined = candidates(predictor, groups);

        // The combined table needs only one decoded fallback and one group layout marker.
        assert_eq!(combined.len(), few_rows.len() + block_scaled.len() - 2);
    }
}
