use crate::{
    kernel::conv::ConvRaceKey,
    tune::{CandidatePriority, TuneCandidate},
};
use cubek::std::Hardware;
use std::{fmt::Display, sync::Arc};

/// How a convolution kernel other than the tile routine is told apart from the key.
///
/// # Assumptions
///
/// A kernel the key refuses is ranked last but still launches, so its lowering declines what it
/// cannot serve.
pub(crate) trait ConvKernel: Copy + Send + Sync + 'static {
    /// Whether the kernel can serve the convolution `key` states on `hw`; the real shapes can
    /// still refuse it at launch.
    fn serves(&self, key: &ConvRaceKey, hw: &Hardware) -> bool;
}

/// A kernel other than the tile routine, named as its cached winner is.
#[derive(Clone)]
pub(crate) struct KernelCandidate<K> {
    name: String,
    kernel: K,
    hardware: Arc<Hardware>,
}

impl<K: ConvKernel> KernelCandidate<K> {
    pub(crate) fn new(name: impl Into<String>, kernel: K, hardware: &Arc<Hardware>) -> Self {
        Self {
            name: name.into(),
            kernel,
            hardware: hardware.clone(),
        }
    }

    /// The error of this kernel declining a launch for `why`.
    pub(crate) fn refusal(&self, why: impl Display) -> String {
        format!("{} does not serve this problem: {why}", self.name)
    }

    pub(crate) fn kernel(&self) -> K {
        self.kernel
    }

    /// The device this kernel is a candidate on.
    pub(crate) fn hardware(&self) -> &Hardware {
        &self.hardware
    }
}

impl<K: ConvKernel> TuneCandidate for KernelCandidate<K> {
    type Strategy = String;
    type Key = ConvRaceKey;
    type Blueprint = ();

    fn strategy(&self) -> &String {
        &self.name
    }

    /// Below every tile setting whose time is predicted, so that with nothing measured the tile
    /// routine goes first and a kernel is the fallback; last where the key refuses it.
    fn priority(&self, key: &ConvRaceKey) -> CandidatePriority {
        match self.kernel.serves(key, &self.hardware) {
            true => CandidatePriority::UNPREDICTED,
            false => CandidatePriority::LAST,
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::kernel::conv::dense_key;
    use cubek::std::devices;

    #[derive(Clone, Copy)]
    struct Units;

    impl ConvKernel for Units {
        fn serves(&self, key: &ConvRaceKey, hw: &Hardware) -> bool {
            key.served_by_units(hw)
        }
    }

    #[test]
    fn a_serving_kernel_is_placed_below_every_predicted_tile_and_above_a_refusal() {
        let hw = Arc::new(devices::h100());
        let kernel = KernelCandidate::new("conv_units", Units, &hw);
        assert_eq!(
            kernel.priority(&dense_key(1, 64, 3)),
            CandidatePriority::UNPREDICTED
        );
        assert_eq!(
            kernel.priority(&dense_key(64, 64, 3)),
            CandidatePriority::LAST
        );
    }
}
