use crate::{
    kernel::conv::ConvRaceKey,
    tune::{CandidatePriority, TuneCandidate},
};
use cubek::convolution::AcceleratedTileKind;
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

/// The three ways the implicit gemm kernels read their operands.
#[derive(Clone, Copy)]
pub(crate) enum GemmKind {
    Sync,
    Async,
    Tma,
}

/// The implicit gemm kernels the forward and weight gradient races offer, by name and in the order they are listed.
pub(crate) const GEMM_KERNELS: [(&str, GemmKind, AcceleratedTileKind); 6] = [
    (
        "simple_sync_cmma",
        GemmKind::Sync,
        AcceleratedTileKind::Cmma,
    ),
    ("simple_sync_mma", GemmKind::Sync, AcceleratedTileKind::Mma),
    (
        "simple_async_cmma",
        GemmKind::Async,
        AcceleratedTileKind::Cmma,
    ),
    (
        "simple_async_mma",
        GemmKind::Async,
        AcceleratedTileKind::Mma,
    ),
    ("simple_tma_cmma", GemmKind::Tma, AcceleratedTileKind::Cmma),
    ("simple_tma_mma", GemmKind::Tma, AcceleratedTileKind::Mma),
];

/// A kernel other than the tile routine, named as its cached winner is.
#[derive(Clone)]
pub(crate) struct KernelCandidate<K> {
    name: &'static str,
    kernel: K,
    hardware: Arc<Hardware>,
}

impl<K: ConvKernel> KernelCandidate<K> {
    pub(crate) fn new(name: &'static str, kernel: K, hardware: &Arc<Hardware>) -> Self {
        Self {
            name,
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
}

impl<K: ConvKernel> TuneCandidate for KernelCandidate<K> {
    type Strategy = &'static str;
    type Key = ConvRaceKey;
    type Blueprint = ();

    fn strategy(&self) -> &&'static str {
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

impl GemmKind {
    /// Whether `hw` offers a matrix instruction of kind `tile`.
    pub(crate) fn offers_tile(hw: &Hardware, tile: AcceleratedTileKind) -> bool {
        let matmul = &hw.properties.features.matmul;
        match tile {
            AcceleratedTileKind::Cmma => matmul.cmma.iter().next().is_some(),
            AcceleratedTileKind::Mma => matmul.mma.iter().next().is_some(),
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::kernel::conv::dense_key;
    use cubek::std::devices;

    #[derive(Clone, Copy)]
    struct Unit;

    impl ConvKernel for Unit {
        fn serves(&self, key: &ConvRaceKey, hw: &Hardware) -> bool {
            key.served_by_unit(hw)
        }
    }

    #[test]
    fn a_serving_kernel_is_placed_below_every_predicted_tile_and_above_a_refusal() {
        let hw = Arc::new(devices::h100());
        let kernel = KernelCandidate::new("conv_unit_narrow", Unit, &hw);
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
