use crate::{
    kernel::conv::ConvRaceKey,
    tune::{CandidatePriority, TuneCandidate},
};
use cubecl::features::Tma;
use cubek::convolution::AcceleratedTileKind;
use cubek::std::Hardware;

/// How a convolution kernel other than the tile routine is told apart from the key.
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

/// A kernel other than the tile routine, named as its cached winner is.
#[derive(Clone)]
pub(crate) struct KernelCandidate<K> {
    name: &'static str,
    kernel: K,
    hardware: Hardware,
}

impl<K: ConvKernel> KernelCandidate<K> {
    pub(crate) fn new(name: &'static str, kernel: K, hardware: &Hardware) -> Self {
        Self {
            name,
            kernel,
            hardware: hardware.clone(),
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        self.name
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

/// Whether the unit-register lowering serves `key` on `hw`.
pub(crate) fn unit_serves(key: &ConvRaceKey, hw: &Hardware) -> bool {
    key.is_ungrouped()
        && key.lowers_f32()
        && (1..=3).contains(&key.kernel_size.len())
        && hw.properties.hardware.num_cpu_cores.is_none()
}

/// Whether the implicit gemm read `kind` at matrix tile `tile` serves `key` on `hw`.
pub(crate) fn gemm_serves(
    key: &ConvRaceKey,
    hw: &Hardware,
    kind: GemmKind,
    tile: AcceleratedTileKind,
) -> bool {
    let tma = !matches!(kind, GemmKind::Tma) || hw.properties.features.tma.contains(Tma::Base);
    key.is_ungrouped() && key.is_half_or_f32() && tma && offers_tile(hw, tile)
}

/// Whether `hw` offers a matrix instruction of kind `tile`.
pub(crate) fn offers_tile(hw: &Hardware, tile: AcceleratedTileKind) -> bool {
    let matmul = &hw.properties.features.matmul;
    match tile {
        AcceleratedTileKind::Cmma => matmul.cmma.iter().next().is_some(),
        AcceleratedTileKind::Mma => matmul.mma.iter().next().is_some(),
    }
}
