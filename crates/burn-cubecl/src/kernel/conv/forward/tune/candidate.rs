//! The candidates of the forward race: the tile routine at each of its settings, and the other
//! forward kernels, each by name.

use super::base::{ConvCandidates, ConvForwardCall, ConvIdentity};
use crate::{
    kernel::conv::{
        ConvForwardKey, conv_im2col, conv_im2col_1x1,
        forward::depthwise::{conv_depthwise, skips_filter},
        forward::implicit_gemm::*,
        tile::{conv_tile, elems, is_depthwise_channels, windows},
        unit::conv_unit,
    },
    tune::{Arithmetic, CandidatePriority, CheckedOutput, GroupPriority, Predictor, TuneCandidate},
};
use burn_backend::{DType, cubecl::dtype_to_storage_type, ops::conv::calculate_conv_output_sizes};
use cubecl::features::Tma;
use cubek::convolution::{
    AcceleratedTileKind, DepthwiseStrategy, DepthwiseTiling, UnitStrategy, UnitTiling,
    components::{ConvSetupError, ConvolutionOperation},
    kernels::tiled::{
        ConvBias, CubeStagedConvCandidate, CubeStagedConvPrepared, CubeStagedConvSettings,
        CubeStagedConvTuneKey, SpatialDim,
    },
};
use cubek::std::Hardware;

/// The most taps of an F32 filter the unit and im2col lowerings take.
const MOST_LOWERED_TAPS: usize = 49;

// The tilings the depthwise routine is offered under, beside the one it picks for itself.
const DEPTHWISE_8X4_LINED: DepthwiseStrategy = DepthwiseStrategy::Fixed(DepthwiseTiling {
    rows: 8,
    cols: 4,
    chans: 1,
    lines: 2,
});
const DEPTHWISE_2X4_SCALAR: DepthwiseStrategy = DepthwiseStrategy::Fixed(DepthwiseTiling {
    rows: 2,
    cols: 4,
    chans: 1,
    lines: 1,
});
const DEPTHWISE_8X2_LINED: DepthwiseStrategy = DepthwiseStrategy::Fixed(DepthwiseTiling {
    rows: 8,
    cols: 2,
    chans: 1,
    lines: 2,
});
const DEPTHWISE_4X2_SCALAR: DepthwiseStrategy = DepthwiseStrategy::Fixed(DepthwiseTiling {
    rows: 4,
    cols: 2,
    chans: 1,
    lines: 1,
});

/// One setting of the tile routine, placed by its estimate for the key.
#[derive(Clone)]
struct TileCandidate {
    candidate: CubeStagedConvCandidate,
    predictor: Predictor,
}

impl TileCandidate {
    fn launch<const N: usize>(&self, call: ConvForwardCall<N>) -> Result<CheckedOutput, String> {
        call.produce(|call| {
            conv_tile::<N>(
                &self.candidate,
                &call.input,
                &call.weight,
                call.bias.as_ref(),
                &call.options,
                &call.out,
            )
            .map_err(|why| format!("{} does not serve this problem: {why:?}", self.strategy()))
        })
    }
}

impl TuneCandidate for TileCandidate {
    type Strategy = CubeStagedConvSettings;
    type Key = ConvForwardKey;
    type Blueprint = CubeStagedConvPrepared;

    fn strategy(&self) -> &CubeStagedConvSettings {
        self.candidate.settings()
    }

    /// Its estimate timed at the device's peaks; last where the key is one the tile path does not
    /// state or its routine declines.
    fn priority(&self, key: &ConvForwardKey) -> CandidatePriority {
        let Some(staged) = staged_key(key) else {
            return CandidatePriority::LAST;
        };
        let hw = self.predictor.hardware();
        let arithmetic = Arithmetic::contraction(hw, staged.lhs, staged.rhs, staged.sum);
        self.predictor
            .priority_of(self.candidate.estimate(&staged), arithmetic)
    }

    fn blueprint(&self, key: &ConvForwardKey) -> Option<CubeStagedConvPrepared> {
        self.candidate.prepared(&staged_key(key)?)
    }
}

/// The convolution `key` states as the tile path keys it, or `None` where the tile path does not
/// serve it: a depthwise convolution, or an end padding neither the beginning's nor none.
pub(super) fn staged_key(key: &ConvForwardKey) -> Option<CubeStagedConvTuneKey> {
    let channels = key.in_channels_per_group();
    if is_depthwise_channels(
        key.groups,
        key.in_channels,
        key.out_channels,
        key.out_channels,
        channels,
    ) {
        return None;
    }
    let edges = windows(&key.stride, &key.padding, &key.dilation)?;
    let out = calculate_conv_output_sizes(
        &key.kernel_size,
        &key.stride,
        &key.padding,
        &key.dilation,
        &key.shape,
    );
    let dtypes = elems(key.dtype, key.dtype, key.dtype);
    Some(CubeStagedConvTuneKey {
        operation: ConvolutionOperation::Forward,
        lhs: dtypes.lhs_global,
        rhs: dtypes.rhs_global,
        out: dtypes.acc_global,
        sum: dtypes.acc_register,
        batch_count: key.batch_size,
        group_count: key.groups,
        in_channel_count: channels,
        out_channel_count: key.out_channels / key.groups,
        spatial: (0..edges.len())
            .map(|dim| SpatialDim {
                gathered_cells: key.shape[dim],
                tap_count: key.kernel_size[dim],
                out_cells: out[dim],
                window: edges[dim],
            })
            .collect(),
        bias: match key.has_bias {
            true => ConvBias::PerChannel,
            false => ConvBias::Absent,
        },
        lhs_width_elems: key.lhs_width,
        rhs_width_elems: key.rhs_width,
    })
}

/// How a kernel other than the tile routine launches.
#[derive(Clone, Copy)]
pub(super) enum Kernel {
    Depthwise(DepthwiseStrategy),
    Im2col1x1,
    Im2col,
    Unit(UnitStrategy),
    Gemm(GemmKind, AcceleratedTileKind),
}

#[derive(Clone, Copy)]
pub(super) enum GemmKind {
    Sync,
    Async,
    Tma,
}

/// A kernel other than the tile routine, named as its cached winner is.
#[derive(Clone)]
pub(super) struct KernelCandidate {
    pub(super) name: &'static str,
    pub(super) kernel: Kernel,
    pub(super) hardware: Hardware,
}

/// Adds the tile settings and the other kernels to `autotune` as one group.
pub(super) fn register<const N: usize>(
    mut autotune: ConvCandidates<N>,
    predictor: &Predictor,
) -> ConvCandidates<N> {
    let hw = predictor.hardware().clone();
    let tiles = CubeStagedConvCandidate::list(&hw)
        .into_iter()
        .map(|candidate| TileCandidate {
            candidate,
            predictor: predictor.clone(),
        })
        .collect();
    let group = autotune.group("conv", GroupPriority::DEFAULT);
    autotune
        .identified(
            &group,
            tiles,
            ConvIdentity::new,
            |tile: &TileCandidate, call: ConvForwardCall<N>| tile.launch(call),
        )
        .prioritized(
            &group,
            kernels(&hw),
            |kernel: &KernelCandidate, call: ConvForwardCall<N>| kernel.launch(call),
        )
}

fn kernels(hw: &Hardware) -> Vec<KernelCandidate> {
    let named = |name, kernel| KernelCandidate {
        name,
        kernel,
        hardware: hw.clone(),
    };
    vec![
        // Several depthwise tilings, because which one wins swings with the window's depth and
        // the block's width in a way the shape does not predict.
        named(
            "conv_depthwise",
            Kernel::Depthwise(DepthwiseStrategy::Routine),
        ),
        named(
            "conv_depthwise_8x4_lined",
            Kernel::Depthwise(DEPTHWISE_8X4_LINED),
        ),
        named(
            "conv_depthwise_2x4_scalar",
            Kernel::Depthwise(DEPTHWISE_2X4_SCALAR),
        ),
        named(
            "conv_depthwise_8x2_lined",
            Kernel::Depthwise(DEPTHWISE_8X2_LINED),
        ),
        named(
            "conv_depthwise_4x2_scalar",
            Kernel::Depthwise(DEPTHWISE_4X2_SCALAR),
        ),
        named("conv_im2col_1x1", Kernel::Im2col1x1),
        named("conv_im2col_gather", Kernel::Im2col),
        // One forced register tiling per matmul regime a dense forward lands in: few output
        // channels (narrow N), a moderate or wide output (balanced/wide N), a long `C_in * taps`
        // reduction on a short map (deep K), and many output rows from a large spatial map (tall
        // M).
        named(
            "conv_unit_narrow",
            Kernel::Unit(UnitStrategy::Fixed(UnitTiling::NARROW)),
        ),
        named(
            "conv_unit_balanced",
            Kernel::Unit(UnitStrategy::Fixed(UnitTiling::BALANCED)),
        ),
        named(
            "conv_unit_wide",
            Kernel::Unit(UnitStrategy::Fixed(UnitTiling::WIDE)),
        ),
        named(
            "conv_unit_deep",
            Kernel::Unit(UnitStrategy::Fixed(UnitTiling::DEEP)),
        ),
        named(
            "conv_unit_tall",
            Kernel::Unit(UnitStrategy::Fixed(UnitTiling::TALL)),
        ),
        named(
            "simple_sync_cmma",
            Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Cmma),
        ),
        named(
            "simple_sync_mma",
            Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Mma),
        ),
        named(
            "simple_async_cmma",
            Kernel::Gemm(GemmKind::Async, AcceleratedTileKind::Cmma),
        ),
        named(
            "simple_async_mma",
            Kernel::Gemm(GemmKind::Async, AcceleratedTileKind::Mma),
        ),
        named(
            "simple_tma_cmma",
            Kernel::Gemm(GemmKind::Tma, AcceleratedTileKind::Cmma),
        ),
        named(
            "simple_tma_mma",
            Kernel::Gemm(GemmKind::Tma, AcceleratedTileKind::Mma),
        ),
    ]
}

impl Kernel {
    /// Whether the kernel can serve the convolution `key` states on `hw`; the real shapes can
    /// still refuse it at launch.
    pub(super) fn serves(&self, key: &ConvForwardKey, hw: &Hardware) -> bool {
        let rank = key.kernel_size.len();
        let ungrouped = key.groups == 1;
        let f32_filter = key.dtype == DType::F32 && key.taps() <= MOST_LOWERED_TAPS;
        match self {
            Kernel::Depthwise(_) => {
                rank == 2
                    && !key.has_bias
                    && key.is_depthwise()
                    && !skips_filter(&key.kernel_size)
                    && hw
                        .properties
                        .supports_type(dtype_to_storage_type(key.dtype))
            }
            Kernel::Im2col1x1 => ungrouped && key.is_pointwise(),
            Kernel::Im2col => ungrouped && f32_filter && key.taps() > 1,
            Kernel::Unit(_) => {
                ungrouped
                    && f32_filter
                    && (1..=3).contains(&rank)
                    && hw.properties.hardware.num_cpu_cores.is_none()
            }
            Kernel::Gemm(kind, tile) => {
                let tma = !matches!(kind, GemmKind::Tma)
                    || hw.properties.features.tma.contains(Tma::Base);
                ungrouped && tma && offers_tile(hw, *tile)
            }
        }
    }
}

fn offers_tile(hw: &Hardware, tile: AcceleratedTileKind) -> bool {
    let matmul = &hw.properties.features.matmul;
    match tile {
        AcceleratedTileKind::Cmma => matmul.cmma.iter().next().is_some(),
        AcceleratedTileKind::Mma => matmul.mma.iter().next().is_some(),
    }
}

impl KernelCandidate {
    fn launch<const N: usize>(&self, call: ConvForwardCall<N>) -> Result<CheckedOutput, String> {
        call.produce(|call| {
            let ConvForwardCall {
                input,
                weight,
                bias,
                options,
                out,
            } = call;
            match self.kernel {
                Kernel::Depthwise(strategy) => {
                    conv_depthwise::<N>(input, weight, bias, options, out, strategy)
                }
                Kernel::Im2col1x1 => conv_im2col_1x1::<N>(input, weight, bias, options, out),
                Kernel::Im2col => conv_im2col::<N>(input, weight, bias, options, out),
                Kernel::Unit(strategy) => {
                    conv_unit::<N>(input, weight, bias, options, out, strategy)
                }
                Kernel::Gemm(GemmKind::Sync, tile) => {
                    conv_gemm_simple_sync::<N>(input, weight, bias, options, out, tile)
                }
                Kernel::Gemm(GemmKind::Async, tile) => {
                    conv_gemm_simple_async::<N>(input, weight, bias, options, out, tile)
                }
                Kernel::Gemm(GemmKind::Tma, tile) => {
                    conv_gemm_simple_tma::<N>(input, weight, bias, options, out, tile)
                }
            }
            .map_err(|why: ConvSetupError| {
                format!("{} does not serve this problem: {why:?}", self.name)
            })
        })
    }
}

impl TuneCandidate for KernelCandidate {
    type Strategy = &'static str;
    type Key = ConvForwardKey;
    type Blueprint = ();

    fn strategy(&self) -> &&'static str {
        &self.name
    }

    /// Below every tile setting whose time is predicted, so that with nothing measured the tile
    /// routine goes first and a kernel is the fallback; last where the key refuses it.
    fn priority(&self, key: &ConvForwardKey) -> CandidatePriority {
        match self.kernel.serves(key, &self.hardware) {
            true => CandidatePriority::UNPREDICTED,
            false => CandidatePriority::LAST,
        }
    }
}
