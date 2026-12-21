//! The forward convolution's one autotune race: the tile settings and the other forward kernels
//! compete for a key, every candidate writing into the output the caller allocated once.
//!
//! A candidate refuses from the key where it can and is then placed last. A refusal that needs the
//! real shapes comes back as an error before the candidate allocates anything, and cubecl runs the
//! next candidate on a spare of the call. `conv_direct` serves every convolution, so it is the
//! floor.

use burn_backend::{
    DType,
    cubecl::dtype_to_storage_type,
    ops::{ConvOptions, conv::calculate_conv_output_sizes},
};
use cubecl::{
    tile::layout::ElemAlignment,
    tune::{LocalTuner, local_tuner},
};
use cubek::convolution::{
    AcceleratedTileKind, DepthwiseStrategy, DepthwiseTiling, UnitStrategy, UnitTiling,
    components::{ConvSetupError, ConvolutionOperation},
    kernels::tiled::{
        ConvBias, CubeStagedConvCandidate, CubeStagedConvPrepared, CubeStagedConvSettings,
        CubeStagedConvTuneKey, SpatialDim,
    },
};
use cubek::std::Hardware;

use crate::{
    CubeTuneId,
    kernel::conv::{
        ConvForwardKey, conv_direct, conv_im2col, conv_im2col_1x1,
        forward::depthwise::{conv_depthwise, skips_filter},
        forward::implicit_gemm::*,
        tile::{conv_tile, elems, is_depthwise_channels, windows},
        unit::conv_unit,
    },
    tensor::CubeTensor,
    tune::{
        Arithmetic, Autotune, CandidateIdentity, CandidatePriority, GroupPriority, Identity,
        Predictor, TuneCandidate,
    },
};

/// The tilings the depthwise routine is offered under, beside the one it picks for itself.
///
/// Chosen greedily against a sweep of the whole grid over EfficientNet-B4's depthwise layers:
/// these four are what closes the gap between the routine's own rule (16.6 ms of depthwise
/// convolution at batch 4) and picking the best tiling per shape (15.7 ms). Adding more moves it
/// by under 1%, and every one of them costs a dense convolution a setup call that declines.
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

/// The most taps of an F32 filter the unit and im2col lowerings take.
const MOST_LOWERED_TAPS: usize = 49;

/// The widest width a key tells apart is two to this power, as the tile path's key does.
const MOST_WIDTH_POWER: u32 = 5;

/// What one forward race call hands every candidate: the operands and the dense output they all
/// write.
#[derive(Clone)]
pub(crate) struct ConvForwardCall<const N: usize> {
    pub input: CubeTensor,
    pub weight: CubeTensor,
    pub bias: Option<CubeTensor>,
    pub options: ConvOptions<N>,
    pub out: CubeTensor,
}

/// What a candidate of the race is identified by: a tile setting, or any other kernel by name.
type ConvIdentity = CandidateIdentity<CubeStagedConvSettings>;

static TUNER: LocalTuner<ConvForwardKey, CubeTuneId> = local_tuner!("conv-forward");

/// Writes the convolution `call` states into `call.out` through its fastest candidate, measuring
/// first where no winner is settled for its key.
pub(crate) fn conv_race<const N: usize>(call: ConvForwardCall<N>) {
    let client = call.input.client.clone();
    let tune_id = CubeTuneId::new(&client, &call.input.device);
    let predictor = Predictor::on_device(&client);
    let tunables = TUNER.init(&tune_id, move || candidates::<N>(predictor.clone()));
    TUNER.execute(&tune_id, &client, tunables, call);
}

fn candidates<const N: usize>(
    predictor: Predictor,
) -> cubecl::tune::TunableSet<ConvForwardKey, ConvForwardCall<N>, (), ConvIdentity> {
    let hw = predictor.hardware().clone();
    let tiles = CubeStagedConvCandidate::list(&hw)
        .into_iter()
        .map(|candidate| TileCandidate {
            candidate,
            predictor: predictor.clone(),
        })
        .collect();
    let mut autotune = Autotune::new(create_key::<N>);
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
        .floor(ConvIdentity::named(
            "conv_direct_floor",
            |call: ConvForwardCall<N>| launch_direct(call),
        ))
        .finish()
}

fn launch_direct<const N: usize>(call: ConvForwardCall<N>) -> Result<(), String> {
    let ConvForwardCall {
        input,
        weight,
        bias,
        options,
        out,
    } = call;
    conv_direct::<N>(input, weight, bias, options, out).map_err(|why| format!("{why:?}"))
}

/// One setting of the tile routine, placed by its estimate for the key.
#[derive(Clone)]
struct TileCandidate {
    candidate: CubeStagedConvCandidate,
    predictor: Predictor,
}

impl TileCandidate {
    fn launch<const N: usize>(&self, call: ConvForwardCall<N>) -> Result<(), String> {
        let ConvForwardCall {
            input,
            weight,
            bias,
            options,
            out,
        } = call;
        conv_tile::<N>(
            &self.candidate,
            &input,
            &weight,
            bias.as_ref(),
            &options,
            &out,
        )
        .map_err(|why| format!("{} does not serve this problem: {why:?}", self.strategy()))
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
fn staged_key(key: &ConvForwardKey) -> Option<CubeStagedConvTuneKey> {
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
    let windows = windows(&key.stride, &key.padding, &key.dilation)?;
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
        spatial: (0..windows.len())
            .map(|dim| SpatialDim {
                gathered_cells: key.shape[dim],
                tap_count: key.kernel_size[dim],
                out_cells: out[dim],
                window: windows[dim],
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
enum Kernel {
    Direct,
    Depthwise(DepthwiseStrategy),
    Im2col1x1,
    Im2col,
    Unit(UnitStrategy),
    Gemm(GemmKind, AcceleratedTileKind),
}

#[derive(Clone, Copy)]
enum GemmKind {
    Sync,
    Async,
    Tma,
}

/// A kernel other than the tile routine, named as its cached winner is.
#[derive(Clone)]
struct KernelCandidate {
    name: &'static str,
    kernel: Kernel,
    hardware: Hardware,
}

fn kernels(hw: &Hardware) -> Vec<KernelCandidate> {
    let named = |name, kernel| KernelCandidate {
        name,
        kernel,
        hardware: hw.clone(),
    };
    vec![
        named("conv_direct", Kernel::Direct),
        // A depthwise tiling declines anything that is not one filter per channel. Several
        // tilings rather than one because they are not close: over EfficientNet-B4's depthwise
        // layers the best tile per shape beats the best single tile by 8%, and which one wins
        // swings with the window's depth and the block's width in a way the shape does not
        // predict.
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
    fn serves(&self, key: &ConvForwardKey, hw: &Hardware) -> bool {
        let rank = key.kernel_size.len();
        let ungrouped = key.groups == 1;
        let f32_filter = key.dtype == DType::F32 && key.taps() <= MOST_LOWERED_TAPS;
        match self {
            Kernel::Direct => true,
            Kernel::Depthwise(_) => {
                rank == 2 && !key.has_bias && key.is_depthwise() && !skips_filter(&key.kernel_size)
            }
            Kernel::Im2col1x1 => ungrouped && key.is_pointwise(),
            Kernel::Im2col => ungrouped && f32_filter && key.taps() > 1,
            Kernel::Unit(_) => {
                ungrouped
                    && f32_filter
                    && (1..=3).contains(&rank)
                    && hw.properties.hardware.num_cpu_cores.is_none()
            }
            Kernel::Gemm(_, tile) => ungrouped && offers_tile(hw, *tile),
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
    fn launch<const N: usize>(&self, call: ConvForwardCall<N>) -> Result<(), String> {
        let ConvForwardCall {
            input,
            weight,
            bias,
            options,
            out,
        } = call;
        match self.kernel {
            Kernel::Direct => conv_direct::<N>(input, weight, bias, options, out),
            Kernel::Depthwise(strategy) => {
                conv_depthwise::<N>(input, weight, bias, options, out, strategy)
            }
            Kernel::Im2col1x1 => conv_im2col_1x1::<N>(input, weight, bias, options, out),
            Kernel::Im2col => conv_im2col::<N>(input, weight, bias, options, out),
            Kernel::Unit(strategy) => conv_unit::<N>(input, weight, bias, options, out, strategy),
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
    }
}

impl TuneCandidate for KernelCandidate {
    type Strategy = &'static str;
    type Key = ConvForwardKey;
    type Blueprint = ();

    fn strategy(&self) -> &&'static str {
        &self.name
    }

    fn priority(&self, key: &ConvForwardKey) -> CandidatePriority {
        match self.kernel.serves(key, &self.hardware) {
            true => CandidatePriority::FIRST,
            false => CandidatePriority::LAST,
        }
    }
}

fn create_key<const N: usize>(call: &ConvForwardCall<N>) -> ConvForwardKey {
    let ConvForwardCall {
        input,
        weight,
        bias,
        options,
        ..
    } = call;
    let dtype = input.dtype;
    let rank = input.meta.shape().num_dims();
    let dim_c = rank - 1;

    let batch_size = input.meta.shape()[0];
    let in_channels = input.meta.shape()[dim_c];
    let out_channels = weight.meta.shape()[0];

    let kernel_size = weight.meta.shape()[1..dim_c].to_vec();
    let in_shape = input.meta.shape()[1..dim_c].to_vec();

    let ConvOptions {
        stride,
        padding,
        dilation,
        groups,
    } = options.clone();

    let lhs_stride_align = if input.meta.strides()[dim_c] == 1 {
        stride_align(input.meta.strides(), dtype_to_storage_type(input.dtype))
    } else {
        0
    };
    let lhs_shape_align = pow2_factor(in_channels).min(lhs_stride_align);
    let rhs_stride_align = if weight.meta.strides()[dim_c] == 1 {
        stride_align(weight.meta.strides(), dtype_to_storage_type(weight.dtype))
    } else {
        0
    };
    let rhs_shape_align = pow2_factor(in_channels).min(rhs_stride_align);

    ConvForwardKey::new(
        kernel_size,
        stride.to_vec(),
        padding.to_vec(),
        dilation.to_vec(),
        groups,
        in_channels,
        out_channels,
        in_shape,
        batch_size,
        bias.is_some(),
        dtype,
        lhs_shape_align,
        lhs_stride_align,
        rhs_shape_align,
        rhs_stride_align,
        read_width(input, groups),
        read_width(weight, 1),
    )
}

/// How wide the tile path can read `tensor` along its channels, which it splits into `groups`,
/// from the strides and start it has.
fn read_width(tensor: &CubeTensor, groups: usize) -> usize {
    let shape = tensor.meta.shape();
    let strides = tensor.meta.strides();
    let dim_c = shape.num_dims() - 1;
    let (channels, channel_stride) = (shape[dim_c], strides[dim_c]);
    let mut dims = shape.iter().copied().collect::<Vec<_>>();
    let mut steps = strides.iter().copied().collect::<Vec<_>>();
    if groups > 1 {
        let per_group = channels / groups;
        dims[dim_c] = per_group;
        dims.insert(dim_c, groups);
        steps.insert(dim_c, per_group * channel_stride);
    }
    let alignment = ElemAlignment::new(&dims, &steps);
    let start =
        ElemAlignment::at_start(tensor.handle.offset_start.unwrap_or(0), tensor.dtype.size());
    (0..=MOST_WIDTH_POWER)
        .map(|power| 1usize << power)
        .take_while(|&width| alignment.admits(width) && start.admits(width))
        .last()
        .unwrap_or(1)
}

/// Maximum factor relevant for strides. Currently set to 2^10 because that's 128-byte swizzle's
/// repeat number, so it's the largest align that can have performance impacts.
const MAX_STRIDE_FACTOR: u32 = 10;

/// Defines the non-contiguous stride alignment in terms of powers of two
fn stride_align(strides: &[usize], elem: cubecl::ir::ElemType) -> u8 {
    let max = MAX_STRIDE_FACTOR;
    let dim_c = strides.len() - 1;
    let factor = strides[..dim_c]
        .iter()
        .map(|it| (*it * elem.size_bits()) / 8)
        .map(|it| it.trailing_zeros())
        .min()
        .unwrap_or(max);
    factor.min(max) as u8
}

/// Defines the potential vectorization.
fn pow2_factor(axis: usize) -> u8 {
    axis.trailing_zeros().min(4) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek::std::devices;

    fn key(groups: usize, channels: usize, kernel: usize) -> ConvForwardKey {
        ConvForwardKey {
            kernel_size: vec![kernel; 2],
            stride: vec![1; 2],
            padding: vec![(1, 1); 2],
            dilation: vec![1; 2],
            groups,
            in_channels: channels,
            out_channels: channels,
            shape: vec![17, 17],
            batch_size: 4,
            has_bias: false,
            dtype: DType::F32,
            lhs_shape_align: 4,
            lhs_stride_align: 4,
            rhs_shape_align: 4,
            rhs_stride_align: 4,
            lhs_width: 4,
            rhs_width: 4,
        }
    }

    #[test]
    fn a_dense_key_states_the_tile_problem_with_its_exact_extents() {
        let staged = staged_key(&key(1, 64, 3)).expect("a dense convolution is staged");
        assert_eq!(staged.in_channel_count, 64);
        assert_eq!(staged.spatial[0].gathered_cells, 17);
        assert_eq!(staged.spatial[0].out_cells, 17);
    }

    #[test]
    fn a_depthwise_key_is_not_staged() {
        assert!(staged_key(&key(64, 64, 3)).is_none());
    }

    #[test]
    fn only_a_pointwise_ungrouped_key_is_served_by_the_pointwise_matmul() {
        let hw = devices::h100();
        let mut pointwise = key(1, 64, 1);
        pointwise.padding = vec![(0, 0); 2];
        pointwise.stride = vec![2; 2];
        assert!(Kernel::Im2col1x1.serves(&pointwise, &hw));
        assert!(!Kernel::Im2col1x1.serves(&key(1, 64, 3), &hw));
        pointwise.groups = 2;
        assert!(!Kernel::Im2col1x1.serves(&pointwise, &hw));
    }

    #[test]
    fn a_biased_key_is_refused_by_the_depthwise_kernels() {
        let hw = devices::h100();
        let mut depthwise = key(64, 64, 3);
        let kernel = Kernel::Depthwise(DepthwiseStrategy::Routine);
        assert!(kernel.serves(&depthwise, &hw));
        depthwise.has_bias = true;
        assert!(!kernel.serves(&depthwise, &hw));
    }
}
