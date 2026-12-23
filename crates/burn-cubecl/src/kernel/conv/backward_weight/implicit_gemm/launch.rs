use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::ConvOptions;
use cubek::{
    convolution::{
        AcceleratedTileKind, ConvAlgorithm, ConvolutionArgs, ConvolutionInputs, Strategy,
        components::ConvSetupError, launch_ref,
    },
    matmul::definition::{MatmulElems, MatmulGlobalElems},
    std::InputBinding,
};

use crate::tensor::CubeTensor;

pub(crate) fn wgrad_gemm_simple_sync<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
    tile_kind: AcceleratedTileKind,
) -> Result<(), ConvSetupError> {
    let algorithm = match tile_kind {
        AcceleratedTileKind::Cmma => ConvAlgorithm::SimpleSyncCyclic,
        AcceleratedTileKind::Mma => ConvAlgorithm::SimpleSyncStrided,
    };
    launch_backwards_weight::<N>(
        &Strategy::Inferred {
            algorithm,
            tile_kind,
        },
        input,
        out_grad,
        weight_grad,
        options,
    )
}

pub(crate) fn wgrad_gemm_simple_async<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
    tile_kind: AcceleratedTileKind,
) -> Result<(), ConvSetupError> {
    let algorithm = match tile_kind {
        AcceleratedTileKind::Cmma => ConvAlgorithm::SimpleAsyncCyclic,
        AcceleratedTileKind::Mma => ConvAlgorithm::SimpleAsyncStrided,
    };
    launch_backwards_weight::<N>(
        &Strategy::Inferred {
            algorithm,
            tile_kind,
        },
        input,
        out_grad,
        weight_grad,
        options,
    )
}

pub(crate) fn wgrad_gemm_simple_tma<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
    tile_kind: AcceleratedTileKind,
) -> Result<(), ConvSetupError> {
    launch_backwards_weight::<N>(
        &Strategy::Inferred {
            algorithm: ConvAlgorithm::SimpleAsyncTma,
            tile_kind,
        },
        input,
        out_grad,
        weight_grad,
        options,
    )
}

/// Perform a convolution backwards weight pass using the implicit GEMM (im2col) algorithm, using
/// cubecl tiling matmul components.
///
/// * `input` - The input feature map
/// * `out_grad` - The output gradients
/// * `weight_grad` - The dense weight gradient the result is written into
/// * `options` - The options to use for the convolution
pub(crate) fn launch_backwards_weight<const N: usize>(
    strategy: &Strategy,
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    if options.groups != 1 {
        return Err(ConvSetupError::Groups(options.groups));
    }

    let out_dtype = weight_grad.dtype;

    let client = input.client.clone();
    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype_to_storage_type(input.dtype),
        rhs: dtype_to_storage_type(out_grad.dtype),
        out: dtype_to_storage_type(out_dtype),
    });
    let input_dtype = input.dtype;
    let out_grad_dtype = out_grad.dtype;
    let input = InputBinding::new(input.binding(), dtype_to_storage_type(input_dtype));
    let out_grad = InputBinding::new(out_grad.binding(), dtype_to_storage_type(out_grad_dtype));

    launch_ref::<N>(
        strategy,
        &client,
        ConvolutionInputs::BackwardWeight {
            input,
            out_grad,
            weight_grad: weight_grad.binding(),
        },
        ConvolutionArgs {
            stride: options.stride,
            padding: options.padding_begin(),
            dilation: options.dilation,
        },
        dtypes,
    )?;

    Ok(())
}
