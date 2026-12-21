use burn_backend::{DType, cubecl::dtype_to_storage_type, ops::ConvOptions};
use cubek::{
    convolution::{
        AcceleratedTileKind, ConvolutionArgs,
        backward_weight::split::{AcceleratedSplitStrategy, PartialColumnOrder},
        components::ConvSetupError,
    },
    matmul::definition::{MatmulElems, MatmulGlobalElems},
    std::InputBinding,
};

use crate::{kernel::conv::features_support_elements, tensor::CubeTensor};

/// Computes weights `[out_channels, ...kernel, in_channels]` from NHWC tensors of rank `N + 2`
/// into `weight_grad`. CubeK splits the contraction and combines F32 partial sums before casting
/// to the output dtype. It declines before launching where the device has no matrix instruction
/// for the dtypes.
pub(crate) fn wgrad_split_implicit<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
    column_order: PartialColumnOrder,
) -> Result<(), ConvSetupError> {
    if options.groups != 1 {
        return Err(ConvSetupError::Groups(options.groups));
    }
    if ![input.dtype, out_grad.dtype]
        .into_iter()
        .all(|dtype| matches!(dtype, DType::F16 | DType::BF16 | DType::F32))
    {
        return Err(ConvSetupError::Unknown);
    }

    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype_to_storage_type(out_grad.dtype),
        rhs: dtype_to_storage_type(input.dtype),
        out: dtype_to_storage_type(weight_grad.dtype),
    });
    let client = input.client.clone();
    if !features_support_elements(&client.properties().features, &dtypes) {
        return Err(ConvSetupError::Unknown);
    }
    let input_dtype = input.dtype;
    let out_grad_dtype = out_grad.dtype;
    cubek::convolution::backward_weight::split::launch_accelerated::<N>(
        &client,
        InputBinding::new(input.binding(), dtype_to_storage_type(input_dtype)),
        InputBinding::new(out_grad.binding(), dtype_to_storage_type(out_grad_dtype)),
        weight_grad.binding(),
        ConvolutionArgs {
            stride: options.stride,
            padding: options.padding_begin(),
            dilation: options.dilation,
        },
        AcceleratedSplitStrategy {
            tile_kind: AcceleratedTileKind::Mma,
            column_order,
        },
        dtypes,
    )
}
