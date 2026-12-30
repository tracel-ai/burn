use burn_backend::{DType, cubecl::dtype_to_storage_type, ops::ConvOptions};
use cubek::{
    convolution::{
        AcceleratedTileKind, ConvolutionArgs,
        backward_weight::split::{AcceleratedSplitStrategy, PartialColumnOrder},
        components::ConvSetupError,
    },
    matmul::{
        definition::{MatmulElems, MatmulGlobalElems},
        kernels::MatmulReading,
    },
    std::InputBinding,
};

use crate::{
    kernel::conv::{elems, features_support_elements},
    tensor::CubeTensor,
};
use cubecl::{
    features::Features,
    ir::{ElemType, FloatKind},
};

/// The weight gradient with cubek's split contraction: F32 partial sums combined before the cast to
/// the output dtype. Declines before launching where the device lacks the matrix instruction.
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
    if !split_supports(&client.properties().features, input.dtype) {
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

/// Whether `features` offer the matrix instruction the split reads `dtype` through: an f32 one
/// where it reads f32 or tf32 as stored, and the dtype's own otherwise.
pub(crate) fn split_supports(features: &Features, dtype: DType) -> bool {
    match dtype {
        DType::F32 => features.matmul.mma.iter().any(|config| {
            matches!(
                config.a_type,
                ElemType::Float(FloatKind::F32 | FloatKind::TF32)
            )
        }),
        _ => {
            let dtypes = elems(dtype, dtype, dtype);
            features.matmul.mma.iter().next().is_some()
                && features_support_elements(features, &dtypes, MatmulReading::AsStored)
        }
    }
}
