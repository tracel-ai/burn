//! Matmul over `cubek::matmul::Matmul` (`cubek-compose`).

use super::{MatmulAutotuneGroups, MatmulStrategy, MatmulTuneCall, launch_tuned};
use crate::{
    CubeTuneId,
    kernel::{quantization::dequantize, untile},
    ops::swap_dims,
    tensor::CubeTensor,
};
use burn_backend::DType;
use burn_backend::cubecl::dtype_to_storage_type;
use cubecl::std::tensor::TensorHandle;
use cubek::matmul::{
    Matmul, MatmulStrategy as CubekMatmulStrategy, definition::MatmulSetupError,
};
use cubek::std::Hardware;
use cubek::std::tensor::PlainTensor;

type Inputs = (CubeTensor, CubeTensor, CubeTensor);

/// Writes `lhs · rhs` into `out`, under `strategy`.
///
/// # Errors
///
/// A product cubek refuses or cannot plan.
pub(crate) fn launch(
    lhs: CubeTensor,
    rhs: CubeTensor,
    out: CubeTensor,
    out_dtype: DType,
    strategy: MatmulStrategy,
) -> Result<(), MatmulSetupError> {
    if lhs.meta.shape().iter().any(|&d| d == 0) || rhs.meta.shape().iter().any(|&d| d == 0) {
        return Ok(());
    }

    let (lhs, rhs, out) = run_as((lhs, rhs, out));
    let hw = Hardware::from_client(&lhs.client);
    let (client, tune_id) = (
        lhs.client.clone(),
        CubeTuneId::new(&lhs.client, &lhs.device),
    );
    let lhs = prepare_input(lhs, out_dtype);
    let rhs = prepare_input(rhs, out_dtype);
    let out_elem = dtype_to_storage_type(out_dtype);
    let out_handle = handle_of(out);

    match strategy {
        #[cfg(feature = "autotune")]
        MatmulStrategy::Autotune => {
            let call = MatmulTuneCall {
                hw,
                client,
                tune_id,
                lhs,
                rhs,
                out: out_elem,
                destination: out_handle,
            };
            launch_tuned(call, MatmulAutotuneGroups::default());
            Ok(())
        }
        MatmulStrategy::Cube => Matmul::new(CubekMatmulStrategy::Heuristic)
            .execute(&client, lhs, rhs, PlainTensor::from_handle(out_handle))
            .map_err(invalid),
    }
}

fn invalid(why: impl std::fmt::Display + 'static) -> MatmulSetupError {
    MatmulSetupError::InvalidConfig(Box::new(why))
}

fn run_as((lhs, rhs, out): Inputs) -> Inputs {
    let rank = out.meta.num_dims();
    let (rows, columns) = (out.meta.shape()[rank - 2], out.meta.shape()[rank - 1]);
    if columns != 1 || rows == 1 {
        return (lhs, rhs, out);
    }
    let transposed = |tensor: CubeTensor| {
        let rank = tensor.meta.num_dims();
        swap_dims(tensor, rank - 2, rank - 1)
    };
    (transposed(rhs), transposed(lhs), transposed(out))
}

fn prepare_input(tensor: CubeTensor, out: DType) -> PlainTensor {
    let tensor = if tensor.try_scheme().is_some() {
        dequantize(tensor, out)
    } else if tensor.meta.is_tiled() {
        untile(tensor)
    } else {
        tensor
    };
    tensor.plain()
}

fn handle_of(tensor: CubeTensor) -> TensorHandle {
    let shape = tensor.meta.shape().clone();
    let strides = tensor.meta.strides().clone();
    TensorHandle::new(
        tensor.handle,
        shape,
        strides,
        dtype_to_storage_type(tensor.dtype),
    )
}
