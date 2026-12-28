//! Matmul over cubek's tile-DSL routines ([`cubek::matmul::kernels`]). Under autotune, this
//! crate's few-rows, many-rows, block-scaled, or few-rows-block-scaled autotune runs the race
//! [`MatmulRace::from_key`] chooses ([`MatmulAutotuneGroups`]); otherwise cubek's heuristic
//! executes directly.
//! A quantized input is read as stored by the routines listed for it or decoded first, and a scheme
//! none reads is dequantized here first.

use super::{MatmulAutotuneGroups, MatmulStrategy, MatmulTuneCall, launch_tuned};
use crate::{
    CubeTuneId,
    kernel::{quantization::dequantize, untile},
    ops::swap_dims,
    tensor::CubeTensor,
};
use burn_backend::DType;
use burn_backend::cubecl::dtype_to_storage_type;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::{Dimension, launch::Decline};
use cubek::matmul::{
    Matmul, MatmulStrategy as CubekMatmulStrategy,
    definition::MatmulSetupError,
    kernels::{
        MatmulKey, MatmulRace, MatmulReading, MatmulWorkspace, NO_FRAMEWORK_DEQUANTIZE,
        TensorDequantizer,
        tensor::{PlainTensor, StoredRead, StoredTensor},
    },
};
use cubek::microkernel::matmul::MatmulOperand;
use cubek::std::{
    Hardware,
    config::MatmulConfig,
    matmul_dimensions::{K, M, N},
};
use std::sync::Arc;

type Inputs = (CubeTensor, CubeTensor, CubeTensor);
type DequantizeFn = Arc<dyn Fn() -> PlainTensor + Send + Sync>;

/// Framework dequantizer holding optional Burn dequantize callbacks for `lhs` and `rhs`.
struct BurnDequantizer {
    lhs: Option<DequantizeFn>,
    rhs: Option<DequantizeFn>,
}

impl TensorDequantizer for BurnDequantizer {
    fn dequantize(
        &self,
        operand: MatmulOperand,
        _out_elem: ElemType,
    ) -> Result<PlainTensor, Decline> {
        let cb = match operand {
            MatmulOperand::Lhs => self.lhs.as_ref(),
            MatmulOperand::Rhs => self.rhs.as_ref(),
            MatmulOperand::Out => None,
        };
        match cb {
            Some(f) => Ok(f()),
            None => Err(NO_FRAMEWORK_DEQUANTIZE),
        }
    }
}

/// Writes `lhs · rhs` into `out`, under `strategy`.
///
/// # Errors
///
/// A product cubek refuses or no routine serves.
pub(crate) fn matmul_into(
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
    let (lhs, lhs_deq) = call_input(lhs, [M, K], out_dtype).map_err(invalid)?;
    let (rhs, rhs_deq) = call_input(rhs, [K, N], out_dtype).map_err(invalid)?;
    let out_elem = dtype_to_storage_type(out_dtype);
    let out_handle = handle_of(out);
    let dequantizer: Arc<dyn TensorDequantizer + Send + Sync> = Arc::new(BurnDequantizer {
        lhs: lhs_deq,
        rhs: rhs_deq,
    });

    match strategy {
        #[cfg(feature = "autotune")]
        MatmulStrategy::Autotune => {
            let call = MatmulTuneCall {
                hw: hw.clone(),
                client: client.clone(),
                tune_id,
                lhs,
                rhs,
                out: out_elem,
                destination: out_handle,
                dequantizer: dequantizer.clone(),
                workspace: None,
            };
            let key = call.key();
            if let Some(race) = MatmulRace::from_key(&hw, &key) {
                launch_tuned(race, call, MatmulAutotuneGroups::default());
                Ok(())
            } else {
                // One or both operands use a quantized scheme no tiled kernel streams directly:
                // dequantize them via Burn and run the float matmul through cubek's heuristic.
                let mut op = Matmul::new(CubekMatmulStrategy::Heuristic).with_reading(key.reading);
                if let Some(bytes) = Matmul::workspace_bytes(&hw, &key) {
                    op = op.with_workspace(MatmulWorkspace::allocate(&client, bytes));
                }
                op.execute_with_dequantizer(
                    &client,
                    call.lhs,
                    call.rhs,
                    PlainTensor::from_handle(call.destination),
                    dequantizer.as_ref(),
                )
                .map_err(invalid)
            }
        }
        MatmulStrategy::Cube => {
            let out_plain = PlainTensor::from_handle(out_handle);
            let reading = MatmulReading::from_config(
                MatmulConfig::get(),
                [&lhs, &rhs].map(|input| (input.kind(), input.logical_elem())),
            );
            let mut op = Matmul::new(CubekMatmulStrategy::Heuristic).with_reading(reading);
            let key = MatmulKey::from_metadata(
                out_elem,
                cubek::matmul::kernels::OperandMetadata {
                    meta: &lhs.logical_meta([M, K]),
                    kind: lhs.kind(),
                    elem: lhs.logical_elem(),
                    start_bytes: lhs.values().start_bytes(),
                },
                cubek::matmul::kernels::OperandMetadata {
                    meta: &rhs.logical_meta([K, N]),
                    kind: rhs.kind(),
                    elem: rhs.logical_elem(),
                    start_bytes: rhs.values().start_bytes(),
                },
                cubek::matmul::kernels::OperandLayout::Along(N),
                None,
                out_plain.start_bytes(),
                cubek::microkernel::matmul::MatmulDestination::Buffer,
                reading,
                false,
                None,
            );
            if let Some(bytes) = Matmul::workspace_bytes(&hw, &key) {
                op = op.with_workspace(MatmulWorkspace::allocate(&client, bytes));
            }
            op.execute_with_dequantizer(&client, lhs, rhs, out_plain, dequantizer.as_ref())
                .map_err(invalid)
        }
    }
}

/// Whether [`matmul_into`] can read `rhs` as it is stored: a metadata check a caller makes before it
/// spends any work on the product.
///
/// # Errors
///
/// A float operand stored in a way the routines cannot state.
pub(crate) fn accepts_rhs(rhs: &CubeTensor) -> Result<(), MatmulSetupError> {
    rhs.clone().stored([K, N]).map(drop).map_err(invalid)
}

/// What cubek answered, as the error burn's matmul reports.
fn invalid(why: impl std::fmt::Display + 'static) -> MatmulSetupError {
    MatmulSetupError::InvalidConfig(Box::new(why))
}

/// The product the routines run for `lhs · rhs` into `out`: itself, or, where it writes a single
/// column, its transpose `(rhsᵀ · lhsᵀ)ᵀ`, the same buffers viewed through swapped strides.
///
/// The routines cut the output's columns into blocks a cube or a unit covers, so a single column
/// leaves almost every lane of a block idle, and nothing reads the long lhs faster than its
/// rows; transposed, the product is one row against a long rhs, which the routines that hold
/// every row whole stream at the bus. The output of one column stays contiguous transposed; a
/// wider one would be written across its strides, so it runs as it is.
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

/// `tensor`, the input stated over `dimensions`, as stored, together with a Burn dequantize
/// callback when quantized. A quantized input the routines cannot state as stored is dequantized
/// here first; a float one stored in tiles no routine reads is laid back in rows.
///
/// # Errors
///
/// A float input stored in a way the routines cannot state.
fn call_input(
    tensor: CubeTensor,
    dimensions: [Dimension; 2],
    out: DType,
) -> Result<(StoredTensor, Option<DequantizeFn>), Decline> {
    let quantized = tensor.try_scheme().is_some();
    let framework_dequantize = quantized.then(|| {
        let packed = tensor.clone();
        Arc::new(move || dequantize(packed.clone(), out).plain()) as DequantizeFn
    });
    match tensor.clone().stored(dimensions) {
        // No routine reads tiles stored a column at a time, as a transposed weight's are: such
        // an input is read as rows.
        Ok(stored)
            if stored.read() == StoredRead::Float && stored.values().is_tiled_column_first() =>
        {
            Ok((StoredTensor::plain(untile(tensor).plain()), None))
        }
        Ok(stored) => Ok((stored, framework_dequantize)),
        Err(_) if quantized => Ok((StoredTensor::plain(dequantize(tensor, out).plain()), None)),
        Err(why) => Err(why),
    }
}

/// `tensor`'s buffer under its shape and strides, the output a plan writes into.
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

#[cfg(test)]
mod tests {
    use super::*;
    use burn_std::Metadata;
    use cubecl::ir::FloatKind;
    use cubecl::zspace::Tiling;
    use cubek::matmul::kernels::{MatmulReading, OperandKind, OperandLayout, OperandMetadata};
    use cubek::microkernel::matmul::MatmulDestination;
    use cubek::std::devices;

    /// Both autotunes compute a decode product alike, so only its routing shows the weight's
    /// logical shape reached cubek.
    #[test]
    fn a_decode_product_against_a_tiled_weight_goes_to_the_few_rows_autotune() {
        let input = Metadata::new([1, 256], [256, 1]);
        // `[256, 512]` in `[32, 64]` tiles.
        let weight = Metadata::new([8, 8, 32, 64], [16384, 2048, 64, 1])
            .with_tiling(Tiling::new(&[2, 2]).unwrap())
            .unwrap();
        let f16 = ElemType::Float(FloatKind::F16);
        let key = MatmulKey::from_metadata(
            f16,
            OperandMetadata {
                meta: &input,
                kind: OperandKind::Float,
                elem: f16,
                start_bytes: 0,
            },
            OperandMetadata {
                meta: &weight,
                kind: OperandKind::Float,
                elem: f16,
                start_bytes: 0,
            },
            OperandLayout::Along(N),
            None,
            0,
            MatmulDestination::Buffer,
            MatmulReading::AsStored,
            false,
            None,
        );
        assert_eq!(key.streamed_rows(), Some(1));
        assert_eq!(
            MatmulRace::from_key(&devices::h100(), &key),
            Some(MatmulRace::FewRows)
        );
    }
}
