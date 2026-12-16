//! Matmul execution facade over `cubek::matmul::Matmul`.

use crate::tune::GroupPriority;
use cubecl::CubeTuneId;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubek::matmul::{Matmul, MatmulStrategy};
use cubek::std::Hardware;
use cubek::std::tensor::PlainTensor;

/// Inputs to one matmul execution call.
#[derive(Clone)]
pub struct MatmulTuneCall {
    /// Device hardware capabilities.
    pub hw: Hardware,
    /// Compute client owning the operand buffers.
    pub client: Client,
    /// Autotuner device identity.
    pub tune_id: CubeTuneId,
    /// Left-hand operand tensor.
    pub lhs: PlainTensor,
    /// Right-hand operand tensor.
    pub rhs: PlainTensor,
    /// Output element type.
    pub out: ElemType,
    /// Output destination buffer handle.
    pub destination: TensorHandle,
}

/// Group priorities for matmul autotune races.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatmulAutotuneGroups {
    /// Priority for few-rows (decode) races.
    pub few_rows: GroupPriority,
    /// Priority for many-rows (prefill) races.
    pub many_rows: GroupPriority,
}

impl Default for MatmulAutotuneGroups {
    fn default() -> Self {
        Self {
            few_rows: GroupPriority::DEFAULT,
            many_rows: GroupPriority::DEFAULT,
        }
    }
}

/// Executes `call` through `cubek::matmul::Matmul`.
pub fn launch_tuned(call: MatmulTuneCall, _groups: MatmulAutotuneGroups) {
    Matmul::new(MatmulStrategy::Heuristic)
        .execute(
            &call.client,
            call.lhs,
            call.rhs,
            PlainTensor::from_handle(call.destination),
        )
        .unwrap_or_else(|why| panic!("cubek matmul failed: {why:?}"));
}
