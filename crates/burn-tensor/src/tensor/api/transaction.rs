use super::Tensor;
use crate::{ExecutionError, TensorData};
use alloc::vec::Vec;
use burn_backend::ops::TransactionPrimitive;
use burn_dispatch::Dispatch;

/// A transaction can [read](Self::register) multiple tensors at once with a single operation improving
/// compute utilization with optimized laziness.
///
/// # Examples
///
/// ```rust,ignore
///  let [output_data, loss_data, targets_data] = Transaction::default()
///    .register(output)
///    .register(loss)
///    .register(targets)
///    .execute()
///    .try_into()
///    .expect("Correct amount of tensor data");
/// ```
pub struct Transaction {
    opaque: transaction_opaque::Opaque,
}

burn_std::obfuscate!(
    type: TransactionPrimitive<Dispatch>,
    module: transaction_opaque,
    derives: [Send, Sync],
);

impl Default for Transaction {
    fn default() -> Self {
        Self::from_op(TransactionPrimitive::<Dispatch>::default())
    }
}

impl Transaction {
    /// Add a [tensor](Tensor) to the transaction to be read.
    pub fn register<const D: usize, K: crate::kind::Transaction>(
        mut self,
        tensor: Tensor<D, K>,
    ) -> Self {
        K::register_transaction(self.as_op_mut(), tensor.primitive);
        self
    }

    /// Executes the transaction synchronously and returns the [data](TensorData) in the same order
    /// in which they were [registered](Self::register).
    ///
    /// # Panics
    ///
    /// Panics if reading fails, if registered tensors belong to different backends, or if a
    /// quantized tensor was registered.
    pub fn execute(self) -> Vec<TensorData> {
        self.try_execute()
            .expect("Error while reading data: use `try_execute` to handle error at runtime")
    }

    /// Executes the transaction synchronously and returns the [data](TensorData) in the same
    /// order in which they were [registered](Self::register).
    ///
    /// # Errors
    ///
    /// Returns any [`ExecutionError`] that occurred on the device since the last synchronization.
    ///
    /// # Panics
    ///
    /// Panics if registered tensors belong to different backends or if a quantized tensor was
    /// registered.
    pub fn try_execute(self) -> Result<Vec<TensorData>, ExecutionError> {
        burn_std::future::block_on(self.execute_async())
    }

    /// Submits the transaction for asynchronous execution and returns a future resolving to the
    /// [data](TensorData).
    ///
    /// # Assumptions
    ///
    /// - Every registered tensor lives on the same backend and device.
    /// - No registered tensor is quantized.
    ///
    /// # Guarantees
    ///
    /// - The readback is submitted on this call before the returned future is polled, so tensors
    ///   are read as of this call and later work queued on the same stream does not affect the
    ///   result.
    /// - The returned [`TensorData`] values are in the same order in which their tensors were
    ///   [registered](Self::register).
    ///
    /// # Panics
    ///
    /// Panics if registered tensors belong to different backends or if a quantized tensor was
    /// registered.
    pub fn execute_async(
        self,
    ) -> impl Future<Output = Result<Vec<TensorData>, ExecutionError>> + Send {
        self.into_op().execute_async()
    }
}

impl Transaction {
    fn from_op(op: TransactionPrimitive<Dispatch>) -> Self {
        Self {
            opaque: transaction_opaque::Opaque::new(op),
        }
    }

    fn as_op_mut(&mut self) -> &mut TransactionPrimitive<Dispatch> {
        self.opaque.as_mut()
    }

    fn into_op(self) -> TransactionPrimitive<Dispatch> {
        self.opaque.into_inner()
    }
}
