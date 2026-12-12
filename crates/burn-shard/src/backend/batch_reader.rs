use burn_backend::{ExecutionError, TensorData, TensorPrimitive, ops::TransactionPrimitive};
use burn_ir::{HandleKind, IrBackend};
use burn_std::future::DynFut;

use super::tensor::ShardedTensor;
use crate::Sharding;

/// A quantized tensor deferred until [`BatchReader::read`], with its position in the batch's
/// output.
struct QuantizedRead<B: IrBackend> {
    pub position: usize,
    pub shards: ShardedTensor<B>,
    pub sharding: Sharding,
}

/// Reads a batch of sharded tensors assembled on one member, routing non-quantized tensors through
/// a single backend transaction so the read is submitted eagerly on the caller's stream.
pub struct BatchReader<'a, B: IrBackend> {
    device: &'a B::Device,
    transaction: TransactionPrimitive<B>,
    /// Arrival Usage: quantized tensors queued outside the transaction, in push order, paired with
    /// their position in the batch's output.
    quantized: Vec<QuantizedRead<B>>,
    len: usize,
}

impl<'a, B: IrBackend> BatchReader<'a, B> {
    pub fn new(device: &'a B::Device) -> Self {
        Self {
            device,
            transaction: TransactionPrimitive::default(),
            quantized: Vec::new(),
            len: 0,
        }
    }

    /// Adds `shards` (laid out as `sharding`) to the batch, assembling non-quantized tensors on
    /// this reader's member device and queuing quantized tensors for [`Self::read`].
    ///
    /// # Assumptions
    ///
    /// - `shards` is non-empty, `sharding` is valid for `shards`'s tensor kind, and any
    ///   [`Sharding::ReplicatedSplit`] groups divide `shards`.
    pub fn push(&mut self, shards: ShardedTensor<B>, sharding: Sharding) {
        if matches!(shards, ShardedTensor::Quantized(_)) {
            self.quantized.push(QuantizedRead {
                position: self.len,
                shards,
                sharding,
            });
        } else {
            self.register_whole(shards.whole_on(self.device, sharding));
        }
        self.len += 1;
    }

    /// # Guarantees
    ///
    /// - Submits the backend transaction for all non-quantized tensors and initiates quantized
    ///   reads outside the transaction before returning the future.
    /// - Yields each tensor's [`TensorData`] in the order it was pushed.
    pub fn read(self) -> DynFut<Result<Vec<TensorData>, ExecutionError>> {
        // Some backends' transactions cannot run without a tensor to find their device from.
        let transaction =
            (self.quantized.len() < self.len).then(|| self.transaction.execute_async());
        let quantized: Vec<_> = self
            .quantized
            .into_iter()
            .map(|read| {
                (
                    read.position,
                    read.shards.into_data(read.sharding, self.device),
                )
            })
            .collect();
        let len = self.len;
        Box::pin(async move {
            let mut data = match transaction {
                Some(read) => read.await?,
                None => Vec::with_capacity(len),
            };
            for (position, read) in quantized {
                data.insert(position, read.await?);
            }
            Ok(data)
        })
    }
}

impl<B: IrBackend> BatchReader<'_, B> {
    fn register_whole(&mut self, whole: HandleKind<B>) {
        match whole {
            HandleKind::Float(tensor) => self
                .transaction
                .register_float(TensorPrimitive::Float(tensor)),
            HandleKind::Int(tensor) => self.transaction.register_int(tensor),
            HandleKind::Bool(tensor) => self.transaction.register_bool(tensor),
            HandleKind::Quantized(_) => {
                unreachable!("quantized tensors are read outside the transaction")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use burn_backend::ops::{BoolTensorOps, DimSplit, FloatTensorOps, IntTensorOps, QTensorOps};
    use burn_backend::quantization::{QuantScheme, QuantStore, QuantValue};
    use burn_flex::{Flex, FlexDevice};
    use burn_std::future::block_on;

    use super::*;

    fn replicated_float(values: Vec<f32>, shape: [usize; 1]) -> (ShardedTensor<Flex>, TensorData) {
        let data = TensorData::new(values, shape);
        let shards = ShardedTensor::Float(vec![
            Flex::float_from_data(data.clone(), &FlexDevice),
            Flex::float_from_data(data.clone(), &FlexDevice),
        ]);
        (shards, data)
    }

    fn split_quantized(values: Vec<i8>, shape: [usize; 2]) -> (ShardedTensor<Flex>, TensorData) {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);
        let data = TensorData::quantized(values, shape, scheme, &[1.0], None);
        let split = DimSplit {
            dim: 0,
            len: shape[0],
            members: 2,
        };
        let shards = split
            .data_chunks(&data)
            .map(|chunk| Flex::q_from_data(chunk, &FlexDevice))
            .collect();
        (ShardedTensor::Quantized(shards), data)
    }

    #[test]
    fn empty_batch_returns_empty() {
        let results = block_on(BatchReader::<Flex>::new(&FlexDevice).read()).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn quantized_only_batch_skips_transaction() {
        let (q_shards, q_data) = split_quantized(vec![1, -2, 3, -4], [2, 2]);
        let mut reader = BatchReader::<Flex>::new(&FlexDevice);
        reader.push(q_shards, Sharding::Split { dim: 0 });

        let results = block_on(reader.read()).unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0], q_data);
    }

    #[test]
    fn mixed_batch_preserves_interleaved_order() {
        let (float_shards, float_data) = replicated_float(vec![1.5, -2.5], [2]);
        let (q0_shards, q0_data) = split_quantized(vec![1, 2, 3, 4], [2, 2]);
        let int_data = TensorData::new(vec![7i32, 11], [2]);
        let int_shards = ShardedTensor::Int(vec![
            Flex::int_from_data(int_data.clone(), &FlexDevice),
            Flex::int_from_data(int_data.clone(), &FlexDevice),
        ]);
        let (q1_shards, q1_data) = split_quantized(vec![-5, 6, -7, 8], [2, 2]);
        let bool_data = TensorData::new(vec![true, false], [2]);
        let bool_shards = ShardedTensor::Bool(vec![
            Flex::bool_from_data(bool_data.clone(), &FlexDevice),
            Flex::bool_from_data(bool_data.clone(), &FlexDevice),
        ]);

        let mut reader = BatchReader::<Flex>::new(&FlexDevice);
        reader.push(float_shards, Sharding::Replicated);
        reader.push(q0_shards, Sharding::Split { dim: 0 });
        reader.push(int_shards, Sharding::Replicated);
        reader.push(q1_shards, Sharding::Split { dim: 0 });
        reader.push(bool_shards, Sharding::Replicated);

        let results = block_on(reader.read()).unwrap();

        assert_eq!(results.len(), 5);
        results[0].assert_eq(&float_data, true);
        assert_eq!(results[1], q0_data);
        results[2].assert_eq(&int_data, true);
        assert_eq!(results[3], q1_data);
        results[4].assert_eq(&bool_data, true);
    }

    #[test]
    fn quantized_join_error_propagates() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);
        let shard0 = TensorData::quantized(vec![1i8, 2], [1, 2], scheme, &[1.0], None);
        let shard1 = TensorData::quantized(vec![3i8, 4], [1, 2], scheme, &[2.0], None);
        let mismatched = ShardedTensor::Quantized(vec![
            Flex::q_from_data(shard0, &FlexDevice),
            Flex::q_from_data(shard1, &FlexDevice),
        ]);
        let (float_shards, _) = replicated_float(vec![1.0, 2.0], [2]);

        let mut reader = BatchReader::<Flex>::new(&FlexDevice);
        reader.push(float_shards, Sharding::Replicated);
        reader.push(mismatched, Sharding::Split { dim: 0 });

        assert!(block_on(reader.read()).is_err());
    }
}
