use crate::StateMappable;
use burn_core::tensor::{FloatDType, Tensor, quantization::QuantScheme};

/// Encodes one floating-point optimizer statistic between updates.
///
/// The codec receives the tensor in the optimizer's compute dtype. Its record owns all
/// per-parameter decoding data, such as block scales. Encoded leaves may have other shapes,
/// ranks, and dtypes. Decoding must recover the original logical shape on the same device.
/// Use a [`FloatDType`] or a native [`QuantScheme`], or implement this trait for a custom format.
/// [`crate::AdamMomentStorage`] accepts one codec per moment.
pub trait StatisticCodec: Clone + Send + Sync + 'static {
    /// Checkpoint representation of a statistic of rank `D`. Derive [`crate::RecordState`]
    /// and [`StateMappable`] on a custom record to restore and migrate its tensor leaves.
    type Encoded<const D: usize>: StateMappable;

    /// Encode the newly updated statistic on its device.
    fn encode<const D: usize>(&self, tensor: Tensor<D>) -> Self::Encoded<D>;

    /// Decode the stored statistic directly into the requested compute dtype.
    fn decode<const D: usize>(&self, stored: Self::Encoded<D>, compute: FloatDType) -> Tensor<D>;
}

impl StatisticCodec for FloatDType {
    type Encoded<const D: usize> = Tensor<D>;

    fn encode<const D: usize>(&self, tensor: Tensor<D>) -> Tensor<D> {
        tensor.cast(*self)
    }

    fn decode<const D: usize>(&self, stored: Tensor<D>, compute: FloatDType) -> Tensor<D> {
        stored.cast(compute)
    }
}

/// Dynamically quantize nonempty statistics on the update device. The device and the
/// statistic's shape must support the selected scheme. Empty tensors have no range to
/// calibrate and retain their compute dtype.
impl StatisticCodec for QuantScheme {
    type Encoded<const D: usize> = Tensor<D>;

    fn encode<const D: usize>(&self, tensor: Tensor<D>) -> Tensor<D> {
        if tensor.shape().num_elements() == 0 {
            return tensor;
        }
        tensor.quantize_dynamic(self)
    }

    fn decode<const D: usize>(&self, stored: Tensor<D>, compute: FloatDType) -> Tensor<D> {
        stored.cast(compute)
    }
}
