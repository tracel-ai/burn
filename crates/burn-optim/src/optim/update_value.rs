use burn_core::tensor::Tensor;

// A concrete operand keeps the eager and recorded update in one implementation.
// Recording only borrows singleton tensors already cast to the parameter dtype.
pub(super) enum UpdateValue<'a, const D: usize> {
    Scalar(&'a f64),
    #[cfg(all(feature = "std", feature = "capture"))]
    Input(&'a Tensor<D>),
}

impl<const D: usize> UpdateValue<'_, D> {
    pub(super) fn multiply(self, tensor: Tensor<D>) -> Tensor<D> {
        match self {
            Self::Scalar(value) => tensor.mul_scalar(*value),
            #[cfg(all(feature = "std", feature = "capture"))]
            Self::Input(value) => tensor * value.clone(),
        }
    }

    pub(super) fn add_to(self, tensor: Tensor<D>) -> Tensor<D> {
        match self {
            Self::Scalar(value) => tensor.add_scalar(*value),
            #[cfg(all(feature = "std", feature = "capture"))]
            Self::Input(value) => tensor + value.clone(),
        }
    }
}
