use burn_core::tensor::{FloatDType, Tensor};

/// Select the operand precision for an update and return the weight in the model dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputePrecision {
    /// Use the parameter dtype.
    Input,
    /// Use F32 for F16 and BF16 parameters and otherwise use the parameter dtype.
    PromoteHalf,
    /// Use the selected dtype for all parameters.
    Fixed(FloatDType),
}

impl ComputePrecision {
    pub(crate) fn dtype(self, input: FloatDType) -> FloatDType {
        match (self, input) {
            (Self::PromoteHalf, FloatDType::F16 | FloatDType::BF16) => FloatDType::F32,
            (Self::Fixed(dtype), _) => dtype,
            _ => input,
        }
    }

    pub(crate) fn known_dtype(self, parameter: Option<FloatDType>) -> Option<FloatDType> {
        match self {
            Self::Fixed(dtype) => Some(dtype),
            _ => parameter.map(|input| self.dtype(input)),
        }
    }

    pub(crate) fn apply<const D: usize, S>(
        self,
        model: Tensor<D>,
        grad: Tensor<D>,
        update: impl FnOnce(Tensor<D>, Tensor<D>) -> (Tensor<D>, S),
    ) -> (Tensor<D>, S) {
        let model_dtype = model.dtype();
        if !model_dtype.is_float() {
            return update(model, grad);
        }
        let model_dtype = FloatDType::from(model_dtype);
        let dtype = self.dtype(model_dtype);
        if dtype == model_dtype {
            return update(model, grad);
        }
        let (updated, state) = update(model.cast(dtype), grad.cast(dtype));
        (updated.cast(model_dtype), state)
    }
}
