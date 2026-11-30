use crate::RecordState;
use burn_core::tensor::{Device, FloatDType, Tensor};

/// Controls how an unrounded optimizer update is represented between steps.
///
/// The visible model tensor and the optional auxiliary record together represent a weight.
/// The record belongs to one parameter, travels with it, and is saved under
/// `__precision.master` in its optimizer checkpoint. Resume with the same policy and
/// matching model weights. Reset optimizer state when replacing the model weights.
pub trait WeightStorage: Clone + Send + Sync + 'static {
    /// Additional information retained alongside a model weight of rank `D`.
    type Auxiliary<const D: usize>: RecordState + Clone;

    /// Reconstruct the weight in `compute` on the model's device, preserving its shape.
    /// A missing record is normal on the first update and when importing ordinary weights.
    fn restore<const D: usize>(
        &self,
        model: Tensor<D>,
        auxiliary: Option<Self::Auxiliary<D>>,
        compute: FloatDType,
    ) -> Tensor<D>;

    /// Return the model weight in `model_dtype` on the same device and an optional new record.
    /// The input is the optimizer's updated weight before rounding to the model dtype.
    fn store<const D: usize>(
        &self,
        updated: Tensor<D>,
        model_dtype: FloatDType,
    ) -> (Tensor<D>, Option<Self::Auxiliary<D>>);

    /// Move all auxiliary leaves to `device`, preserving their stored representation.
    fn to_device<const D: usize>(
        auxiliary: Self::Auxiliary<D>,
        device: &Device,
    ) -> Self::Auxiliary<D>;
}

/// Start each step from the model weight and round the result back to its dtype.
#[derive(Clone, Copy, Debug, Default)]
pub struct DirectWeights;

impl WeightStorage for DirectWeights {
    type Auxiliary<const D: usize> = ();

    fn restore<const D: usize>(
        &self,
        model: Tensor<D>,
        _: Option<()>,
        compute: FloatDType,
    ) -> Tensor<D> {
        model.cast(compute)
    }

    fn store<const D: usize>(
        &self,
        updated: Tensor<D>,
        model_dtype: FloatDType,
    ) -> (Tensor<D>, Option<()>) {
        (updated.cast(model_dtype), None)
    }

    fn to_device<const D: usize>(_: (), _: &Device) {}
}

/// Retain a full compute-dtype weight when the model uses a different dtype.
#[derive(Clone, Copy, Debug, Default)]
pub struct FullMasterWeights;

impl WeightStorage for FullMasterWeights {
    type Auxiliary<const D: usize> = Tensor<D>;

    fn restore<const D: usize>(
        &self,
        model: Tensor<D>,
        auxiliary: Option<Tensor<D>>,
        compute: FloatDType,
    ) -> Tensor<D> {
        auxiliary.unwrap_or(model).cast(compute)
    }

    fn store<const D: usize>(
        &self,
        updated: Tensor<D>,
        model_dtype: FloatDType,
    ) -> (Tensor<D>, Option<Tensor<D>>) {
        let master = (updated.dtype() != model_dtype.into()).then(|| updated.clone());
        (updated.cast(model_dtype), master)
    }

    fn to_device<const D: usize>(auxiliary: Tensor<D>, device: &Device) -> Tensor<D> {
        auxiliary.to_device(device)
    }
}
