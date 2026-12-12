use crate::StateMappable;
use burn_core::tensor::{FloatDType, Tensor};
use serde::{Deserialize, Serialize};

/// Controls how an unrounded optimizer update is represented between steps.
///
/// The visible model tensor and the optional auxiliary record together represent a weight.
/// The record belongs to one parameter, travels with it, and is saved under
/// `__precision.weight_aux` in its optimizer checkpoint. Resume with the same policy and
/// matching model weights. Reset optimizer state when replacing the model weights.
pub trait WeightStorage: Clone + Send + Sync + 'static {
    /// Additional information retained alongside a model weight of rank `D`. Its mapped
    /// tensor leaves migrate with the parameter. An empty record resumes as `None`.
    type Auxiliary<const D: usize>: StateMappable;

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
}

/// Start each step from the model weight and round the result back to its dtype.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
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
}

/// Retain a full compute-dtype weight when the model uses a different dtype.
/// Restoring a master with a different shape from its model parameter panics on the next update.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullMasterWeights;

impl WeightStorage for FullMasterWeights {
    type Auxiliary<const D: usize> = Tensor<D>;

    fn restore<const D: usize>(
        &self,
        model: Tensor<D>,
        auxiliary: Option<Tensor<D>>,
        compute: FloatDType,
    ) -> Tensor<D> {
        let Some(master) = auxiliary else {
            return model.cast(compute);
        };
        assert_eq!(
            master.dims(),
            model.dims(),
            "Master weight shape must match the model parameter shape"
        );
        master.cast(compute)
    }

    fn store<const D: usize>(
        &self,
        updated: Tensor<D>,
        model_dtype: FloatDType,
    ) -> (Tensor<D>, Option<Tensor<D>>) {
        let master = (updated.dtype() != model_dtype.into()).then(|| updated.clone());
        (updated.cast(model_dtype), master)
    }
}
