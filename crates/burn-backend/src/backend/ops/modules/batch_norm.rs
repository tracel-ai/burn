//! Batch normalization over the batch's own statistics, out of tensor operations: what a backend
//! without a kernel of its own for it runs.

use super::{BatchNormTrain, BatchNormTrainBackward};
use crate::tensor::FloatTensor;
use crate::{Backend, Scalar, TensorMetadata};
use burn_std::{DType, FloatDType, Shape};

/// [ModuleOps::batch_norm_train](super::ModuleOps::batch_norm_train) out of tensor operations.
pub fn batch_norm_train<B: Backend>(
    x: FloatTensor<B>,
    gamma: FloatTensor<B>,
    beta: FloatTensor<B>,
    epsilon: f64,
) -> BatchNormTrain<B> {
    let shape = x.shape();
    let channels = shape[1];
    let per_channel = BatchNormAxes::of(&shape);
    if channels == 0 || per_channel.sample_count == 0 {
        let device = x.device();
        let dtype = FloatDType::from(x.dtype());
        let output = B::float_empty(shape, &device, dtype);
        let stat = || match channels == 0 {
            true => B::float_empty(Shape::new([0]), &device, dtype),
            false => B::float_full(
                Shape::new([channels]),
                Scalar::Float(f64::NAN),
                &device,
                dtype,
            ),
        };
        return BatchNormTrain::new(output, stat(), stat());
    }

    let mean = per_channel.mean::<B>(x.clone());
    let centered = B::float_sub(x.clone(), mean.clone());
    let variance = per_channel.mean::<B>(B::float_mul(centered.clone(), centered));
    let mean = B::float_reshape(mean, Shape::new([channels]));
    let variance = B::float_reshape(variance, Shape::new([channels]));
    let output = B::batch_norm(x, gamma, beta, mean.clone(), variance.clone(), epsilon);

    BatchNormTrain::new(output, mean, variance)
}

/// [ModuleOps::batch_norm_train_backward](super::ModuleOps::batch_norm_train_backward) out of
/// tensor operations.
pub fn batch_norm_train_backward<B: Backend>(
    x: FloatTensor<B>,
    gamma: FloatTensor<B>,
    mean: FloatTensor<B>,
    variance: FloatTensor<B>,
    epsilon: f64,
    output_grad: FloatTensor<B>,
) -> BatchNormTrainBackward<B> {
    let shape = x.shape();
    let channels = shape[1];
    let per_channel = BatchNormAxes::of(&shape);
    if channels == 0 || per_channel.sample_count == 0 {
        let device = x.device();
        let dtype = FloatDType::from(x.dtype());
        let x_grad = B::float_empty(shape, &device, dtype);
        let param_grad = || B::float_zeros(Shape::new([channels]), &device, dtype);
        return BatchNormTrainBackward::new(x_grad, param_grad(), param_grad());
    }
    let broadcast = |tensor| B::float_reshape(tensor, per_channel.shape.clone());

    let inv_std = broadcast(B::float_recip(B::float_sqrt(B::float_add_scalar(
        variance,
        Scalar::Float(epsilon),
    ))));
    let normalized = B::float_mul(B::float_sub(x, broadcast(mean)), inv_std.clone());

    let (beta_grad, mean_grad) = per_channel.sum_and_mean::<B>(output_grad.clone());
    let (gamma_grad, mean_normalized_grad) =
        per_channel.sum_and_mean::<B>(B::float_mul(output_grad.clone(), normalized.clone()));

    let centred_grad = B::float_sub(output_grad, mean_grad);
    let projected = B::float_mul(normalized, mean_normalized_grad);
    let scale = B::float_mul(broadcast(gamma), inv_std);
    let x_grad = B::float_mul(scale, B::float_sub(centred_grad, projected));

    let param_shape = Shape::new([channels]);
    BatchNormTrainBackward::new(
        x_grad,
        B::float_reshape(gamma_grad, param_shape.clone()),
        B::float_reshape(beta_grad, param_shape),
    )
}

/// The axes batch normalization reduces over: every one but the channels.
struct BatchNormAxes {
    /// Position Usage: dense slice of every non-channel axis (batch and spatial) passed to
    /// `float_sum_dims`.
    pub dims: alloc::vec::Vec<usize>,
    /// `[1, channels, 1, ...]`: a per-channel tensor, shaped to broadcast against the input.
    pub shape: Shape,
    /// The values each channel holds.
    pub sample_count: usize,
}

impl BatchNormAxes {
    fn of(shape: &Shape) -> Self {
        let rank = shape.num_dims();
        let channels = shape[1];
        let mut per_channel = alloc::vec![1; rank];
        per_channel[1] = channels;
        Self {
            dims: (0..rank).filter(|&dim| dim != 1).collect(),
            shape: Shape::from(per_channel),
            sample_count: shape.num_elements().checked_div(channels).unwrap_or(0),
        }
    }

    /// The per-channel mean of `tensor`, shaped `[1, channels, 1, ...]`.
    ///
    /// One reduction over every axis but the channels, which a backend folds into a single
    /// launch where memory holds those axes together, as it does a channels-last tensor. An
    /// `f16` tensor accumulates in `f32` so large sums cannot overflow `f16` and small
    /// variances are not underflowed by pre-scaling.
    fn mean<B: Backend>(&self, tensor: FloatTensor<B>) -> FloatTensor<B> {
        let scale = Scalar::Float(1.0 / self.sample_count as f64);
        match tensor.dtype() == DType::F16 {
            true => B::float_cast(
                B::float_mul_scalar(
                    B::float_sum_dims(B::float_cast(tensor, FloatDType::F32), &self.dims),
                    scale,
                ),
                FloatDType::F16,
            ),
            false => B::float_mul_scalar(B::float_sum_dims(tensor, &self.dims), scale),
        }
    }

    /// Both the per-channel sum and mean of `tensor`, each shaped `[1, channels, 1, ...]`, from
    /// one multi-axis reduction.
    ///
    /// An `f16` tensor reduces in `f32` before casting each output back, avoiding both
    /// intermediate sum overflow and `sample_count > f16::MAX` scaling overflow.
    fn sum_and_mean<B: Backend>(&self, tensor: FloatTensor<B>) -> (FloatTensor<B>, FloatTensor<B>) {
        match tensor.dtype() == DType::F16 {
            true => self.sum_and_mean_in_f32::<B>(tensor),
            false => self.sum_and_mean_native::<B>(tensor),
        }
    }

    fn sum_and_mean_in_f32<B: Backend>(
        &self,
        tensor: FloatTensor<B>,
    ) -> (FloatTensor<B>, FloatTensor<B>) {
        let scale = Scalar::Float(1.0 / self.sample_count as f64);
        let sum_f32 = B::float_sum_dims(B::float_cast(tensor, FloatDType::F32), &self.dims);
        let mean = B::float_cast(B::float_mul_scalar(sum_f32.clone(), scale), FloatDType::F16);
        (B::float_cast(sum_f32, FloatDType::F16), mean)
    }

    fn sum_and_mean_native<B: Backend>(
        &self,
        tensor: FloatTensor<B>,
    ) -> (FloatTensor<B>, FloatTensor<B>) {
        let scale = Scalar::Float(1.0 / self.sample_count as f64);
        let sum = B::float_sum_dims(tensor, &self.dims);
        let mean = B::float_mul_scalar(sum.clone(), scale);
        (sum, mean)
    }
}
