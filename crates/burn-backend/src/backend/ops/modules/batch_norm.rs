//! Batch normalization over the batch's own statistics, out of tensor operations: what a backend
//! without a kernel of its own for it runs.

use super::{BatchNormTrain, BatchNormTrainBackward};
use crate::tensor::FloatTensor;
use crate::{Backend, Scalar, TensorMetadata};
use burn_std::{DType, Shape};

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
    let broadcast = |tensor| B::float_reshape(tensor, per_channel.shape.clone());

    let inv_std = broadcast(B::float_recip(B::float_sqrt(B::float_add_scalar(
        variance,
        Scalar::Float(epsilon),
    ))));
    let normalized = B::float_mul(B::float_sub(x, broadcast(mean)), inv_std.clone());

    let mean_grad = per_channel.mean::<B>(output_grad.clone());
    let mean_normalized_grad =
        per_channel.mean::<B>(B::float_mul(output_grad.clone(), normalized.clone()));

    let centred_grad = B::float_sub(output_grad, mean_grad.clone());
    let projected = B::float_mul(normalized, mean_normalized_grad.clone());
    let scale = B::float_mul(broadcast(gamma), inv_std);
    let x_grad = B::float_mul(scale, B::float_sub(centred_grad, projected));

    // The parameter gradients are sums: the means times the samples each channel holds.
    let sum = |mean| {
        B::float_reshape(
            B::float_mul_scalar(mean, Scalar::Float(per_channel.samples as f64)),
            Shape::new([channels]),
        )
    };
    BatchNormTrainBackward::new(x_grad, sum(mean_normalized_grad), sum(mean_grad))
}

/// The axes batch normalization reduces over: every one but the channels.
struct BatchNormAxes {
    /// The axes, the batch and every spatial one.
    dims: alloc::vec::Vec<usize>,
    /// `[1, channels, 1, ...]`: a per-channel tensor, shaped to broadcast against the input.
    shape: Shape,
    /// The values each channel holds.
    samples: usize,
}

impl BatchNormAxes {
    fn of(shape: &Shape) -> Self {
        let rank = shape.num_dims();
        let mut per_channel = alloc::vec![1; rank];
        per_channel[1] = shape[1];
        Self {
            dims: (0..rank).filter(|&dim| dim != 1).collect(),
            shape: Shape::from(per_channel),
            samples: shape.num_elements() / shape[1],
        }
    }

    /// The per-channel mean of `tensor`, shaped `[1, channels, 1, ...]`.
    ///
    /// One reduction over every axis but the channels, which a backend folds into a single
    /// launch where memory holds those axes together, as it does a channels-last tensor. An
    /// `f16` tensor is scaled before it is summed, so a sum of many samples cannot overflow its
    /// range; any other is scaled after, on the per-channel sum alone.
    fn mean<B: Backend>(&self, tensor: FloatTensor<B>) -> FloatTensor<B> {
        let scale = Scalar::Float(1.0 / self.samples as f64);
        match tensor.dtype() == DType::F16 {
            true => B::float_sum_dims(B::float_mul_scalar(tensor, scale), &self.dims),
            false => B::float_mul_scalar(B::float_sum_dims(tensor, &self.dims), scale),
        }
    }
}
