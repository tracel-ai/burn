use crate::{Tensor, kind::Autodiff};

#[cfg(feature = "autodiff")]
use crate::ops::BridgeTensor;
#[cfg(feature = "autodiff")]
use crate::{check, check::TensorCheck};
#[cfg(feature = "autodiff")]
use burn_backend::{AutodiffBackend, ops::FloatTensorOps};
#[cfg(feature = "autodiff")]
use burn_dispatch::Dispatch;
#[cfg(feature = "autodiff")]
use burn_dispatch::{DispatchAutodiffContext, GradientCheckpointingStrategy};

#[cfg(feature = "autodiff")]
type AutodiffGradients = <Dispatch as AutodiffBackend>::Gradients;

// Aligned, type-erased storage for `AutodiffGradients`. See `crate::macros`
// for why this indirection exists.
#[cfg(feature = "autodiff")]
burn_std::obfuscate!(
    type: AutodiffGradients,
    module: gradients_opaque,
    derives: [Send]
);

/// Gradients container used during the backward pass.
#[cfg(feature = "autodiff")]
pub struct Gradients {
    blob: gradients_opaque::Opaque,
}

#[cfg(feature = "autodiff")]
impl Gradients {
    /// Crate-internal constructor wrapping the dispatch-level gradients.
    pub(crate) fn from_inner(inner: AutodiffGradients) -> Self {
        Self {
            blob: gradients_opaque::Opaque::new(inner),
        }
    }

    /// Crate-internal borrow of the underlying gradients container.
    pub(crate) fn as_inner(&self) -> &AutodiffGradients {
        self.blob.as_ref()
    }

    /// Crate-internal mutable borrow of the underlying gradients container.
    pub(crate) fn as_inner_mut(&mut self) -> &mut AutodiffGradients {
        self.blob.as_mut()
    }
}

#[cfg(feature = "autodiff")]
impl<const D: usize> Tensor<D> {
    /// Computes gradients by backpropagating from this tensor.
    ///
    /// The tensor must participate in an autodiff graph. Backward consumes the recorded steps
    /// reachable from this tensor, even though this method borrows it. Clones share those steps;
    /// cloning a tensor does not preserve its backward tape.
    ///
    /// Burn does not support retaining the graph for another backward (`retain_graph`). Combine
    /// losses that share intermediates into one loss before calling backward, or recompute the
    /// forward pass for each backward. Fresh forwards and existing branches can reuse parameter
    /// leaves, including leaves used by an earlier backward, as long as they do not depend on
    /// consumed intermediates. Gradient checkpointing does not change this contract.
    ///
    /// To intentionally stop gradients through earlier operations, use [`detach`](Tensor::detach).
    /// This starts a new lineage; it does not restore the earlier graph.
    ///
    /// # Panics
    ///
    /// Panics if autodiff is disabled, the tensor doesn't participate in a recorded graph, backward
    /// has already consumed this tensor's step, or any required intermediate step has been
    /// consumed. Consumed ancestry is rejected before any additional steps are consumed, leaving
    /// fresh branches available for backward. Distributed backward also panics if a distributed
    /// parameter uses a different backend than the loss or if synchronization ends before all
    /// submitted gradients are returned.
    pub fn backward(&self) -> Gradients {
        assert!(
            self.is_tracked(),
            "Tensor::backward requires a tracked autodiff tensor; call Tensor::autodiff().require_grad() on the source leaf before computing the output"
        );
        backward_impl(&self.primitive)
    }

    /// Returns this tensor's retained gradient, if present.
    ///
    /// The returned gradient is at the level below this tensor's autodiff level. At the first
    /// autodiff level it has no autodiff association; inside a derivative scope it is at the
    /// caller's level. This returns `None` when the tensor is outside autodiff, doesn't retain
    /// gradients, or isn't present in `grads`. Repeated calls return handles to the same gradient.
    /// If the gradient is only needed once, prefer [`grad_remove`](Tensor::grad_remove), which can
    /// enable in-place optimizations.
    pub fn grad(&self, grads: &Gradients) -> Option<Tensor<D>> {
        grad_impl(&self.primitive, grads).map(Tensor::new)
    }

    /// Removes and returns this tensor's retained gradient, if present.
    ///
    /// The returned gradient is at the level below this tensor's autodiff level. At the first
    /// autodiff level it has no autodiff association; inside a derivative scope it is at the
    /// caller's level. This returns `None` when the tensor is outside autodiff, doesn't retain
    /// gradients, or isn't present in `grads`.
    pub fn grad_remove(&self, grads: &mut Gradients) -> Option<Tensor<D>> {
        grad_remove_impl(&self.primitive, grads).map(Tensor::new)
    }

    /// Replaces this tensor's entry in `grads` with `grad`.
    ///
    /// # Panics
    ///
    /// Panics if this tensor isn't associated with autodiff or `grad` does not belong to its inner
    /// backend, including its autodiff level and checkpointing strategy.
    pub fn grad_replace(&self, grads: &mut Gradients, grad: Tensor<D>) {
        grad_replace_impl(&self.primitive, grads, grad.primitive)
    }

    /// Returns whether this tensor's node is marked for autodiff graph participation.
    ///
    /// A tensor can have autodiff enabled without being tracked, such as a constant that doesn't
    /// require gradients. [`is_autodiff`](Tensor::is_autodiff) reports whether autodiff is enabled
    /// for the tensor, while [`is_require_grad`](Tensor::is_require_grad) reports whether its
    /// gradient is retained after backward.
    ///
    /// This reports graph participation and doesn't indicate whether the graph tape has already
    /// been consumed.
    pub fn is_tracked(&self) -> bool {
        is_tracked_impl(&self.primitive)
    }
}

#[cfg(feature = "autodiff")]
fn backward_impl(p: &BridgeTensor) -> Gradients {
    Gradients::from_inner(Dispatch::backward(p.clone().into_float()))
}

#[cfg(feature = "autodiff")]
fn grad_impl(p: &BridgeTensor, grads: &Gradients) -> Option<BridgeTensor> {
    // A non-float tensor — a packed base included — records no tape, so there
    // is no gradient to look up.
    let tensor = p.try_as_float()?;
    if tensor.autodiff == DispatchAutodiffContext::Disabled
        || !Dispatch::float_is_require_grad(tensor)
    {
        return None;
    }
    Dispatch::grad(tensor, grads.as_inner()).map(BridgeTensor::float)
}

#[cfg(feature = "autodiff")]
fn grad_remove_impl(p: &BridgeTensor, grads: &mut Gradients) -> Option<BridgeTensor> {
    let tensor = p.try_as_float()?;
    if tensor.autodiff == DispatchAutodiffContext::Disabled
        || !Dispatch::float_is_require_grad(tensor)
    {
        return None;
    }
    Dispatch::grad_remove(tensor, grads.as_inner_mut()).map(BridgeTensor::float)
}

#[cfg(feature = "autodiff")]
fn grad_replace_impl(p: &BridgeTensor, grads: &mut Gradients, grad: BridgeTensor) {
    Dispatch::grad_replace(p.as_float(), grads.as_inner_mut(), grad.into_float())
}

#[cfg(feature = "autodiff")]
fn is_tracked_impl(p: &BridgeTensor) -> bool {
    p.try_as_float().is_some_and(Dispatch::is_tracked)
}

impl<const D: usize, K: Autodiff> Tensor<D, K> {
    /// Returns whether autodiff is enabled for this tensor.
    ///
    /// This doesn't indicate whether the tensor participates in a recorded graph or retains its
    /// gradient. Inspect those properties with `Tensor::is_tracked()` and
    /// [`is_require_grad`](Tensor::is_require_grad), respectively.
    pub fn is_autodiff(&self) -> bool {
        self.device().is_autodiff()
    }

    /// Returns this tensor without its outermost autodiff level.
    ///
    /// If the tensor uses autodiff, this moves it one level to the inner backend and drops that
    /// level's graph reference. Any nested levels remain. If autodiff is already disabled, the
    /// tensor is returned unchanged.
    ///
    /// Unlike [`without_autodiff`](Tensor::without_autodiff), which removes every autodiff level,
    /// this mirrors the underlying backend-decorator model. It isn't idempotent when levels are
    /// nested.
    #[must_use]
    pub fn inner(self) -> Tensor<D, K> {
        if self.is_autodiff() {
            Tensor::new(K::inner(self.primitive))
        } else {
            self
        }
    }

    /// Returns this tensor without any autodiff association.
    ///
    /// This removes every autodiff level and drops the graph reference at each level. If autodiff
    /// is already disabled, the tensor is returned unchanged. This operation is idempotent.
    ///
    /// Unlike [`detach`](Tensor::detach), which severs the tensor from its current graph but keeps
    /// its autodiff association, the returned tensor pays no autodiff dispatch for subsequent
    /// operations involving only tensors without autodiff. When combined with a tensor that still
    /// uses autodiff, it is treated as a constant for that operation.
    #[must_use]
    pub fn without_autodiff(self) -> Self {
        let mut tensor = self;
        while tensor.is_autodiff() {
            tensor = Tensor::new(K::inner(tensor.primitive));
        }
        tensor
    }

    /// Returns this tensor with autodiff enabled.
    ///
    /// If autodiff is disabled, this associates the tensor with the autodiff backend using the
    /// default gradient-checkpointing strategy. If autodiff is already enabled, the tensor and its
    /// current strategy are returned unchanged. This operation is idempotent.
    ///
    /// Enabling autodiff does not make a floating-point tensor require gradients. Use
    /// [`require_grad`](Tensor::require_grad) when its gradient should be retained during the
    /// backward pass.
    #[must_use]
    pub fn autodiff(self) -> Self {
        if self.is_autodiff() {
            self
        } else {
            Self::new(K::from_inner(self.primitive))
        }
    }

    /// Returns the provided tensor with autodiff enabled.
    ///
    /// If the tensor does not yet use autodiff, this associates it with the autodiff backend using
    /// the default gradient-checkpointing strategy. If autodiff is already enabled, the tensor and
    /// its current strategy are returned unchanged. This operation is idempotent.
    ///
    /// This is equivalent to [`autodiff`](Tensor::autodiff). `from_inner` reflects the underlying
    /// backend-decorator model, while `autodiff` describes the operation in terms of the high-level
    /// tensor API.
    ///
    /// Enabling autodiff does not make a floating-point tensor require gradients. Use
    /// [`require_grad`](Tensor::require_grad) when its gradient should be retained during the
    /// backward pass.
    #[must_use]
    pub fn from_inner(inner: Tensor<D, K>) -> Self {
        inner.autodiff()
    }

    /// Returns this tensor's gradient-checkpointing strategy when autodiff is enabled.
    #[cfg(feature = "autodiff")]
    pub fn gradient_checkpointing_strategy(&self) -> Option<GradientCheckpointingStrategy> {
        self.primitive.as_parts().1.autodiff.strategy()
    }

    /// Sets the autodiff checkpointing strategy carried by this tensor.
    ///
    /// The strategy is normally derived from the device the tensor was created on (see
    /// [`Device::gradient_checkpointing`](crate::Device::gradient_checkpointing)); this
    /// method overrides it for a single tensor. Enable autodiff first with
    /// [`autodiff`](Tensor::autodiff) when needed; this method doesn't enable it automatically.
    ///
    /// # Panics
    ///
    /// Panics if autodiff isn't enabled. Operations combining tensors that carry different
    /// strategies also panic; make sure all operands share the same one.
    #[cfg(feature = "autodiff")]
    #[must_use]
    pub fn with_gradient_checkpointing_strategy(
        self,
        strategy: GradientCheckpointingStrategy,
    ) -> Self {
        assert!(
            self.is_autodiff(),
            "Tensor::with_gradient_checkpointing_strategy requires autodiff; call Tensor::autodiff first"
        );
        let primitive = self.primitive;
        let (kind, mut tensor) = primitive.into_parts();
        tensor.autodiff = match tensor.autodiff {
            DispatchAutodiffContext::Enabled(_) => DispatchAutodiffContext::Enabled(strategy),
            DispatchAutodiffContext::Scoped(id, _) => DispatchAutodiffContext::Scoped(id, strategy),
            DispatchAutodiffContext::Disabled => {
                unreachable!("with_gradient_checkpointing_strategy requires autodiff")
            }
        };
        Self::new(BridgeTensor::from_parts(kind, tensor))
    }
}

/// Returns a reusable transform that computes the gradient of a scalar-valued function.
///
/// The returned closure takes a float tensor and returns its gradient with the same shape as the
/// input. The function must return exactly one element; reduce batched outputs explicitly, for
/// example with `.sum()`. Tuple inputs aren't supported yet; the single-tensor signature preserves
/// closure argument type inference.
///
/// The transform differentiates only with respect to its argument. Tensors captured by `f`
/// participate at their current autodiff level, and tracked captured tensors keep their gradient
/// history. A loss built from the returned derivative can therefore be backpropagated to model
/// parameters with a single [`Tensor::backward`].
///
/// The input doesn't need to be marked with [`Tensor::require_grad`]. If it isn't already
/// associated with autodiff, the transform enables autodiff with [`Tensor::autodiff`] using the
/// default gradient-checkpointing strategy; that association is the caller's level. If the input is
/// already associated with autodiff, its current strategy and graph are preserved. The transform
/// adds an autodiff level above that caller level for the call and returns its derivative at the
/// caller's level. For a plain input, the returned derivative is therefore autodiff-associated at
/// the implicit caller level. Calls can be nested and the transform can be reused with different
/// inputs.
///
/// A captured tensor at a higher autodiff level is rejected. Captured tracked tensors keep their
/// gradient history, so a mixed partial through a captured variable can be computed by
/// differentiating the returned derivative with the enclosing graph's backward pass. The transform
/// itself differentiates only its argument. Callers that need a non-default checkpointing strategy
/// should establish the autodiff association and strategy before calling the transform.
///
/// Tensors produced inside `f` belong to the call's scope and must not be retained after the
/// transform returns.
///
/// # Panics
///
/// Panics if `f` returns more than one element, if the returned derivative has no path back to the
/// input, or if operands belong to scopes that cannot be aligned to the input's level (a captured
/// tensor above it, or operands from different active scopes). Nested transforms over a vector input
/// don't compile: a gradient must itself be scalar to be differentiated by another derivative
/// transform.
///
/// # Examples
///
/// ```rust,ignore
/// use burn::tensor::{Tensor, grad};
///
/// fn derivatives(x: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
///     let df = grad(|x: Tensor<2>| (x.clone() * x).sum());
///     (df(x.clone()), df(x))
/// }
/// ```
#[cfg(feature = "autodiff")]
pub fn grad<F, const D: usize>(f: F) -> impl Fn(Tensor<D>) -> Tensor<D>
where
    F: Fn(Tensor<D>) -> Tensor<1>,
{
    move |x: Tensor<D>| {
        let (_, derivative) = eval_grad(&f, x);
        derivative
    }
}

/// Returns a reusable transform that computes a scalar value and its gradient together.
///
/// The value and gradient come from one forward and backward pass. Input and output-level rules
/// are the same as for [`grad`](crate::grad). The returned value remains associated with the
/// caller's autodiff level, so it can be used in an outer loss alongside the derivative.
///
/// # Panics
///
/// Panics under the same conditions as [`grad`](crate::grad).
///
/// # Examples
///
/// ```rust,ignore
/// use burn::tensor::{Tensor, value_and_grad};
///
/// fn value_and_derivative(x: Tensor<2>) -> (Tensor<1>, Tensor<2>) {
///     value_and_grad(|x: Tensor<2>| (x.clone() * x).sum())(x)
/// }
/// ```
#[cfg(feature = "autodiff")]
pub fn value_and_grad<F, const D: usize>(f: F) -> impl Fn(Tensor<D>) -> (Tensor<1>, Tensor<D>)
where
    F: Fn(Tensor<D>) -> Tensor<1>,
{
    move |x: Tensor<D>| eval_grad(&f, x)
}

#[cfg(feature = "autodiff")]
fn eval_grad<F, const D: usize>(f: &F, x: Tensor<D>) -> (Tensor<1>, Tensor<D>)
where
    F: Fn(Tensor<D>) -> Tensor<1>,
{
    // Plain inputs acquire the default autodiff caller level. Existing associations keep their
    // strategy and graph because Tensor::autodiff is idempotent.
    let x = x.autodiff();

    // The caller-level tensor is not marked requiring gradients. The new scope level is the leaf
    // that the transform differentiates, so the caller keeps its existing graph state.
    let inner = Tensor::<D>::new(push_scope_impl(x.primitive)).require_grad();
    let y = f(inner.clone());
    check!(TensorCheck::scalar_output(&y.shape()));

    // The primal primitive is still connected to tensors at the caller's level. Take it before
    // backward consumes the graph, so value_and_grad can return both from the same forward.
    let value = y.clone().inner();
    let grads = y.backward();
    let derivative = inner
        .grad(&grads)
        .expect("grad requires the function output to depend on its input");

    (value, derivative)
}

#[cfg(feature = "autodiff")]
fn push_scope_impl(p: BridgeTensor) -> BridgeTensor {
    BridgeTensor::float(Dispatch::float_push_scope(p.into_float()))
}
