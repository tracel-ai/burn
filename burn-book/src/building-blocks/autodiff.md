# Autodiff

Burn tensors support automatic differentiation, which is essential for training neural networks.
Autodiff is selected at runtime. Devices provide the autodiff and checkpointing defaults for newly
created tensors; each tensor carries its own context and can change it independently. Inspect that
context with `tensor.is_autodiff()`. Moving a tensor to a device does not apply the destination's
autodiff defaults.

The user-facing tensor and module types no longer distinguish `B: Backend` from
`B: AutodiffBackend`; autodiff APIs check their preconditions at runtime. Enabling autodiff permits
graph recording but does not make every input require gradients. Use `require_grad()` on source
leaves whose gradients you need, and let ordinary model inputs remain constants when their gradients
aren't needed. For modules, `train()` enables autodiff and restores configured parameter
trainability and training flags; see [module training state](./module.md#methods).

```rust, ignore
use burn::tensor::{Device, Tensor};

let device = Device::wgpu(Default::default()).autodiff();
let tensor = Tensor::<2>::ones([2, 2], &device).require_grad();
let output = tensor.clone().powf_scalar(2.0).sum();
let mut gradients = output.backward();

let tensor_grad = tensor.grad(&gradients);             // get
let tensor_grad = tensor.grad_remove(&mut gradients);  // pop
```

Calling `backward` returns the calculated gradients in a container instead of updating a `grad`
field on every parameter. Passing that container to `grad` or `grad_remove` makes the relationship
between the backward pass and gradient access explicit. `grad_remove` can also enable in-place
optimizations when a gradient is consumed only once.

Autodiff association, graph participation, and gradient retention are distinct, but constrained,
properties:

| Property               | Accessor                                   | Related APIs                                           |
| ---------------------- | ------------------------------------------ | ------------------------------------------------------ |
| Autodiff association   | `tensor.is_autodiff()`                     | `autodiff()` / `without_autodiff()`                    |
| Graph participation    | `tensor.is_tracked()`                      | `detach()` / operations with tracked inputs            |
| Gradient retention     | `tensor.is_require_grad()`                 | `require_grad()` / `set_require_grad(...)`             |
| Checkpointing strategy | `tensor.gradient_checkpointing_strategy()` | `autodiff().with_gradient_checkpointing_strategy(...)` |

`require_grad()` makes an autodiff leaf participate in the graph and retain its gradient; it does
not enable autodiff. On a floating-point tensor without autodiff, it panics; call `.autodiff()`
first. On a tracked non-leaf, it also panics: retaining intermediate gradients while preserving
their source graph is currently unsupported. `set_require_grad(false)` starts a new untracked
lineage, cutting any connection to upstream tensors; it doesn't merely disable gradient storage.
Disabling gradients on a plain tensor is harmless. Quantized tensors cannot retain gradients; their
`require_grad()` and `set_require_grad(...)` calls leave them unchanged.

`detach()` keeps the autodiff association but starts a new graph lineage, preserving a leaf's
gradient-retention setting. For nested autodiff, it detaches the current outermost level; lower
levels retain their history. `without_autodiff()` removes every autodiff level.

`to_device()` preserves the source tensor's autodiff association and checkpointing strategy,
ignoring the destination's autodiff configuration. For tracked inputs, it records a differentiable
operation even when the device is unchanged. Choose the transfer according to where gradients should
flow:

```rust, ignore
let moved = source.clone().to_device(&destination); // Gradients flow back to source.
let leaf = source.to_device(&destination).detach().require_grad(); // New destination leaf.
```

The first result cannot retain its own gradient; retrieve the source's gradient after backward. The
second can retain its gradient, but is disconnected from the source graph. Distributed backward
currently requires every distributed parameter to use the same backend as the loss; incompatible
graphs are rejected before synchronization or gradient computation begins. A loss outside the
distributed group produces local gradients. For a loss inside the group, only parameters on
group devices participate in gradient synchronization.

When combining tensors that both have autodiff enabled, their checkpointing strategies must match or
the operation panics. A transferred tensor keeps its source strategy, which may differ from that of
tensors newly created on the destination. For example, a transferred `Balanced` tensor cannot
combine with a new autodiff tensor using the destination's `Disabled` strategy. Create the other
operand on `moved.device()` to inherit the matching context, or explicitly align the operands with
`with_gradient_checkpointing_strategy(...)`.

For floating-point tensors, retained gradients imply graph participation, and graph participation
implies an autodiff association:

```text
is_require_grad() => is_tracked() => is_autodiff()
gradient_checkpointing_strategy().is_some() == is_autodiff()
```

## Higher-order derivatives

`grad` returns a reusable function transform that computes the derivative of a scalar-valued
function. `value_and_grad` returns the value and derivative together from one forward pass. Each
call adds an autodiff scope above the input and returns the derivative at the caller's level.
Captured tensors keep their own gradient history, so a loss built from input derivatives can be
backpropagated to model parameters with one `backward()`.

```rust, ignore
use burn::tensor::{Tensor, grad, value_and_grad};

fn objective(x: Tensor<2>) -> Tensor<1> {
    (x.clone() * x).sum()
}

fn gradients(x: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
    let df = grad(objective); // reusable
    (df(x.clone()), df(x))
}

fn value_and_gradient(x: Tensor<2>) -> (Tensor<1>, Tensor<2>) {
    value_and_grad(objective)(x)
}
```

The function must return one element; reduce batched outputs explicitly. Transforms compose for
scalar inputs and outputs: `grad(grad(f))` computes the second derivative of a scalar function, and
further nesting works while intermediate results remain scalar. Nested transforms over a vector
input do not compute a Hessian, and inputs need explicit scalarization for per-element second
derivatives.

The input does not need to be marked with `require_grad()`. If it is not already associated with
autodiff, the transform enables it with `Tensor::autodiff` using the default gradient-checkpointing
strategy; that association is the caller's level. Existing autodiff inputs keep their strategy and
graph. A plain input therefore returns an autodiff-associated derivative at the implicit caller
level. Callers that need a non-default checkpointing strategy must establish the autodiff
association and strategy before calling the transform.

The transform differentiates only its explicit argument. Captured tracked tensors keep their
gradient history, so a mixed partial through a captured variable can be computed by differentiating
the returned derivative with the enclosing graph's `backward()` pass. This is not the same as a
transform that takes several independent inputs; tuple inputs aren't supported yet, which keeps the
single-tensor signature's closure type inference.

- Captured float tensors at the input's level or below keep their gradient history. Dispatch aligns
  float operands (direct, borrowed, extension-field, and `Option`/`Vec`) to the deepest level.
- A captured tensor at a higher level, operands from unrelated active scopes, or operands that
  cannot be aligned are rejected with a panic rather than silently re-associated.
- The same rules apply to float tensors inside extension structs/enums and containers. An extension
  input whose own fields span multiple active scopes is rejected by the extension's field merge.
- Tensors produced inside a transform scope are valid for that call only. Retaining or reusing a
  scoped tensor after the transform returns is unsupported.
- `try_into_primitive` and `from_primitive` operate on ordinary autodiff contexts and cannot
  round-trip a derivative scope. Use `into_dispatch`/`from_dispatch` or extension inputs instead.

## Backward consumes the graph

`backward()` borrows its output tensor but consumes the recorded steps reachable from it. Cloned
handles share those steps. Calling backward again through a consumed intermediate panics; Burn does
not provide `retain_graph`. Combine losses sharing intermediates before backward, or recompute the
forward pass for each backward. Parameter leaves can be reused in fresh forwards.

`is_tracked()` reports graph participation, including after backward has consumed the tape. It is
not a check that another backward will succeed. `detach()` starts a new lineage; it does not restore
consumed graph steps. Checkpointing does not change this lifetime rule.

## Difference with PyTorch

Similarly named APIs do not always have the same semantics:

- Burn's `is_require_grad()` reports gradient retention. PyTorch's
  [`requires_grad`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.requires_grad.html)
  also applies to tracked intermediate tensors whose gradients are not retained. Burn's
  `is_tracked()` is the closer comparison for graph participation.
- Burn's `detach()` preserves a leaf's gradient-retention setting. PyTorch's
  [`detach()`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html) always
  returns a tensor that does not require gradients. Use `set_require_grad(false)` in Burn to start a
  new lineage with gradient retention disabled while keeping the autodiff association.

The way Burn handles gradients is different from PyTorch. First, when calling `backward`, each
parameter doesn't have its `grad` field updated. Instead, the backward pass returns all the
calculated gradients in a container. This approach offers numerous benefits, such as the ability to
easily send gradients to other threads.

In PyTorch, when you don't need gradients for inference or validation, you typically need to scope
your code using a block.

```python
# Inference mode
with torch.inference_mode():
   # your code
   ...

# Or no grad
with torch.no_grad():
   # your code
   ...
```

With Burn, call `without_autodiff()` on a tensor to remove its autodiff association for inference or
validation. Moving it to a device without autodiff leaves its existing association intact. The
historical `inner()` method removes one autodiff level; `without_autodiff()` removes all levels.

When an operation combines a tensor with autodiff and a tensor without it, the operation uses
autodiff and treats the latter tensor as a constant. The original tensor remains unchanged.

```rust, ignore
fn example_validation(tensor: Tensor<2>) {
    debug_assert!(tensor.is_autodiff());
    let plain_tensor = tensor.without_autodiff();
    let _ = plain_tensor + 5;
}

fn example_inference(tensor: Tensor<2>) {
    debug_assert!(!tensor.is_autodiff());
    let _ = tensor + 5;
    ...
}
```

## Gradients with Optimizers

We've seen how gradients can be used with tensors, but the process is a bit different when working
with optimizers from `burn-optim`. To work with the `Module` trait, a translation step is required
to link tensor parameters with their gradients. This step is necessary to easily support gradient
accumulation and training on multiple devices, where each module can be forked and run on different
devices in parallel. The [Optimizer](./optimizer.md) section explains how those gradients update
module parameters.
