# Inference graphs

When a model runs repeatedly on batches of the same shape, Burn can record its tensor operations
once and replay them with fresh data. Enable the `capture` and `std` features and select a backend
as usual.

```rust,ignore
use burn::tensor::{Device, ExecutionError, GraphValue, Tensor, capture_fn};

#[derive(GraphValue)]
struct Batch {
    features: Tensor<2>,
    offsets: Tensor<2>,
}

fn predict(device: &Device, first: Batch, next: Batch) -> Result<(Tensor<2>, Tensor<2>), ExecutionError> {
    let weights = Tensor::<2>::from_floats([[2.0], [-1.0]], device);
    let mut graph = capture_fn(device, first, |batch| {
        (batch.features + batch.offsets).matmul(weights)
    })?;

    let a = graph.output()?;
    let b = graph.replay(next)?;
    Ok((a, b))
}
```

Here `capture_fn` returns a `CapturedFn<Batch, Tensor<2>>`. Both input fields have shape
`[batch_size, 2]`. Each field must keep its original shape, dtype and device.
A different batch size needs a separate graph or an ordinary forward pass. The first batch runs
during capture. Call `output()` to keep its prediction. Returned tensors stay valid
after the next replay and after dropping the graph.

For a model in inference mode, the closure can be as simple as `|batch| model.forward(batch)`.
The closure runs once on symbolic tensors. Its Rust branches and captured weights are fixed for
the lifetime of the graph. Capture again after changing the model. Use deterministic, ordinary
tensor operations on one device and one stream. Tracing excludes autodiff, quantized tensors,
custom operations, implicit randomness and reading tensor values on the host.

On supported local CubeCL devices Burn records the launches against private buffers and copies
each batch in and its predictions out on the device. These copies have a cost. Measure the full
loop with representative inputs. If recording is unavailable, Burn interprets the recorded
operations for each batch. Use `graph.is_hardware()` and `graph.capture_error()` to check which
path ran and why.

The lower-level `burn::tensor::capture` API remains available for workloads that manage their own
device buffers and stream ordering.
