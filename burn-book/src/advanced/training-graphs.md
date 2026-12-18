# Training graphs

Enable the `train` and `capture` features with `std`. A single call on the supervised learner
opts into graph replay. Keep your existing `TrainStep`, optimizer and scheduler.

```rust,ignore
let result = SupervisedTraining::new(artifact_dir, train_loader, valid_loader)
    .with_graph_capture()
    .grads_accumulation(4)
    .num_epochs(5)
    .launch(Learner::new(model, AdamConfig::new().init(), scheduler));
```

Burn provides `GraphValue` for tensors, tuples and the standard classification and regression
outputs. Derive it on custom batches and metric outputs made of those values.

```rust,ignore
use burn::tensor::{GraphValue, Int, Tensor};

#[derive(Clone, Debug, GraphValue)]
struct Batch {
    images: Tensor<3>,
    targets: Tensor<1, Int>,
}
```

## What runs on each batch

The first optimizer update runs eagerly, including its entire accumulation window. This initializes
optimizer state or restores it from a checkpoint. Every batch contributes exactly once.

- Without accumulation, one graph covers forward, backward and the optimizer update.
- With accumulation, a batch graph adds gradients to shared buffers. A separate update graph uses
  those gradients and clears the buffers. A partial window at the end of an epoch still triggers
  an update.

All recordings on the worker share parameters and optimizer statistics. The learner calls
`LrScheduler::step` once per update, including the final partial window. The optimizer prepares
the changing scalar values on the host. For example, Adam prepares the learning rate, bias
correction and adjusted epsilon. Hardware replay reads them from a small reusable device
buffer. The optimizer's tensors stay on the device throughout the update.

At validation and checkpoint boundaries Burn materializes the current model and ordinary
optimizer state. A resumed run starts with an eager update and creates new recordings.

## Changing shapes

Burn records the first batch signature after initialization. A signature includes the shape
and dtype of each tensor. A different signature runs eagerly on its first occurrence. If it
recurs while still in the recent history, Burn records it too. The learner keeps up to four
batch graphs and remembers the last four misses. Once the cache is full, uncached shapes
continue eagerly. Burn never pads or drops a short final batch for capture.

If nearly every batch has a different length, consider grouping similar lengths and padding
in your batcher. Ensure the model masks padding correctly.

## Supported steps

Use one device, one optimizer group and one learning rate group. SGD and Adam support replay
with constant rates, built-in schedules and custom `LrScheduler` implementations. Multi-device
training, gradient checkpointing, gradient clipping, explicit optimizer precision policies and
optimizers without replay support continue eagerly. A backend without device graph support can
interpret recorded operations. Check the training result for execution errors.

Keep parameter participation and the structure of the step stable. Rust branches and side effects
run only on eager batches and during recording. Avoid host reads, data-dependent control flow
and changes to the supplied learning rate inside custom optimizer hooks. Dropout and
`random_like` draw fresh values for each batch. Direct random tensor creation is unsupported
during symbolic tracing.

See the [MNIST example](https://github.com/tracel-ai/burn/tree/main/examples/mnist)
for accumulation and [AG News](https://github.com/tracel-ai/burn/tree/main/examples/text-classification)
for Adam with the Noam schedule.

## Writing an optimizer

Custom optimizers run eagerly by default. [Shared preparation](../building-blocks/optimizer.md#group-updates)
and replay are independent. Adam uses both. SGD supports replay with an ordinary per-parameter
update.

To opt in, implement `MappableOptimizer` to expose the tensors in your state and
`CapturableOptimizer<N>` to describe the update. Return `Some(OptimizerGraph::new(self))`
from `Optimizer::graph` when the current configuration supports replay.

- `graph_inputs(lr, update)` returns a fixed, nonempty array of host values. Reuse
  `PreparedOptimizer::prepare` here if your optimizer already computes those values.
- `apply_graph` receives those values in the same order as broadcastable singleton tensors
  with the parameter's rank and dtype. Use them for all changing inputs and compute
  gradient-dependent quantities with tensor operations. Rust arithmetic in this method
  only runs during recording.
- If the update depends on a step count, return a mutable reference to the completed
  update count from `update_count`. Burn uses it to compute the next one-based update
  number and to restore the count after replay. Parameters with different counts after
  warm-up stay in eager execution. Without a counter, `graph_inputs` receives update 1.

Return `Some(state)` with a stable tensor layout for every active parameter after warm-up.
Use `Some(())` for a stateless update. The update count is the only host field that can
change during replay.
