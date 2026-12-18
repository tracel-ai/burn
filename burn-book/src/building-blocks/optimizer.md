# Optimizer

Optimizers update a module's trainable parameters from their gradients. Burn provides common
optimizers such as SGD, Adam, AdamW, Adafactor, AdaGrad, RMSProp, Adan, LAMB, and Muon in `burn-optim`,
re-exported under `burn::optim`.

Most applications interact with a [`ModuleOptimizer`](#moduleoptimizer). Create one from an
optimizer configuration, then pass it to a `Learner` or call `step` in a custom training loop:

```rust, ignore
use burn::optim::AdamConfig;

let optimizer = AdamConfig::new().init();
let learner = Learner::new(model, optimizer, learning_rate);
```

Set weight decay and other algorithm options on the optimizer config. Set gradient clipping
on the resulting `ModuleOptimizer`.

```rust, ignore
use burn::optim::{AdamWConfig, grad_clipping::GradientClipping};

let optimizer = AdamWConfig::new()
    .with_weight_decay(5e-5)
    .init()
    .with_grad_clipping(GradientClipping::Norm(1.0));
```

Adafactor saves memory by storing row and column second moments for matrices and higher-rank
parameters. By default, the learning rate passed to `step` caps the relative step size at
`min(learning_rate, 1 / sqrt(step))`, and updates are scaled by the parameter RMS. Use `0.01`
for the schedule proposed in the [Adafactor paper](https://arxiv.org/abs/1804.04235).
The learning rate is supplied to `step`; it is not part of `AdafactorConfig`. The configuration
defaults are:

| Option | Default |
| --- | --- |
| `epsilon_1` | `1e-30` |
| `epsilon_2` | `1e-3` |
| `clip_threshold` | `1.0` |
| `decay_rate` | `-0.8` |
| `relative_step` | `true` |
| `scale_parameter` | `true` |
| `weight_decay` | `0.0` |

For an absolute learning rate controlled by an external scheduler, disable both options:

```rust, ignore
use burn::optim::AdafactorConfig;

let optimizer = AdafactorConfig::new()
    .with_relative_step(false)
    .with_scale_parameter(false)
    .init();
```

For F16 or BF16 models, use an [F32 optimizer precision policy](#optimizer-precision)
to keep Adafactor’s squared gradients and moments in F32. Adafactor floors `epsilon_1` at
the smallest positive normal value of the update dtype (about `6.1e-5` in F16).

## Custom Training Loop

In a custom loop, first run backpropagation and associate the tensor gradients with the module's
parameter IDs. `ModuleOptimizer::step` consumes those gradients, updates its state, and returns the
updated module:

```rust, ignore
use burn::optim::{AdamConfig, GradientsParams};

let mut optimizer = AdamConfig::new().init();

let output = model.forward(input);
let loss = loss_fn.forward(output, targets);
let gradients = loss.backward();
let gradients = GradientsParams::from_grads(gradients, &model);

model = optimizer.step(learning_rate, model, gradients);
```

Unlike optimizers that store gradients on every parameter, Burn returns gradients from `backward`.
There is no separate `zero_grad` call: the gradient container is consumed by `step`. For gradient
accumulation, use `GradientsAccumulator` before calling the optimizer.

The first argument to `step` is a `ModuleLearningRate`. A single `f64` learning rate can be passed
to represent a `ModuleLearningRate`, while a module learning-rate scheduler produces grouped
learning rates directly. See [Learning Rate Scheduler](./lr-scheduler.md).

## `ModuleOptimizer`

The low-level [`Optimizer`](#implementing-an-optimizer) trait updates one tensor at a time.
`ModuleOptimizer` adapts it to an entire module and handles the surrounding mechanics:

1. It traverses trainable parameters through `Module::map`.
2. It finds and consumes each parameter's gradient by `ParamId`.
3. It chooses the optimizer and learning rate assigned to that parameter group.
4. It restores checkpoint state or moves live state to the gradient's device when necessary.
5. It calls the per-tensor optimizer and stores the returned state.
6. It preserves whether the updated parameter requires gradients.

`ModuleOptimizer` is intentionally non-generic over both the module and optimizer. This makes it
possible to store different optimizer implementations for different parameter groups while keeping
the training API and checkpoint type stable.

## Parameter Groups

`ParamGroup` selects parameters by ID or by their path in the module. Common constructors include:

| Constructor                               | Matches                             |
| ----------------------------------------- | ----------------------------------- |
| `ParamGroup::all()`                       | Every parameter                     |
| `ParamGroup::from_ids(ids)`               | Explicit parameter IDs              |
| `ParamGroup::from_path("encoder.weight")` | One exact module path               |
| `ParamGroup::from_predicate("encoder")`   | Paths containing the predicate      |
| `ParamGroup::from_regex(pattern)?`        | Paths matching a regular expression |

Groups can be combined and can exclude another group. For example, this selects an encoder except
for its biases:

```rust, ignore
use burn::module::ParamGroup;

let encoder = ParamGroup::from_predicate("encoder")
    .exclude(ParamGroup::from_predicate("bias"));
```

Add a group-specific optimizer with `ModuleOptimizer::with_group`:

```rust, ignore
let optimizer = default_optimizer.with_group(
    ParamGroup::from_predicate("encoder"),
    encoder_optimizer,
    None, // Optional gradient clipping for this group.
);
```

The initial optimizer is the fallback and matches every parameter. If several added groups match a
parameter, the last group takes precedence. Adding a group after optimization has started clears the
existing state of parameters matched by that group, because their state may belong to a different
optimizer type.

Set `GlobalNorm` on the module optimizer to limit the L2 norm of the whole model's gradient.

```rust, ignore
use burn::optim::grad_clipping::GradientClipping;

let optimizer = optimizer.with_grad_clipping(GradientClipping::GlobalNorm(1.0));
```

Both `step` and `step_multi` compute one scale from the accumulated gradients across all groups.
If the joint norm exceeds the limit, every gradient is multiplied once by `limit / joint_norm`
before the optimizer update. Leave clipping unset in each `with_group` call when using `GlobalNorm`.
Combining it with explicit group clipping panics during configuration in either builder order.

For per-parameter clipping, `Norm` limits each gradient tensor's norm independently and `Value`
clips its individual elements. Set these with `with_grad_clipping` for the fallback group or
with `with_group` for a specific group.

`GlobalNorm` accepts floating-point gradients, including adapter gradients when fine-tuning a
frozen quantized model. A manually supplied quantized gradient causes the step to panic.
With `GlobalNorm`, `step_multi` accumulates gradients in F32 (F64 for F64 gradients).
Each parameter's running sum must fit in that dtype.

Learning-rate schedulers support the same grouping model, so optimizer choice and learning-rate
policy can be assigned independently. See [Learner](./learner.md#parameter-groups).

### Saving gradient clipping in a training config

For example, an AdamW training run clips each gradient tensor to an L2 norm of `1.0`.
Move the same value from inside `optimizer` to a sibling field on the training config.
For SGD, the old nested key was `gradient_clipping`.

```diff
 {
+  "grad_clipping": { "Norm": 1.0 },
   "optimizer": {
-    "grad_clipping": { "Norm": 1.0 },
     "beta_1": 0.9,
     "beta_2": 0.999,
     "epsilon": 0.00001,
     "weight_decay": 0.01,
     "cautious_weight_decay": false,
     "amsgrad": false
   }
 }
```

Declare the field on your training config and apply it when building the optimizer.

```rust
use burn::config::Config;
use burn::optim::{AdamWConfig, ModuleOptimizer, grad_clipping::GradientClippingConfig};

#[derive(Config, Debug)]
struct TrainingConfig {
    optimizer: AdamWConfig,
    grad_clipping: Option<GradientClippingConfig>,
}

impl TrainingConfig {
    fn init_optimizer(&self) -> ModuleOptimizer {
        let optimizer = self.optimizer.init();
        match &self.grad_clipping {
            Some(clipping) => optimizer.with_grad_clipping(clipping.init()),
            None => optimizer,
        }
    }
}
```

A missing or `null` top-level value disables clipping. The optimizer config ignores the old
nested key, so move it before resuming training. Optimizer state checkpoints require no conversion.

## Optimizer Precision

For an F16 or BF16 model, use `ModuleOptimizer::with_precision` to run optimizer updates in
F32. The [AG News example](https://github.com/tracel-ai/burn/tree/main/examples/text-classification#bf16-training-on-ag-news)
uses this policy with Adam:

```rust
use burn::optim::{AdamConfig, ModuleOptimizer, OptimizerPrecision};
use burn::tensor::FloatDType;

let precision = OptimizerPrecision::new(FloatDType::F32)
    .with_master_weights()
    .with_state_storage(FloatDType::BF16);
let optimizer = ModuleOptimizer::with_precision(AdamConfig::new().build(), precision);
```

The F32 master weight accumulates updates too small to change the model weight in a single
step. Storing Adam’s two moments in BF16 halves their memory between updates compared with
F32. Both settings are optional. By default, each step reads the model weight and the
optimizer manages its own statistics.

`with_state_storage` also accepts a device-supported `QuantScheme`. Use `AdamMomentStorage`
to choose a representation for each moment separately. The portable update restores stored
statistics to the compute dtype and encodes them again after the step. Unless the backend
fuses these operations, they can allocate full-size temporary tensors.

For a single parameter group, pass the policy directly to
`optimizer.with_group(selector, config.build(), precision)`. To also clip that group's gradients,
pass `OptimizerGroupSettings::with_precision(precision).with_grad_clipping(clipping)` as the
third argument.

The policy applies at the optimizer step. If gradients need F32 range across
microbatches or devices, cast each contribution before summing. With `step_multi`, only
`GlobalNorm` automatically widens F16 contributions before the sum.

## Optimizer State and Records

State belongs to the optimizer and is stored per parameter. Adam, for example, records first- and
second-order momentum tensors and a step counter. `ModuleOptimizer` lazily creates this state on the
first update.

The state can be checkpointed as an `OptimizerRecord`:

```rust, ignore
optimizer.save("optimizer")?;
let optimizer = AdamConfig::new().init().load("optimizer")?;
```

An optimizer record is keyed by `ParamId`. It contains named tensor leaves, typed scalar leaves, the
tensor rank, and the parameter path used to restore parameter-group routing. Each parameter’s
optimizer state is restored directly on the device that applies its first update. With
`step_multi`, this is the device selected to accumulate that parameter’s gradients. The update
device must support the recorded representation. A new checkpoint includes any state still
waiting for an update. The `Learner` handles checkpoints when checkpointers are enabled.

Resume from model and optimizer checkpoints saved at the same step, using the same parameter
groups, optimizer, and precision policies. Master weights are saved in the optimizer checkpoint.
Keep the parameter paths in the record so path-based selectors can route each parameter
to its original group.

`try_load_record`, `load`, and `from_bytes` validate the structure of recorded components and
preserve saved dtypes. With an explicit precision policy, a parameter with no statistic
fields starts with fresh statistics, even if a master weight is present. Use `load_record`
for partial imports of compatible state. Changing storage policies requires a separate conversion.

`Learner::load_model` preserves optimizer state. If you replace model weights independently,
call `learner.load_optim(OptimizerRecord::default())` before the next update to clear old
master weights and statistics. In a custom loop, call `optimizer.reset_state()` instead.

See [Record](./record.md) for the common save, load, and in-memory byte APIs.

## Implementing an Optimizer

Optimizer authors implement the per-tensor `Optimizer` trait. Its associated state is generic over
the parameter rank and implements `RecordState`:

```rust, ignore
use burn::{
    optim::{LearningRate, ModuleOptimizer, Optimizer, RecordState},
    tensor::{Device, Tensor},
};

#[derive(Clone)]
pub struct MySgd;

impl Optimizer for MySgd {
    type State<const D: usize> = ();

    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        _state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        (tensor - grad.mul_scalar(lr), None)
    }

    fn to_device<const D: usize>(state: Self::State<D>, _device: &Device) -> Self::State<D> {
        state
    }
}

let optimizer = ModuleOptimizer::from(MySgd);
```

For a stateful optimizer, define a state structure and derive `RecordState`. The derive supports
tensors, optional tensors, vectors of tensors, scalars, and nested state structures:

```rust, ignore
#[derive(RecordState, Clone)]
pub struct MomentumState<const D: usize> {
    velocity: Tensor<D>,
    step: usize,
}
```

The `step` method receives the previous state, if any, and returns the updated tensor and
optional new state. `to_device` moves every tensor in that state to the requested device.
A custom optimizer can keep encoded statistics in its own state and operate on them directly.
To use Burn’s float or quantized storage policies, derive `StateMappable` on the state and
implement `MappableOptimizer` for the optimizer.

### Group updates

Existing implementations of `Optimizer::step` keep working eagerly. Choose one of two
extensions to process parameters together. Both opt in by returning `Some(self)` from
`Optimizer::group_optimizer`.

- Implement `GroupOptimizer::step_group` for updates that depend on several parameters.
  The `GroupUpdate` includes only active parameters, with their effective learning rates,
  clipped gradients and restored state. For example, combine `p.flat_grad().sum()` across
  members and use `group.step_each` with the result. This path runs eagerly and requires native
  optimizer precision. Explicit precision policies wrap the individual `Optimizer::step`.
- Implement `PreparedOptimizer` for an update that shares host arithmetic across parameters.
  Burn supplies the group implementation, caches the values by learning rate and completed
  update count during the module walk, and skips parameters without gradients.

For a prepared optimizer, delegate `Optimizer::step` to
`self.step_prepared(lr, tensor, grad, state)`. Choose a `Step` type for the values you
want to share. Adam uses `AdamStep` to keep the learning rate, bias correction scale
and adjusted epsilon together. An optimizer that only scales the learning rate by
the inverse square root of the update number can use a single value.

```rust,ignore
type Step = LearningRate;

fn prepare(&self, lr: LearningRate, update: usize) -> Self::Step {
    lr / (update as f64).sqrt()
}
```

In `apply`, use the prepared rate with `tensor - grad.mul_scalar(*rate)`.
Advance the parameter's count and return its updated state. Implement `time` to read that
count. If a parameter misses an update, its count stays unchanged. On the next step Burn
prepares separate values for parameters with different counts.
