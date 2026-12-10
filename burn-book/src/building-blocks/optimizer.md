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
before the optimizer update. Pass `None` for clipping in each `with_group` call when using `GlobalNorm`.
Combining it with explicit group clipping panics during configuration in either builder order.

For per-parameter clipping, `Norm` limits each gradient tensor's norm independently and `Value`
clips its individual elements. Set these with `with_grad_clipping` for the fallback group or
with `with_group` for a specific group.

`GlobalNorm` accepts floating-point gradients, including adapter gradients when fine-tuning a
frozen quantized model. A manually supplied quantized gradient causes the step to panic.
For `step_multi`, each parameter's running sum must fit in F32 (F64 for F64 gradients).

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

For an F16 model, Adam's second moment and its epsilon can both round to zero. Choose the
dtype of the optimizer equation on an `OptimizerGroup`. By default, each optimizer retains its
own state representation. This group evaluates AdamW in F32 and stores its moments in BF16
between updates.

```rust,ignore
use burn::optim::{AdamWConfig, ModuleOptimizer, OptimizerGroup, OptimizerPrecision};
use burn::tensor::FloatDType;

let precision = OptimizerPrecision::new(FloatDType::F32)
    .with_state_storage(FloatDType::BF16)
    .with_master_weights();
let adamw = AdamWConfig::new().with_epsilon(1e-8).build();
let group = OptimizerGroup::new(adamw).with_precision(precision);
let mut optimizer = ModuleOptimizer::from(group);
```

By default, AdamW reads the F16 weight from the model on every step, so an update that rounds
back to the same F16 value is lost. With `with_master_weights()`, AdamW keeps an F32 copy for
the next step and writes the result back to the model in F16. This lets small updates accumulate.

Use `with_weight_storage(policy)` for a custom `WeightStorage` implementation. For example, a
policy can save just the rounding error alongside each model weight. Resume with matching model
and optimizer checkpoints. Call `reset_state` if you replace model weights independently.

These policies operate on floating-point model parameters and require device support for the
selected dtypes. Storing Adam's two moments in BF16 uses 4 bytes per parameter between updates,
compared with 8 bytes in F32. Master weights use additional memory. Integer counters retain
their types.

The portable update casts the stored moments to the compute dtype, updates the weight and
moments, then casts the moments back for storage. A backend can fuse these casts with the
update arithmetic. When they execute separately, the update can allocate full-size temporary
tensors in the compute dtype. Peak memory and step time therefore depend on the backend.

Pass an `OptimizerGroup` to `ModuleOptimizer::from` for the fallback group or to `with_group`
for selected parameters. Both methods also accept a bare optimizer. Configure clipping with
`ModuleOptimizer::with_grad_clipping` or the clipping argument to `with_group`.
The compute dtype applies to the optimizer update. `GradientsAccumulator` sums microbatches
in the incoming gradient dtype, as does `step_multi` across devices without global norm clipping.
F16 sums can therefore overflow before an F32 update. Cast contributions to F32 before
accumulating when those sums need the wider range. Module-wide norm clipping uses
one coefficient for all accumulated gradients. If a group requests F64 or a gradient uses F64,
Burn computes the coefficient in F64 on a participating device that supports it. F32-only devices
round that coefficient to F32. For a group with an explicit precision policy, per-parameter
`Value` and `Norm` clipping use F64 if the incoming gradient or the selected compute dtype is
F64, and F32 otherwise. The clipped gradient is rounded once to the group's compute dtype as it
enters the optimizer update.

### Choosing storage per statistic

Adam and AdamW share `AdamMomentStorage`. Give it the codecs for the first and second moments.
The AMSGrad maximum uses the second codec by default. Use `with_maximum` when it needs its own
representation. This example quantizes the first moment in blocks of 32 and keeps the second in F32.

```rust,ignore
use burn::module::ParamGroup;
use burn::optim::{
    AdamConfig, AdamMomentStorage, AdamWConfig, ModuleOptimizer, OptimizerGroup, OptimizerPrecision,
};
use burn::tensor::{
    FloatDType,
    quantization::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype},
};

let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::Native)
    .with_levels([BlockScale::per_block([32], ScaleDtype::F32)]);
let moments = AdamMomentStorage::new(scheme, FloatDType::F32);
let precision = OptimizerPrecision::new(FloatDType::F32).with_state_storage(moments);
let adam = OptimizerGroup::new(AdamConfig::new().build()).with_precision(precision);
let adamw = OptimizerGroup::new(AdamWConfig::new().build())
    .with_precision(precision.with_master_weights());
let optimizer = ModuleOptimizer::from(adam)
    .with_group(ParamGroup::from_path("encoder.weight"), adamw, None);
```

Pass `scheme` directly to `with_state_storage` to apply it to all floating statistics.
Choose a scheme supported by the device and the shapes in the parameter group. For example,
the block above requires the trailing dimension to be divisible by 32. Empty statistics stay
in the compute dtype.

Quantized statistics retain their representation between updates and in checkpoints. For stock
AdamW, the portable path decodes each quantized moment for the update, then computes fresh
scales and quantizes the updated moment. Selecting a `QuantScheme` alone does not guarantee
a fused GPU kernel that performs all three operations a block at a time. Budget for
compute-dtype temporaries on this path.

To supply your own format, implement `StatisticCodec`. Its `encode` method receives a
floating-point tensor. Its `decode` method reconstructs the original shape in the requested
compute dtype. A custom encoded record can hold integer codes and per-block scales. Derive
`RecordState` and `StateMappable` on the record so Burn can checkpoint it and move its leaves
between devices.

Pass the same codec to `AdamMomentStorage::new(my_codec, FloatDType::F32)` for Adam’s first
moment or to `AccumulatorStorage::new(my_codec)` for AdaGrad’s sum of squared gradients.
The built-in AdaGrad policy keeps the native `lr_decay.time` and `lr_decay.sum` field paths.
To resume a checkpoint written by a custom whole-record policy with different paths, load it
with that policy. See the
[downstream codec example](https://github.com/tracel-ai/burn/blob/main/crates/burn-optim/tests/state_storage.rs).

For a custom optimizer that embeds either component, its `OptimizerStateStorage` policy can
call `encode` and `decode` directly on the corresponding storage adapter.

A custom optimizer can keep its own encoded state with the default policy. Burn prepares
the weight and gradient in the compute dtype. The optimizer receives its own state on the next
step and moves it between devices with `Optimizer::to_device`. For example, a custom update kernel can read momentum codes and
scales directly, decode one block at a time, and write the updated codes and scales while the
policy manages F32 master weights. Resume this policy from statistics in the optimizer’s native
representation. Use the matching storage policy for externally encoded statistics.

```rust,ignore
use burn::optim::{ModuleOptimizer, OptimizerGroup, OptimizerPrecision};
use burn::tensor::FloatDType;

let precision = OptimizerPrecision::new(FloatDType::F32).with_master_weights();
let group = OptimizerGroup::new(my_optimizer).with_precision(precision);
let optimizer = ModuleOptimizer::from(group);
```

Resume from a matching model checkpoint with the same group definitions and storage policy.
Checkpoints persist the stored tensors in their actual dtypes and include any master weights.
The update device must support these representations. Float and native quantized tensor mappers
preserve the original record names, so an ordinary checkpoint can seed their statistics and
the model can supply the initial master. When changing a built-in optimizer’s compute dtype
with default state storage, use `load_record` to convert compatible statistics. Checked resume
requires their saved dtype to match the update dtype. Importing into a bare optimizer also
discards auxiliary weights. Burn's built-in optimizers read compatible floating statistics in
the parameter's update dtype, decoding native quantized tensors on import. A custom optimizer receives its native tensor dtypes by default.
A parameter whose expected floating statistic contains custom integer codes starts fresh when the
receiving optimizer lacks its decoder.
For a custom codec, include any scales, layout information, and format version needed to
interpret its payload in its checkpoint record. Give a transformed statistic a distinct record
field or validate its format identifier on load. A bare optimizer will interpret an ordinary
floating tensor under `moment_2` as the second moment, even if a custom codec stored its square root there.

### Choosing weight storage

A `WeightStorage` policy reconstructs a parameter from the model weight and its optional saved
record. After the equation runs, the policy receives the unrounded update and returns both the
weight in the model dtype and the record for the next step. The optimizer checkpoint stores this
optional record under `<param_id>.__precision.weight_aux`. It can hold a full master weight or a
custom correction. If the checkpoint has no auxiliary fields, the policy starts from the model
weight. If it has no statistic fields, the optimizer receives `None` on its next step.
To resume training, load model and optimizer records from the same step with the same weight policy. Derive `RecordState` and
`StateMappable` on a custom auxiliary record. Use `DirectWeights` or
`FullMasterWeights` directly when a custom policy delegates to the built-in behavior. The
[downstream weight policy example](https://github.com/tracel-ai/burn/blob/main/crates/burn-optim/tests/weight_storage.rs)
shows how a narrower correction preserves updates that would otherwise round away.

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

Use `ModuleOptimizer::try_load_record` to check an in-memory record before resuming. The file and
byte loaders also check the record. Optional components are identified by their saved tensors
and scalars. A wholly absent component resumes as `None`. If any of its fields are present,
checked resume requires the component to decode. Use `ModuleOptimizer::load_record` to reuse
compatible state from a partial record.
Parameters whose state cannot be reconstructed start with fresh statistics on their next update.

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

The `step` method receives the previous state, if any, and returns the updated tensor and optional
new state. A custom optimizer can keep its own encoded tensors in `State<D>` and supply
its own update, including a backend extension that operates on those tensors directly.
`to_device` moves every tensor held by the state to the requested device.

To apply one dtype or quantization scheme to the floating statistics of a custom optimizer,
derive `RecordState` and `StateMappable` on its state, including nested structs. Dtype storage
casts floating-point statistics and preserves integer and boolean tensors. Implement
`MappableOptimizer` and delegate `map_state` to `state.map_tensors(mapper)`. For these storage
policies the group passes the parameter, gradient, and restored floating statistics to
`Optimizer::step` in the selected compute dtype. If the optimizer normally promotes its inputs,
implement `without_default_precision` to let the group's explicit policy choose the dtype.
