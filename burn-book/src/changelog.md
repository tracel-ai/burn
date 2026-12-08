# Changelog

Changes for the next release. For published releases, see
[GitHub Releases](https://github.com/tracel-ai/burn/releases).

## Unreleased

<!-- Keep subject groups stable and feature subsections alphabetical within each group.
See CONTRIBUTING.md#changelog for entry guidance. -->

### Runtime and backends

#### Backend extensions

Backend extensions run on the remote backend without handwritten remote code: listing `Remote`
beside `Fusion` in `#[backend_extension]` generates the client, which sends each call as a custom
operation's IR, and `<Trait>Handlers::register` for the server's `CustomOpRegistry`. Ordinary
arguments that are not primitives take `#[fusion(scalar = .., decode = ..)]`, and extension values
opt in with `#[extension_type(fusion, remote)]`. `CustomOpRegistry::try_register` refuses a
handler from another `HandlerSource` under an id already taken.
([#6308](https://github.com/tracel-ai/burn/pull/6308))

**API migration:** a `#[backend_extension]` Fusion operation's default id is now
`"Trait::method"` instead of the method name, so two traits' same-named methods no longer share
an id. A custom optimizer matching a default id must match the new one, or the method can keep its
old id with `#[fusion(id = "method")]`. An extension listing both `Fusion` and `Remote` now
generates its `BackendRouter<_>` implementation, so a handwritten `impl Trait for BackendRouter<_>`
conflicts with it (E0119); delete the handwritten one.
([#6308](https://github.com/tracel-ai/burn/pull/6308))

- Backend extensions run on a sharded compute device: list `ShardedCompute` beside `Fusion` in
  `#[backend_extension]` and pass the handlers with `ShardOptions::with_custom_ops`. A custom op
  gathers its inputs, unless a `CustomOpRule` splits it like a built-in op of a given kind or runs it
  once over every member through a `CollectiveOpRegistry` handler. `ShardedComputeDevice::members`
  lists the members' devices, for an extension that checks what their hardware supports.
  ([#6395](https://github.com/tracel-ai/burn/pull/6395))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- **Breaking (experimental):** `ShardedComputeDevice::with_member_settings` and
  `DispatchDevice::shard` take the device's custom ops: pass `ShardCustomOps::default()` for none.
  `ShardError` has a new `CustomOpsBackend` variant.
  ([#6395](https://github.com/tracel-ai/burn/pull/6395))

- A `CustomOpRule` can plan `CustomOpPlan::Sharded`, naming each input's and output's sharding,
  so each member runs the op's own handler on its shards: an op that runs per head, or has
  several outputs, stays split without a collective handler. `ShardedComputeDevice::num_members`
  counts its members whichever backend they run.
  ([#6404](https://github.com/tracel-ai/burn/pull/6404))

- `cat` along a dim its inputs are not split on keeps their split on a sharded compute device, and
  partial sums stay partial, instead of gathering every input.
  ([#6404](https://github.com/tracel-ai/burn/pull/6404))

- `select` along a dim its input is not split on keeps the split on a sharded compute device,
  instead of gathering the input.
  ([#6572](https://github.com/tracel-ai/burn/pull/6572),
  [#6577](https://github.com/tracel-ai/burn/pull/6577))

- On a sharded compute device, `flip`, `pad`, `unfold`, `cross`, `grid_sample_2d` and the sort,
  top-k and max/min-dim ops that return indices keep their first input's split of a dim they do
  not read whole, instead of gathering their inputs. `gather` and `scatter` keep a split of any
  input along a dim they do not index, where every input has the same length, and `select_assign`
  one of its tensor or values. `gather_nd` and `scatter_nd` keep a split of a dim the index tuples
  do not address.
  ([#6576](https://github.com/tracel-ai/burn/pull/6576))

- On a sharded compute device, a quantized tensor whose scales are all per block stays split
  through `reshape`, `swap_dims`, `permute`, `flip`, `gather`, `select`, `slice` and `expand`
  wherever the split gives each member whole blocks and packed words, instead of landing whole.
  `quantize` keeps its input's split when its scales have exactly the block grid's shape, each
  member quantizing its own blocks. Those ops still land a tensor with a per-tensor or global
  scale whole, as do other ops with a quantized output.
  ([#6577](https://github.com/tracel-ai/burn/pull/6577))

- A sharded compute device logs at debug level each op that sends part of an input between
  members. `ShardOptions::with_strict_gathers` fails an op that would gather a split input, so a
  test or benchmark catches an op that lost its split.
  ([#6612](https://github.com/tracel-ai/burn/pull/6612))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- **Breaking (experimental):** `ShardedComputeDevice::with_member_settings` and
  `DispatchDevice::shard` take a `SplitGathers`: pass `SplitGathers::Allowed` to gather as before.
  `ShardingError` has a new `SplitGathered` variant.
  ([#6612](https://github.com/tracel-ai/burn/pull/6612))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- On a sharded compute device, pools, `interpolate`, convolutions and their gradients keep a split
  of the batch or the channels instead of gathering their inputs, and `unfold4d` one of the batch.
  `batch_norm` keeps any split of its input, and `layer_norm` one of any dim it does not normalize.
  A convolution can split its output channels. Without a bias it can also sum over split input
  channels.
  FP16 and BF16 convolutions and their gradients keep the dimension they sum over whole.
  Grouped convolutions split only along the batch.
  `embedding` and its gradient keep a split of the indices or of the table's columns. An FP16 or
  BF16 gradient gathers a split of the indices. Splits of spatial dims still gather, as do
  deformable convolutions and CTC loss.
  Exhaustive matches on `burn_shard::OpKind` must handle `Spatial`, `PerChannel`, `Embedding`,
  `EmbeddingBackward` and `Conv`.
  ([#6601](https://github.com/tracel-ai/burn/pull/6601))

#### Compilation and autotuning

- Include the preceding `CompileOnly` pass's statistics in the following
  `CompileAndAutotune` pass on CubeCL backends, so deferred completions appear in its snapshot.

- CubeCL autotuning orders its candidates by the time each kernel's estimate predicts on the
  device's measured peaks, and stops a race once ten candidates were measured and twenty more in a
  row failed to beat the fastest, so large tables such as matmul and attention measure a fraction
  of their candidates. Saved autotuning results are tuned again once.
  ([#6644](https://github.com/tracel-ai/burn/pull/6644))

- Compile autotuning candidates in parallel, including CUDA binary assembly, to reduce startup time.
  ([#5996](https://github.com/tracel-ai/burn/pull/5996),
  [#6074](https://github.com/tracel-ai/burn/pull/6074))

- Reuse compiled CPU kernels across process runs when persistent compilation caching is enabled.
  ([#6099](https://github.com/tracel-ai/burn/pull/6099))

- Share autotuning results across devices with the same hardware. Previously saved per-device
  results are tuned again once. ([#6150](https://github.com/tracel-ai/burn/pull/6150))

- Stop dumping LLVM compiler IR into normal experiment logs, reducing compilation overhead and log
  size. ([#6188](https://github.com/tracel-ai/burn/pull/6188),
  [CubeCL #1895](https://github.com/tracel-ai/cubecl/pull/1895))

- Fix compiler simplifications that changed NaN and signed-zero results, and invalid fused
  multiply-add generation for complex types. ([#6161](https://github.com/tracel-ai/burn/pull/6161))

- Fix half-precision `tanh` compilation with CUDA toolkits older than 12.8.
  ([#6188](https://github.com/tracel-ai/burn/pull/6188),
  [CubeCL #1856](https://github.com/tracel-ai/cubecl/pull/1856))

#### Compute environments

A `ComputeEnvironment` holds the kernels a device's work compiles and the answers its autotune
measures, so a later run reuses them: created, forked, loaded from a saved bundle, merged, activated
and saved on any device that reaches its storage, a remote server's included.
([#6335](https://github.com/tracel-ai/burn/pull/6335),
[#6373](https://github.com/tracel-ai/burn/pull/6373))

- `ComputeEnvironment::prune` removes the compiled kernels the work never loaded: those only an
  autotune race loaded and those another executable compiled, with the build records
  `PruneOptions::records` does not keep (`RecordPruning::RemoveAll` by default). Every kernel the
  work loaded stays, with the autotune answers; prune from the executable that runs the
  environment. A remote device prunes on its server, so remote clients and servers must be
  upgraded together (protocol version 14).
  ([#6472](https://github.com/tracel-ai/burn/pull/6472))
- A saved `EnvironmentBundle` says what it is without being loaded, through `ReadBundle` (with the
  `persistence` feature): `EnvironmentBundle::read` opens a saved file and holds it, and
  `describe` reads, in one opening of the file, a `BundleDescription` of its name, when it was
  saved, the `BuildStamp` of the executable that saved it (compared with `BuildStamp::current()`)
  and an `EnvironmentSummary` of its kernels, autotune answers and records; `name`, `saved_at`,
  `saved_by` and `summary` are views of it. Each fails with `EnvironmentError`, never a panic.
  `ComputeEnvironment::save_named` names the bundle, and `ComputeEnvironment::summary` counts an
  environment as it stands, without saving it and without waiting on queued work: work not yet
  executed is not counted, and an environment keeps every autotune answer, so one to a candidate
  list no tuner runs any more still counts. The `persistence` feature of `burn-tensor` now links
  the environment database engine on its own.
  **Breaking:** `Backend::environment_save` takes `SaveOptions`, and backends gain
  `environment_summary`; `SaveOptions` and `PruneOptions` are non-exhaustive, built with `new()`
  and a setter per option. A remote device saves and counts on its server, so remote clients and
  servers must be upgraded together (protocol version 14).
  ([#6485](https://github.com/tracel-ai/burn/pull/6485),
  [CubeCL #2144](https://github.com/tracel-ai/cubecl/pull/2144))
- `Device::hardware_identities` names the hardware a device's tunes hold for, as its autotune tables
  are named: every member's on a sharded compute device, and the server's on a remote one.
  **Breaking:** `CubeCapabilities` gains `hardware`. Remote clients and servers must be upgraded
  together (protocol version 17).
  ([#6667](https://github.com/tracel-ai/burn/pull/6667))
- `ComputeEnvironment::save_used_tunes` saves only the tunes the executable's work used, as their
  tables store them, with no kernel and no record: another environment brings them in with
  `merge_bundle`, and the same work on the same hardware there loads their picks instead of
  measuring them. A save where the work used none fails with `EnvironmentError::NoTunesUsed`.
  `PruneOptions::tunes` with `TunePruning::KeepUsed` also removes the tunes the work did not use
  (`TunePruning::KeepAll` by default).
  ([#6667](https://github.com/tracel-ai/burn/pull/6667),
  [CubeCL #2351](https://github.com/tracel-ai/cubecl/pull/2351))

#### CubeK tile kernels

- Run matmul, fused matmul and attention on CubeCL backends through CubeK's tile routines, chosen
  by Burn's CubeCL backend autotuners or, without the `autotune` feature, by CubeK's rules. Quantized
  matmul inputs are read packed where the routines can, and dequantized first elsewhere. Attention takes a bool mask,
  a custom scale and both causal alignments; an additive bias or a softcap runs the decomposed
  attention. Without `autotune`, a fused matmul runs its matmul and element-wise block as separate
  kernels. The multi-level matmul and flash attention paths are removed with the experimental
  `tile-kernels-only` feature. Migration: `MatmulStrategy::Cube` now names CubeK's rule-based
  choice; `AttentionStrategy` keeps only `Autotune` and `Fallback`, and `attention` returns the
  tensor rather than a `Result`; `matmul_autotune`, `flash_attention` and
  `flash_unsupported_options` are gone (use `matmul` and `attention`).
  ([#6193](https://github.com/tracel-ai/burn/pull/6193),
  [#6199](https://github.com/tracel-ai/burn/pull/6199),
  [#6246](https://github.com/tracel-ai/burn/pull/6246),
  [#6273](https://github.com/tracel-ai/burn/pull/6273)) [@louisfd](https://github.com/louisfd)
- Read a quantized matmul input with a per-tensor scale (NVFP4) packed instead of dequantizing it
  first, also through a transposed view, as a tied embedding reaches the vocabulary head. The fused matmul runs a matmul's element-wise tail in the product's kernel when the
  product is reshaped before the tail reads it, as a projection that flattens its batches into
  rows does, and when an operand is stored in tiles. ([#6440](https://github.com/tracel-ai/burn/pull/6440)) [@louisfd](https://github.com/louisfd)

#### Device descriptions and measurements

**Breaking:** What a device is and what it measures are `Backend` methods in Burn's own types, so a
remote device answers them from its server. `Device::description()` states what the driver says
without opening the device; `measure_telemetry()`, `measure_memory()` and `measure_peaks(&keys)`
run something — read the card's counters, look through the allocator, launch probes. A cubecl
device's features, limits and compile target are `Device::capabilities()`, answered by the server
for a remote device.

```diff
-device.memory_pool_usage()  /  device.memory_pool_report()
+device.measure_memory()       // .usage, .pools
-device.memory_capacity()
+device.description()          // .max_memory
-device.performance_stats(&[ThroughputKey { mode: ThroughputMode::memory(MemoryAccess::Copy) }])
+device.measure_peaks(&[PeakKey::Memory(MemoryAccess::Copy)])   // Peak { per_second }
-device.identity()
+device.capabilities()         // .properties.identity
```

Third-party backends replace `memory_pool_report`, `memory_pool_usage` and `memory_capacity`
with `measure_memory`, and may implement `device_description`, `measure_telemetry` and
`measure_peaks`.

- Report the runtime-stated capacity in bytes for workload sizing, now
  `Device::description()`'s `max_memory`. The value is distinct from currently free memory;
  backends without a reported capacity return `None`. ([#6250](https://github.com/tracel-ai/burn/pull/6250))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- `Device::measure_link(&to, &sizes)` measures the peak throughput of the link from one device to
  another for each transfer size, as `measure_peaks` does for a device's own peaks. Two devices of
  one server run their backend's link probe there; between two servers, the target times its
  downloads from the source. `PeakError::Transfer` reports a transfer the probe lost.
  ([#6551](https://github.com/tracel-ai/burn/pull/6551))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- `Device::measure_host_link(transfer, &sizes)` measures the peak throughput of the link between
  the calling process and a device for each transfer size, as a `HostTransfer::Upload` or a
  `HostTransfer::Download`. A remote device's client times it over the network, until the server
  holds an upload on its device; local backends report it unsupported for now.
  ([#6560](https://github.com/tracel-ai/burn/pull/6560))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

#### Device transfers

- Fix concurrent CUDA transfers between devices returning another transfer's data or deadlocking.
  ([#6008](https://github.com/tracel-ai/burn/pull/6008))

- Fix CPU and WGPU reads on one stream returning a tensor's old values while another stream's
  in-place write to it was still queued. ([#6332](https://github.com/tracel-ai/burn/pull/6332),
  [CubeCL #2002](https://github.com/tracel-ai/cubecl/pull/2002))

- Fix bool `to_device` between backends panicking when the target uses a different bool storage,
  such as Flex to CUDA or Vulkan. Transfers preserve source bool storage when supported by the
  destination and otherwise use its configured bool storage. CubeCL converts on a device that
  supports both representations and normalizes every nonzero true value to 1. Fusion and remote
  transfers report the resulting storage dtype.
  **Breaking for third-party backends:** `BoolTensorOps::bool_to_device` and
  `MultiBackendBridge::change_backend_bool` now take an `out_dtype: BoolDType` argument.
  `RouterChannel::change_client_backend` takes a destination `DType`. Resolve the destination
  storage at the caller and forward it through wrappers to avoid intermediate conversions.
  ([issue #6389](https://github.com/tracel-ai/burn/issues/6389),
  [issue #6391](https://github.com/tracel-ai/burn/issues/6391))

#### Device-time instrumentation

`burn-instrument` and `#[compute]` annotations measure device time by model component. Measurement
files and reports can be analyzed without a runtime. Enable Burn's `instrument` feature to profile
built-in layers without adding annotations; annotations compile away when the feature is disabled.
Reports also include the measured cost of a kernel launch.
([#6131](https://github.com/tracel-ai/burn/pull/6131),
[#6143](https://github.com/tracel-ai/burn/pull/6143),
[#6165](https://github.com/tracel-ai/burn/pull/6165),
[#6201](https://github.com/tracel-ai/burn/pull/6201))
[@nathanielsimard](https://github.com/nathanielsimard) [@louisfd](https://github.com/louisfd)

- Improve CUDA kernel timing by excluding host resource preparation, and correct GPU bandwidth
  probes that could overestimate throughput by repeatedly reading cached data.
  ([#6193](https://github.com/tracel-ai/burn/pull/6193),
  [CubeCL #1914](https://github.com/tracel-ai/cubecl/pull/1914),
  [CubeCL #1915](https://github.com/tracel-ai/cubecl/pull/1915))
  [@louisfd](https://github.com/louisfd)

- Reports no longer score a component that is only partly fused, such as a layer projection that
  ran alone in one layer and fused with the residual add in the others; its row reads
  `partly fused ↓` instead of a percentage far past the peak. `FusedElsewhere::contains` is replaced
  by `share`, which returns a `FusedShare`. ([#6222](https://github.com/tracel-ai/burn/pull/6222))
  [@nathanielsimard](https://github.com/nathanielsimard)

- `Report::components` and `Report::unclaimed` return each component as the report's table reads
  it — its path, its time, its share of the work (a `WorkShare`) and of the host, how much of it
  fused elsewhere, its score and floor — and each kernel under the name the table prints, so a
  front door can lay a report out its own way. A component whose work all fused elsewhere reads
  no time or share, as the table prints `fused ↓`. The table is printed from the same readings.
  ([#6260](https://github.com/tracel-ai/burn/pull/6260))
  [@nathanielsimard](https://github.com/nathanielsimard)

- A sharded compute device whose members fuse is instrumented on every member: each kernel is
  recorded under its component and the run reads fused. `DispatchDevice::fusion_worker` is replaced
  by `fusion_workers`, one id per member.
  ([#6430](https://github.com/tracel-ai/burn/pull/6430))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- `Breakdown::per_member` holds each member's device and idle time on a sharded compute device,
  and the time of kernels that ran on no member's device. Its report prints them, and the clean run
  beyond the slowest member's kernels, in place of a host split.
  ([#6430](https://github.com/tracel-ai/burn/pull/6430))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- `PerMember::collectives` counts the collectives a sharded compute device ran, by operation, path
  and size, with each member's part time and exposed time (`CollectiveTime`). Kernels are placed on
  the member whose device ran them, so a sharded compute device whose members do not fuse is timed
  per member too; `DispatchDevice::member_ids` names the members' devices.
  ([#6527](https://github.com/tracel-ai/burn/pull/6527))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- `Instrument::for_devices` times work that runs on several devices in turn, such as a model split
  by layers, with each device a member of `Breakdown::per_member`. `PerMember::schedule` says
  whether members worked at once or in turn, and the report sums members in turn.
  `DispatchDevice::shard_member_ids` is replaced by `member_ids`, which also yields a cubecl
  device's own id.
  ([#6632](https://github.com/tracel-ai/burn/pull/6632))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- A sharded compute device is measured at its lead, its first member, on the assumption that its
  members are one hardware: `Peaks::new` probes the lead, and `Kernel::members` and
  `Kernel::member_launches` keep each member's part of a kernel's time and launches.
  `#[compute(bounds = ...)]` is priced for the lead's share too, where `tensor_dims` and
  `tensor_bytes` read the lead's shards (`pricing_lead` says which share is priced), and
  `Tensor::shard_dims` reads every member's. A report times each component on the lead and holds it
  to its lead's floor; one whose bounds read no shape through `tensor_dims` and never call
  `pricing_lead` is left unscored there.
  `tensor_bytes` counts a quantized tensor as its layout stores it, padded words and every scale
  included.
  ([#6651](https://github.com/tracel-ai/burn/pull/6651))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- `Breakdown::reshardings` names the ops behind a run's collectives on a sharded compute device:
  each op that asked for an input in another sharding, with the two shardings, how many times and
  the bytes.
  **Breaking:** Add `reshardings: Vec::new()` to existing `Breakdown` struct literals. Rerun
  measurements saved with version 8 or earlier to read them with the version 9 reader.
  ([#6612](https://github.com/tracel-ai/burn/pull/6612))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- The backward is timed by component: each kernel of a backward is recorded under the components
  its forward operation ran in, nested below the component open around the backward, instead of
  all under that one. `#[compute(backward = ...)]` declares the floor of a component's backward,
  written as `bounds` is; without it, the floor is derived from the forward's bounds
  (`Bounds::backward`). `gradient_bytes` reads whether autodiff computes a tensor's gradient, so
  a backward floor counts only those. The projection, convolution, normalization, pool and
  interpolation layers declare theirs: a frozen weight or an input that needs no gradient lowers
  it. A forward that checkpointing recomputes counts toward the backward step that needs it.
  ([#6713](https://github.com/tracel-ai/burn/pull/6713))
  [@Charles23R](https://github.com/Charles23R)

- `burn_autodiff::scope` lets a profiler place each backward step in the scope its forward
  operation was recorded in: an installed `ScopeCapturer` captures a `StepScope` as each operation
  is recorded, and its `StepPlacer` enters that scope before each step of a backward runs.
  ([#6713](https://github.com/tracel-ai/burn/pull/6713))
  [@Charles23R](https://github.com/Charles23R)

#### Flex SIMD operations

- Speed up Flex CPU F32 `exp`, `sigmoid`, and `softmax` with a SIMD `exp` within 2 ulp of libm, and
  run F32/F64 `round`, `floor`, `ceil`, and `trunc` with SIMD rounding. Flex `round` now returns
  `-0.0` for `-0.5` on every layout, as IEEE ties-to-even does. F32 `log`, `tanh`, `erf`, `gelu`,
  and the GELU backward pass also run with SIMD; `log` matches the `libm` crate bit for bit, `tanh`
  is within 2 ulp of libm, and `erf` within 1 ulp. F32 `log1p`, `atanh`, `log_sigmoid`, and the
  log-sigmoid backward pass also run with SIMD; `log1p` and `atanh` match the `libm` crate bit for
  bit. F32 `sin` and `cos` run with SIMD within 2 ulp of libm, and `tan` within 4; `atan`, `asin`,
  and `acos` within 3, 2, and 1 ulp. F32 `atan2` (within 3 ulp) and `hypot` (within 1 ulp) run with
  SIMD on same-shape contiguous operands, and the GELU and log-sigmoid backward passes run in one
  pass. F32 `sinh` and `cosh` run with SIMD within 2 ulp of libm.
  ([#6313](https://github.com/tracel-ai/burn/pull/6313),
  [#6341](https://github.com/tracel-ai/burn/pull/6341),
  [#6345](https://github.com/tracel-ai/burn/pull/6345),
  [#6347](https://github.com/tracel-ai/burn/pull/6347),
  [#6352](https://github.com/tracel-ai/burn/pull/6352),
  [#6353](https://github.com/tracel-ai/burn/pull/6353),
  [#6354](https://github.com/tracel-ai/burn/pull/6354)) [@antimora](https://github.com/antimora)

- Speed up Flex CPU F32 `erf`, GELU, and GELU backward on SIMD targets with hardware fused
  multiply-add. ([#6676](https://github.com/tracel-ai/burn/pull/6676))
  [@Kostyanikov](https://github.com/Kostyanikov)

- Speed up Flex CPU `clamp` and `sign` by letting their loops vectorize, and run F32/F64 `powi`
  with integer exponents other than 0, ±1 and ±2 with SIMD, matching the scalar results bit for
  bit. ([#6351](https://github.com/tracel-ai/burn/pull/6351)) [@antimora](https://github.com/antimora)

#### Flex tensor allocation

- Halve peak memory and speed up Flex CPU `zeros` and `repeat_dim` by allocating the output once.
  ([#6384](https://github.com/tracel-ai/burn/pull/6384))

#### Fusion

- `Fusion::float_from_backend`, `int_from_backend` and `bool_from_backend` wrap a tensor of the
  backend fusion runs on as a fusion tensor, for storage a backend extension builds outside its
  tensor operations.
  ([#6697](https://github.com/tracel-ai/burn/pull/6697))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- Speed up fused concatenation on CubeCL backends by selecting inputs from precomputed segment
  boundaries and reading aligned output vectors from a single input.
  ([#6618](https://github.com/tracel-ai/burn/pull/6618)) [@laggui](https://github.com/laggui),
  [@EthanAlmloff](https://github.com/EthanAlmloff).

- Reduce fusion's CPU overhead by skipping unnecessary reduction-fuser resets.
  ([#6036](https://github.com/tracel-ai/burn/pull/6036)) [@louisfd](https://github.com/louisfd)

- Fix incorrect results and out-of-bounds accesses in fused operations with mixed vector widths,
  including quantized tensors and gather/select autotuning.
  ([#6138](https://github.com/tracel-ai/burn/pull/6138),
  [#6169](https://github.com/tracel-ai/burn/pull/6169),
  [#6091](https://github.com/tracel-ai/burn/pull/6091),
  [#6076](https://github.com/tracel-ai/burn/pull/6076))

- Fix a kernel compilation failure in fused reductions over the last dimension of channels-last
  tensors whose spatial dimensions have size one, such as the output of global pooling.
  ([#6556](https://github.com/tracel-ai/burn/pull/6556)) [@kongxinjun](https://github.com/kongxinjun)

- Fix fusion failures when tensors are dropped on another thread, and report failed transaction
  reads as errors instead of panicking. ([#6086](https://github.com/tracel-ai/burn/pull/6086),
  [#5970](https://github.com/tracel-ai/burn/pull/5970),
  [#5986](https://github.com/tracel-ai/burn/pull/5986))

- Fix a fused segment running entirely unfused when its chunks formed an ordering cycle through a
  re-optimized hole: the repair now opens composed chunks and keeps only fused optimizations whole.
  ([#6570](https://github.com/tracel-ai/burn/pull/6570))

- Fix operations after the first fused run of a segment executing unfused when the segment ends at
  a sync (a read, or a collective on a sharded device): the rest of the segment is now searched for
  fusions too.
  ([#6646](https://github.com/tracel-ai/burn/pull/6646))

- Fusion autotune copies only the handles of the tensors its queue maps, not every live tensor's, so
  a launch that is not yet tuned no longer costs a pass over every live handle.

#### Graph capture

- Add `CaptureScope::input`, `CaptureScope::complete_with`, and `Tensor::capture_id` helpers for
  declaring graph inputs and outputs. ([#5990](https://github.com/tracel-ai/burn/pull/5990))

- Add `Graph::capture_error`, which reports why a graph replays by re-running its closure, for
  example an allocation that grew the memory pool inside the capture window.
  ([#6255](https://github.com/tracel-ai/burn/pull/6255))

- `capture` on a remote device records and replays the graph on the server's device. One session
  captures per server device at a time. A replay that fails is the error of the next read or sync
  on its stream, and a read after a replay returns what that replay wrote.
  ([#6308](https://github.com/tracel-ai/burn/pull/6308))

- `capture` works on a sharded compute device: each member records its own graph, collectives
  included, and a replay launches every member's at once. ([#6429](https://github.com/tracel-ai/burn/pull/6429))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- A capture no longer falls back to re-running its closure when an op wrote in place in one run
  and not the next: CubeCL writes nothing in place while a capture plans or records.
  ([#6579](https://github.com/tracel-ai/burn/pull/6579))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

#### IR backend handles

Backend authors can now derive `burn_ir::IrBackend` when their tensor primitives retain their shape.
Existing `BackendIr` implementations and imports continue to work.

#### Matrix multiplication

- Flex matrix multiplication now preserves empty batch dimensions when broadcasting against a batch
  of size one.

- Fix CubeCL matrix multiplication of one matrix by a batch of single columns, `[1, m, k] @
  [b, k, 1]`, writing the batches over each other. The right-hand side's gradient of such a product
  had the same problem. ([#6643](https://github.com/tracel-ai/burn/pull/6643),
  [#6607](https://github.com/tracel-ai/burn/pull/6607))

- Enable CUDA tensor-core acceleration on Blackwell and Blackwell Ultra GPUs, including B300.
  ([#6161](https://github.com/tracel-ai/burn/pull/6161))

- Improve CubeCL CPU matrix multiplication by selecting tile sizes that fit the vector width
  and using GEMM settings tailored to CPU hardware.
  ([#6177](https://github.com/tracel-ai/burn/pull/6177),
  [#6245](https://github.com/tracel-ai/burn/pull/6245))
  [@Charles23R](https://github.com/Charles23R)

#### Matrix multiplication precision

**Breaking:** Backend implementations and direct callers of `QTensorOps::q_matmul` must now take
an `out_dtype: DType` argument. Pass a floating dtype for a float product or `DType::QFloat(scheme)`
for a quantized product. Routed and fused execution honor the dtype recorded by the caller.
`Tensor::matmul` keeps its existing signature. When propagation is enabled and both operands are
quantized, the right operand supplies the output scheme.
([#6738](https://github.com/tracel-ai/burn/pull/6738))

Matrix multiplication precision is now configurable through `[cubek.matmul].allow_tf32` in
`burn.toml`. Set it to `false` to disable automatic F32-to-TF32 conversion; the default is `true`.
([#6170](https://github.com/tracel-ai/burn/pull/6170))

```toml
# burn.toml
[cubek.matmul]
allow_tf32 = false
```

See [runtime configuration](./advanced/runtime-configuration.md#cubek-matmul-precision) for details.

#### NdArray and LibTorch backend removal

**Breaking:** The deprecated NdArray and LibTorch backends have been removed. Replace `NdArray` or
`Tch` and their feature flags with a supported backend, such as `Flex` for CPU execution.
([#5999](https://github.com/tracel-ai/burn/pull/5999),
[#6009](https://github.com/tracel-ai/burn/pull/6009))

#### WGPU device handling

- Fix incorrect Vulkan results on NVIDIA GPUs caused by shared-memory atomic operations returning
  zero. ([CubeCL #2059](https://github.com/tracel-ai/cubecl/pull/2059)) [@laggui](https://github.com/laggui)

- Report lost WGPU devices instead of hanging during synchronization, and avoid Vulkan loader
  crashes during concurrent device enumeration.
  ([#6008](https://github.com/tracel-ai/burn/pull/6008))

### Distributed execution

#### Distributed collectives

**Breaking:** `distributed::all_reduce` and `CollectiveTensor` have been removed. Use
`Tensor::all_reduce(tensors, op)`, passing all participating tensors together. Only one
`DistributedContext` may be alive per backend in a process.
([#6144](https://github.com/tracel-ai/burn/pull/6144),
[#6183](https://github.com/tracel-ai/burn/pull/6183))

`Tensor::all_reduce`, `reduce_scatter`, `all_gather`, `all_to_all`, and `broadcast` provide
collectives across a group of devices. Reductions support float and integer tensors; gather,
all-to-all, and broadcast also support boolean tensors. Quantized tensors are rejected.
([#6183](https://github.com/tracel-ai/burn/pull/6183))

- Float collectives under autodiff run on the backend's native collective, NCCL on CUDA, with a
  backward of their own, instead of being emulated with tracked transfers between devices. A
  collective's outputs share that backward, so their losses must go through a single `backward`.
  ([#6274](https://github.com/tracel-ai/burn/pull/6274))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- Drain every device's pending fusion work at once before a collective, speeding up
  tensor-parallel decode. ([#6293](https://github.com/tracel-ai/burn/pull/6293))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- Under fusion, a collective the backend runs natively (NCCL on CUDA) is queued as one part on
  each member's own stream instead of waiting for every member first, so the caller keeps queueing
  work while the devices run it. Tensor-parallel decode over four L4 GPUs runs about 1.8x faster.
  A member whose input carries a failure still joins the others, which receive NaN (zeros for
  integers and booleans) in its place. Backend implementors provide
  `FusionBackend::collective_parts`, returning `None` to keep a collective on the caller.
  ([#6421](https://github.com/tracel-ai/burn/pull/6421))

- A collective that CubeCL backends emulate, though the members share a runtime with a
  transport, logs a warning once per collective and reason: a dtype the transport does not
  reduce, an uneven split, or devices out of order. `burn_cubecl::ops::CollectiveTransport::new`
  says how collectives between some devices run: natively, by which library (NCCL or RCCL) and
  reducing which element types, or emulated and why.
  ([#6486](https://github.com/tracel-ai/burn/pull/6486))

- While a CubeCL `CommunicationSkipGuard` holds a member's device, a collective on CubeCL backends
  runs nothing: each member receives a tensor of the shape and dtype it would, whose values are
  wrong. It is for timing a run as if communication were free. `broadcast` still transfers.
  ([#6497](https://github.com/tracel-ai/burn/pull/6497))

- A CubeCL `ExecutionObserver` sees a collective that CubeCL backends emulate as one collective
  over its members, with why it is emulated, and as the parent of the kernels and transfers that
  run it, so a profile can charge them to it. A skipped one is seen as skipped.
  ([#6511](https://github.com/tracel-ai/burn/pull/6511))

#### Distributed data parallel training

- Fix DDP gradient-synchronization hangs across local and remote devices.
  ([#6144](https://github.com/tracel-ai/burn/pull/6144))

- Coordinate DDP batch availability before backward passes and synchronize epoch transitions.
  Workers must yield the same number of training batches; uneven exhaustion now reports an error.
  ([#6184](https://github.com/tracel-ai/burn/pull/6184))

#### Layer parallelism

Models can now be split across devices by layer, enabling training and inference with models that
exceed a single device's memory. The new `LayerParallelism` trait and `DistributedLayeredModel`
wrapper support sequential execution, transferring activations between devices.
`InferencePipeline` streams several batches through such a model with a thread per stage, so the
stages overlap, and `TrainingPipeline` trains it with the GPipe or 1F1B schedule. A signal
passed between layers derives `AutodiffSignal` to train through. `Learner` integration is not
included.
**Breaking:** `LayerParallelism` requires `from_layers`, which rebuilds the model from the
`LayerSequence` that `into_layers` returns.
([#5702](https://github.com/tracel-ai/burn/pull/5702),
[#6277](https://github.com/tracel-ai/burn/pull/6277))
[@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

#### Remote execution

**Breaking:** Remote clients and servers must be upgraded together for the new protocol.
([#6002](https://github.com/tracel-ai/burn/pull/6002),
[#6010](https://github.com/tracel-ai/burn/pull/6010),
[#6144](https://github.com/tracel-ai/burn/pull/6144))

- Support quantized tensors on the remote backend and transfers larger than 1 GiB through segmented
  messages. ([#6010](https://github.com/tracel-ai/burn/pull/6010),
  [#6002](https://github.com/tracel-ai/burn/pull/6002))

- Allow reconnecting after a remote server restart and prevent transfers between independent clients
  from receiving the wrong tensor. Tensors from an ended session remain invalid.
  ([#5951](https://github.com/tracel-ai/burn/pull/5951),
  [#6145](https://github.com/tracel-ai/burn/pull/6145))

- Speed up remote tensor transfers and batched reads.
  ([#5983](https://github.com/tracel-ai/burn/pull/5983),
  [#5989](https://github.com/tracel-ai/burn/pull/5989),
  [#6017](https://github.com/tracel-ai/burn/pull/6017))

- Fix router and remote servers panicking when an integer tensor is cast to another integer
  element type. ([#6308](https://github.com/tracel-ai/burn/pull/6308))

- Fix a HIP worker crashing when a session ends as the process exits.
  ([#6308](https://github.com/tracel-ai/burn/pull/6308))

- A read on a router or remote server of a tensor whose producing work failed reports that failure
  instead of ending the session. ([#6308](https://github.com/tracel-ai/burn/pull/6308))

- Remote and router errors follow the CubeCL and fusion model. On the server, an operation reading
  a failed tensor is skipped and a failed transfer or unknown graph claims
  the tensors it was going to write; a read of one reports the root failure while the session
  keeps running. On the client, a lost connection ends the session instead of panicking inside an
  operation: every later `flush`, `sync` and read reports why as a poisoned device
  (`ExecutionError::is_device_poisoned`), and a `to_device` across it yields a tensor whose read
  reports the same. A sharded compute device's `flush` reports a member's error instead of holding it for `sync`.
  **Breaking:** `RouterClient::flush` returns `Result<(), ExecutionError>`.
  ([#6329](https://github.com/tracel-ai/burn/pull/6329))

- Servers answer device queries registered with `with_device_query`, asked by
  `RemoteDevice::query`. **Breaking:** `ServeError::CustomOpBackend` is renamed `HandlerBackend`,
  as it also covers device queries. ([#6308](https://github.com/tracel-ai/burn/pull/6308))

- Fix a router tensor read that could find its tensor already dropped when another thread gave up
  the tensor's last other handle at the same moment, failing a sharded compute device's read with
  `no entry found for key`. ([#6405](https://github.com/tracel-ai/burn/pull/6405))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- A remote server queues a read in order with the work before it and takes its next request
  without waiting for the copy, so a replayed graph queued after a read starts while the read is in
  flight. A read after a replay returns what that replay wrote.
  ([#6598](https://github.com/tracel-ai/burn/pull/6598))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- A backend panic while a router or remote server submits a read fails that read instead of ending
  the session. ([#6598](https://github.com/tracel-ai/burn/pull/6598))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- Iroh endpoints send segmentation-offloaded (GSO) batches again, now that Iroh 1.6 stops sending
  them after the kernel refuses one. **Breaking:** `RemoteConfig::iroh_segmentation_offload` is
  removed; drop it from code that builds a `RemoteConfig` field by field. An
  `iroh_segmentation_offload` key under `[remote]` in `burn.toml` is ignored.
  ([#6721](https://github.com/tracel-ai/burn/pull/6721))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

#### Sharded compute devices

Experimental: with the `shard` feature, `Device::shard_options(&devices).init()` makes one device
whose tensors are split over `devices` (crate `burn-shard`).

- Each member's shard is made by the caller, where it lives: `Tensor::from_shards(Shards { shards,
  sharding }, &device)` joins one tensor per member, each already on its member's device
  (`Device::shard_members`), and refuses shards that do not make up one tensor with a
  `ShardsError`. `into_shards` gives the `Shards` back. A split's chunks are balanced in member
  order, and `shard::DimSplit` gives each member's range and cuts a `TensorData` to it, so a
  member reading a checkpoint reads only its chunk. The tensor's sharding is read with
  `Tensor::sharding`, and ops move shards between members themselves where their inputs need it. A
  random tensor on a sharded compute device is drawn once and replicated.
  ([#6232](https://github.com/tracel-ai/burn/pull/6232),
  [#6272](https://github.com/tracel-ai/burn/pull/6272),
  [#6397](https://github.com/tracel-ai/burn/pull/6397))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- Attention split on its batch or heads, and `swap_dims`, `permute`, `expand`, `slice` and
  `slice_assign` on a sharded compute device keep their input's split instead of gathering it, so a
  tensor-parallel transformer layer communicates only in its all-reduces.
  ([#6372](https://github.com/tracel-ai/burn/pull/6372))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- An attention over a key/value cache, contiguous or paged, split on its heads keeps the split
  instead of gathering the cache before every call: each member attends its own heads, with the
  lengths and page table whole on every member. Split on the batch, it still gathers.
  ([#6432](https://github.com/tracel-ai/burn/pull/6432))

- Elementwise ops, reductions, and softmax, cumsum, sort and topk on a sharded compute device keep
  their input's split or partial sum where the math allows, instead of gathering it.
  ([#6387](https://github.com/tracel-ai/burn/pull/6387))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- `repeat_dim` on a sharded compute device keeps a split of any dim other than the repeated one,
  instead of gathering its input, so key heads split by member and repeated to the value heads
  they serve stay on their member. ([#6559](https://github.com/tracel-ai/burn/pull/6559))

- A quantized tensor splits over a sharded compute device, its codes and scales cut as they are,
  so a quantized model's weights split for tensor parallelism. A split must give every member whole
  quantization blocks, and whole packed words along the packed axis, which `from_shards` checks. **Breaking:**
  `ShardingError::Quantized` is replaced by `ShardingError::QuantizedSplit`, returned for a split
  that would cut either. Split shards quantized each on their own must share a per-tensor or global
  scale: a read or an op that gathers them otherwise fails with `ShardingError::QuantizedScales`,
  and `DimSplit::whole_data` returns a `Result`. Reading a failed sharded operation returns its
  recorded execution error instead of panicking.
  ([#6396](https://github.com/tracel-ai/burn/pull/6396),
  [#6408](https://github.com/tracel-ai/burn/pull/6408))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- `DimSplit::data_chunks` and `DimSplit::whole_data` cut and join a quantized tensor's stored
  words and scales as bytes, instead of decoding every code and scale and quantizing each chunk
  again, so splitting a quantized checkpoint over a sharded compute device is a copy.
  ([#6528](https://github.com/tracel-ai/burn/pull/6528))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- A quantized tensor moves between two sharded compute devices, its codes and scales unchanged,
  instead of panicking in the router. **Breaking:** `MultiBackendBridge` implementers must add
  `change_backend_quantized`. ([#6474](https://github.com/tracel-ai/burn/pull/6474))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- `Sharding::ReplicatedSplit { dim, groups }` splits a tensor into `groups` chunks, each held by a
  contiguous group of members, for key and value heads that pairs of members share when a model
  has fewer of them than members. The members' order on the device picks the pairs. Attention
  splits its query heads over every member against such keys and values, and the matmul,
  elementwise, layout, reshape and along-dim ops, and reductions over other dims, keep it.
  **Breaking (experimental):** `Sharding` has a new variant, `ShardingError` a new `InvalidGroups`
  variant for groups that do not divide the members or are one or every member,
  `DimShorterThanMembers` is renamed `DimShorterThanChunks`, and its and `QuantizedSplit`'s
  `num_members` field is now `chunks`.
  ([#6418](https://github.com/tracel-ai/burn/pull/6418))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

### Tensors

#### Boolean indexing

- Support all indexing update operations for boolean `scatter` and `select_assign`, and add boolean
  `scatter_nd` and `gather_nd`. `Add`/`Max` use logical OR; `Mul`/`Min` use logical AND.
  **Breaking for third-party backends:** In `BoolTensorOps`, replace `bool_scatter_or` and
  `bool_select_or` with `bool_scatter` and `bool_select_assign`, respectively, accepting an
  `IndexingUpdateOp` argument and implementing each update operation. Implement the new required
  `bool_scatter_nd` and `bool_gather_nd` methods.
  ([#6035](https://github.com/tracel-ai/burn/pull/6035),
  [#6047](https://github.com/tracel-ai/burn/pull/6047))

- Fix boolean `scatter_nd` reductions losing updates on CubeCL backends when indices repeat a
  target; the updates are now applied with atomic stores.
  ([#6215](https://github.com/tracel-ai/burn/pull/6215))

- Fix boolean `gather` and `select` on Flex returning a tensor with `U8` dtype instead of the input's
  boolean dtype, which made later boolean ops on the result panic.
  ([#6456](https://github.com/tracel-ai/burn/pull/6456))

#### Flex32 tensor data

- Preserve the Flex32 dtype during tensor uploads, `TensorData` conversions, and filled-data
  construction. ([#6056](https://github.com/tracel-ai/burn/pull/6056),
  [#6062](https://github.com/tracel-ai/burn/pull/6062),
  [#6069](https://github.com/tracel-ai/burn/pull/6069))

- Fix a dtype mismatch that caused `sort`, `sort_with_indices`, `argsort`, and their descending
  variants to panic on `Flex32` tensors when using the host fallback. Sorted values retain the
  `Flex32` dtype. ([#6624](https://github.com/tracel-ai/burn/pull/6624)) [@tandede](https://github.com/tandede)

- On CubeCL backends, casting between `F32` and `Flex32` now returns the requested dtype in both
  directions. ([#6647](https://github.com/tracel-ai/burn/pull/6647))
  [@laggui](https://github.com/laggui)

#### Grid sampling

- Fix bilinear `grid_sample_2d` on CubeCL backends reading the wrong y coordinates when the grid's
  last dimension is not contiguous, such as a `[N, 2, H, W]` flow field permuted to `[N, H, W, 2]`.

#### Integer arithmetic overflow

- Wrap integer arithmetic on overflow on Flex, as release builds and CubeCL backends already did.
  Debug builds used to panic. This covers `i64` and `u64` `add`, `sub` and `mul` (and their scalar
  forms), `sum`, `sum_dim`, `prod`, `prod_dim` and `mean_dim`; `i64` `mean`, since Flex's `mean`
  accepts only signed integer types; and `cumsum` and `cumprod` for every integer type.
  ([#6455](https://github.com/tracel-ai/burn/pull/6455), [#6481](https://github.com/tracel-ai/burn/pull/6481))

#### Mask filling

- Fix `mask_fill` gradients not being reduced to the input shape when the input is broadcast to a
  larger mask.

#### Pairwise extrema

- `max_pair` and `min_pair` propagate NaN from either operand, including quantized values that
  dequantize to NaN. CubeCL fusion can evaluate each pairwise operation in a single kernel.
  ([#6279](https://github.com/tracel-ai/burn/pull/6279),
  [@b84330808](https://github.com/b84330808))

#### Quantization

- **Breaking:** Remove `burn_std::quantization::pack_i8s_to_u32s`. For manual word packing, pad bytes
  to groups of four and use `u32::from_le_bytes`.
  ([#6118](https://github.com/tracel-ai/burn/pull/6118)) [@onenewcode](https://github.com/onenewcode)

- **Breaking:** Reject malformed quantized `TensorData` during construction and deserialization,
  including payloads missing required padding or scales. Use `try_from_bytes` to handle errors.
  ([#5978](https://github.com/tracel-ai/burn/pull/5978),
  [#6004](https://github.com/tracel-ai/burn/pull/6004))

- Support every symmetric quantization scheme on Flex, including FP8 and FP4, while preserving the
  requested scheme when reading tensor data. E2M1 quantization maps NaN to +6, matching CUDA.
  ([#6004](https://github.com/tracel-ai/burn/pull/6004),
  [#6024](https://github.com/tracel-ai/burn/pull/6024))
  [@ThierryCantin-Demers](https://github.com/ThierryCantin-Demers)

- Run quantized `argmax`, `argmin`, `gather` and `quantize_dynamic` on the backend's own
  implementations through device dispatch instead of dequantizing first.
  ([#6383](https://github.com/tracel-ai/burn/pull/6383))

- Fix `quantize` on CubeCL backends reading flat scales along the wrong axes when the scheme's grid
  of blocks has more than one axis, such as one scale per row: each row now quantizes under its own
  scale. ([#6649](https://github.com/tracel-ai/burn/pull/6649))

- A two-level scheme's coarser level may be any block, not only one scale for the whole tensor,
  such as one `f32` scale a row over MXFP4's `ue8m0` block scales
  (`QuantScheme::mxfp4_row_factored`). Quantizing, dequantizing, saving, loading, transposing,
  reshaping and splitting a quantized tensor carry its grid of coarser scales.
  **Breaking:** the second level of `QuantizationParameters` and of the parameter types behind
  it is renamed `global` to `coarser`, and holds that grid. ([#6668](https://github.com/tracel-ai/burn/pull/6668))

- **Breaking:** a `QuantScheme` states its scale levels in four slots, the innermost first
  (`levels`), and is built with `with_levels([..])`, every level at once:
  `.per_block(size, dtype).per_tensor(F32)` becomes
  `.with_levels([BlockScale::per_block(size, dtype), BlockScale::per_tensor(F32)])`. `per_block`,
  `per_tensor`, `coarser_per_block` and `finest()` are gone; `inner_level` reads the level a
  quantized tensor's scales lie beside. `QuantMode` is gone too: a lookup scheme is an index
  format of its value (`QuantValue::Index4`), and `QuantValue` also names `F32`, `F16` and
  `BF16`, which no quantized tensor holds (`quantizable` refuses them). Saved schemes read back
  unchanged. ([#6668](https://github.com/tracel-ai/burn/pull/6668))

- Add `TensorData::from_quantized_parts` and `QuantizedBytes::from_parts`, which build quantized
data from codes and scales already in their stored encoding, without decoding them.

- **Breaking:** `DataError` has a new `QuantizedParts` variant; an exhaustive `match` on
  `DataError` needs an arm for it.

#### Random operation keys

Random operations now reserve a `RandomKey` when requested, before shard, fusion, or remote queues
execute them. Even a draw dropped before execution consumes one key. Reseeding leaves pending
draws unchanged, and sharded tensors no longer depend on fusion worker scheduling. Seeded sequences change from previous versions; equality across devices
or different shardings is not guaranteed.

Backend implementors must provide `Backend::next_random_key` and accept a `RandomKey` in
`float_random` and `int_random`. Sampling must use only the supplied key, without advancing the
implicit generator. `Tensor::random` and `random_like` reserve keys at the tensor bridge;
direct backend callers must supply a key. Use `RandomKey::split` to derive child keys.
Router clients must also implement `next_random_key`; random-operation IR now carries a key
scalar, so remote clients and servers must be upgraded together (protocol version 14).
Remote clients reserve keys locally without waiting for queued service work.

Capture preserves explicit backend keys. Implicit random operations (`Tensor::random` and
`random_like`) during capture are unsupported and panic; capture does not allocate seeds or
own a random generator.

#### Sorting

- Integer `argsort` and `sort_with_indices` return indices in the device's configured integer dtype,
  matching float sorts. Sorts that return indices, `argtopk`, and `topk_with_indices` now panic if
  that dtype cannot represent every index along the selected axis. Configure a wider integer dtype
  for longer axes. **Breaking for third-party backends:** Accept an `indices_dtype: IntDType`
  argument in `IntTensorOps::int_argsort` and `int_sort_with_indices` and return indices of that
  dtype. Upgrade remote clients and servers together for protocol version 18.

#### Tensor chunking

- Fix `chunk` panicking when the requested number of chunks cannot all be filled. It now returns
  fewer chunks, as documented; for example, 6 elements in 4 chunks give 3 chunks of 2.
  ([#6263](https://github.com/tracel-ai/burn/pull/6263), [@b84330808](https://github.com/b84330808))

#### Tensor data constructors

- Add dtype-aware `TensorData::random_dtype`, `zeros_dtype`, and `ones_dtype` constructors.
  ([#6088](https://github.com/tracel-ai/burn/pull/6088))

#### Tensor expansion

- Reject `expand(Shape)` arguments whose rank differs from the output tensor rank, with a clear
  validation error. ([#6211](https://github.com/tracel-ai/burn/pull/6211))
  [@onenewcode](https://github.com/onenewcode)

#### Tensor gathering and scattering

- Allow `gather` and `scatter` indices smaller than the tensor on dimensions other than `dim`
  (`indices.shape[d] <= tensor.shape[d]`), like PyTorch; `scatter` updates only the covered
  positions. CubeCL also fuses these gathers with compatible element-wise operations.
  Larger indices are still rejected. Third-party backends must accept these shapes in
  `*_gather` and `*_scatter`. ([#6381](https://github.com/tracel-ai/burn/pull/6381))

#### Tensor one-hot encoding

- Return off-value rows from `one_hot_fill` for out-of-range indices, including NaN and infinity.
  ([#6065](https://github.com/tracel-ai/burn/pull/6065))

#### Tensor powers

- Fix integer `powi` and `powi_scalar` returning wrapped values for negative exponents on Flex and
  CubeCL backends. They now give `1 / base^|exponent|` truncated toward zero: 0 unless the base is
  1 or -1. ([#6355](https://github.com/tracel-ai/burn/pull/6355),
  [@b84330808](https://github.com/b84330808))

- Correct scalar powers with integer exponents.
  ([#6058](https://github.com/tracel-ai/burn/pull/6058))

#### Tensor reductions

- Integer `argmax`, `argmin`, `argtopk`, `max_dim_with_indices`, `min_dim_with_indices`, and
  `topk_with_indices` return indices in the device's configured integer dtype. Paired values keep
  the input dtype. Index-returning reductions panic if the configured dtype cannot represent every
  position along the reduced axis, including for float and quantized inputs. Configure a wider
  integer dtype for longer axes. CubeCL indexed reductions support axis lengths up to `u32::MAX`.

- **Breaking for third-party backends:** Add a final `indices_dtype: IntDType` argument to the six
  corresponding `IntTensorOps` methods and return indices of that dtype. Upgrade remote clients
  and servers together for protocol version 19.

- Autotune CubeCL `sum_dims` between folded reductions and a copy followed by one reduction,
  including the copy cost. Tuning anchors shapes and strides to reuse plan choices across nearby
  workloads; Full autotuning keeps exact shapes and strides.
  ([#6376](https://github.com/tracel-ai/burn/pull/6376))
  [@EthanAlmloff](https://github.com/EthanAlmloff)

- Return NaN for variance reductions over empty axes instead of panicking or returning zero.
  ([issue #6236](https://github.com/tracel-ai/burn/issues/6236))

- Fix f16 min/max and top-k operations with indices failing during autotuning on CubeCL backends.
  ([#6428](https://github.com/tracel-ai/burn/pull/6428)) [@laggui](https://github.com/laggui)

- Add `nan_max`, `nan_min`, `nan_max_dim` and `nan_min_dim` for float tensors. They ignore NaN and
  return NaN only for all-NaN inputs, like NumPy's `nanmax` and `nanmin`.
  ([#6278](https://github.com/tracel-ai/burn/pull/6278)) [@HarpeLm](https://github.com/HarpeLm)

#### Tensor remainder

- Correct floating-point remainder results for special values.
  ([#6045](https://github.com/tracel-ai/burn/pull/6045))

#### Tensor reshaping

- **Breaking:** `Tensor::reshape` now treats zeros in arrays as literal zero-length dimensions,
  matching concrete `Shape` arguments. Arrays still support `-1` inference. To preserve dimension
  copying, wrap the array in `ZeroDimPlaceholders`:

  ```diff
  +use burn::tensor::ZeroDimPlaceholders;
  +
  -let y = x.reshape([0, -1]);
  +let y = x.reshape(ZeroDimPlaceholders([0, -1]));
  ```

  ONNX importers must wrap shape arrays for `allowzero=0`
  (the default) and use plain arrays for `allowzero=1`; previously generated code needs migration
  or regeneration with an updated importer. Invalid copy placeholders and ambiguous inference
  involving zero-length dimensions now produce clear reshape errors. `reshape(Shape)` and
  `unsqueeze` preserve zero-length dimensions, and mismatched target ranks are rejected.
  ([#6112](https://github.com/tracel-ai/burn/pull/6112),
  [#6257](https://github.com/tracel-ai/burn/pull/6257),
  [issue #6217](https://github.com/tracel-ai/burn/issues/6217))
  [@mattisonchao](https://github.com/mattisonchao) [@laggui](https://github.com/laggui)

#### Tensor rounding

- Add `Tensor::round_to(decimals)` for rounding to a specified number of decimal places.
  ([#5842](https://github.com/tracel-ai/burn/pull/5842))

#### Tensor slicing

- Allow more CubeCL slices to share their source buffer, avoiding copies of KV-cache prefixes.
  ([#6136](https://github.com/tracel-ai/burn/pull/6136))
  [@ssoj13](https://github.com/ssoj13) [@laggui](https://github.com/laggui)

#### Tensor transpose

- `Tensor::transpose` preserves the shape and values of a one-dimensional tensor on every backend.

#### Tensor type diagnostics

- Clarify tensor type-mismatch panics with the requested type and guidance to check the rank,
  including gradient lookups.
  ([#5971](https://github.com/tracel-ai/burn/pull/5971)) [@tandede](https://github.com/tandede)

#### Tolerance accessors

- Add `Tolerance::get_relative()` and `get_absolute()` accessors.
  ([#6087](https://github.com/tracel-ai/burn/pull/6087)) [@laggui](https://github.com/laggui)

#### Zero-sized tensor operations

- Fix in-place CubeCL operations panicking in debug builds on tensors with a zero-sized dimension.
  ([#6348](https://github.com/tracel-ai/burn/pull/6348))

### Modules

#### Attention

Grouped-query and sliding-window attention now work across backends and autodiff, with native
CubeCL acceleration. Query heads can share fewer key/value heads; invalid head counts and a
zero-length sliding window are rejected.

**Breaking:** `AttentionModuleOptions` gains `sliding_window: Option<u32>`. Add
`sliding_window: None` to struct literals to preserve existing behavior, or use
`..Default::default()`. The window is always bottom-right aligned; `Some(0)` is rejected, use
`None` to disable it.

**Breaking:** `AttentionModuleOptions` gains `causal_alignment`. Add
`causal_alignment: CausalAlignment::BottomRight` to struct literals to preserve existing behavior,
or use `..Default::default()`. Select `TopLeft` for causal masks aligned to the first query/key
positions when sequence lengths differ.
([#6127](https://github.com/tracel-ai/burn/pull/6127),
[#5953](https://github.com/tracel-ai/burn/pull/5953))
[@gzsombor](https://github.com/gzsombor) [@Andy2887](https://github.com/Andy2887)
[@louisfd](https://github.com/louisfd)

- Run attention's backward pass on CubeCL backends as CubeK kernels from the forward's saved
  logsumexp, rather than autodiff over the decomposed attention. The kernels take f32, f16 and
  bf16 attention without a mask, bias or softcap, causal or not; a softcap, a top-left causal
  mask over sequences of different lengths or an element the kernels do not take is composed from
  tensor operations, and a mask or an additive bias keeps the decomposed gradients. Autotune
  may pick a routine that sums the query gradient with atomic adds, so its last bits can differ
  from run to run. Backends can provide their own through `ModuleOps::attention_with_logsumexp`
  and `ModuleOps::attention_backward`. [@louisfd](https://github.com/louisfd)

- Add `MultiHeadAttention::forward_cache_context` for faster cached inference when attention weights
  are not needed. ([#6125](https://github.com/tracel-ai/burn/pull/6125))

- Return zero attention for fully masked rows instead of producing NaNs.
  ([#6039](https://github.com/tracel-ai/burn/pull/6039))

- Correct accelerated attention results for padding masks broadcast across query positions.
  ([#6008](https://github.com/tracel-ai/burn/pull/6008))

#### Attention over a key/value cache

`burn::tensor::module::attention` takes an optional `AttentionCache`: the key and value are then a
cache held at a fixed capacity, each sequence attending its first `lengths[b]` positions, with the
queries as the last attended ones. The cache is contiguous, `[batch, kv_heads, capacity, dim]`
(`AttentionCache::new(lengths)`), or paged: pools of pages and a `[batch, pages_per_sequence]`
table naming each sequence's pages (`AttentionCache::paged(lengths, pages)`). Since the lengths are
read on the device, a decode keeps the same shapes at every step. Causal masking and the sliding
window apply at each query's own position, and a mask or an additive bias spans the capacity.

On CubeCL backends it runs cubek's tile routines, the same ones as an attention without a cache
(with a softcap, a bias, or a mask over a cache, it composes from tensor operations, as other
backends do). Autodiff composes it from tensor operations.

**Breaking:** `attention` and `ModuleOps::attention` take the cache as a new argument before
`options`; pass `None` for an attention over the key and value as given. `AttentionOpIr` gains
`lengths` and `pages`, so remote clients and servers must be upgraded together (protocol
version 14).

#### Batch normalization without `std`

- Training a `BatchNorm` no longer panics on no_std targets ("Current thread id is not
  available"); without `std`, running statistics assume a single thread.
  ([#6508](https://github.com/tracel-ai/burn/pull/6508)) [@HarpeLm](https://github.com/HarpeLm)

#### Config derivation

- Add opt-in `#[config(into)]` fields to accept convertible values in generated constructors and
  setters. Unannotated fields retain their exact argument types; stored types and serialization
  are unchanged.

#### Convolution

- Avoid a full-sized gradient copy in CubeCL FP32 `conv2d` bias backward, while retaining
  single-pass accumulation for FP16/BF16 to avoid intermediate overflow.
  ([#6173](https://github.com/tracel-ai/burn/pull/6173))
  [@EthanAlmloff](https://github.com/EthanAlmloff)

- Extend CubeCL FP32 bias-gradient autotuning to 1D, 3D, and transposed convolutions, including
  with fusion. Lower-precision gradients use a single reduction to avoid intermediate overflow.
  ([#6394](https://github.com/tracel-ai/burn/pull/6394)) [@EthanAlmloff](https://github.com/EthanAlmloff)

- Speed up CubeCL `conv_transpose3d` and reduce Flex `conv2d` memory use and layout conversions.
  ([#5793](https://github.com/tracel-ai/burn/pull/5793),
  [#6075](https://github.com/tracel-ai/burn/pull/6075))

- Add accelerated split convolution weight-gradient autotuning candidates on CubeCL backends,
  retaining F32 partial sums for F16 and BF16 inputs. Cached candidates fall back when a shape
  exceeds the split workspace limit.

- Add F32 unit-convolution and im2col autotuning candidates on CubeCL backends, including
  split depthwise weight gradients. Forward im2col limits its column workspace to 128 MiB.
  ([#6048](https://github.com/tracel-ai/burn/pull/6048)) [@znicelya](https://github.com/znicelya)

- Avoid excessive kernel compilation for large depthwise-convolution filters, regardless of
  channel count.
  ([#6072](https://github.com/tracel-ai/burn/pull/6072),
  [#6048](https://github.com/tracel-ai/burn/pull/6048))

- Correct `Same` padding for dilated 1D, 2D, and 3D convolutions, including Conv3d configurations
  whose effective kernel permits symmetric padding.
  ([#6286](https://github.com/tracel-ai/burn/pull/6286)) [@onenewcode](https://github.com/onenewcode)

- Accept asymmetric padding in `conv3d`, and stop `Conv3d` with `PaddingConfig3d::Same` from
  panicking when the padding is asymmetric, for example with a stride above 1.
  ([#4837](https://github.com/tracel-ai/burn/issues/4837), [#6289](https://github.com/tracel-ai/burn/pull/6289))

- Improve half-precision transposed-convolution accuracy.
  ([#5963](https://github.com/tracel-ai/burn/pull/5963))

- Reject unsupported asymmetric deformable-convolution padding.
  ([#6101](https://github.com/tracel-ai/burn/pull/6101))

#### GELU and sigmoid

- Run GELU and sigmoid forward and backward operations in single CubeCL kernels.
  ([#6114](https://github.com/tracel-ai/burn/pull/6114)) [@ssoj13](https://github.com/ssoj13)

- Correct GELU gradients.
  ([#6114](https://github.com/tracel-ai/burn/pull/6114))

#### Interpolation options

**Breaking:** `InterpolateMode` variants now own their coordinate transform and cubic coefficient
`a`. `Nearest` and `NearestExact` have fixed mappings and no overrides.
Configurable coordinate transforms are limited to `HalfPixel` and `AlignCorners`;
asymmetric coordinates remain the fixed mapping of `Nearest`.

```diff
+use burn::tensor::ops::CoordinateTransformMode;
-InterpolateOptions::new(InterpolateMode::Bilinear).with_align_corners(false)
+InterpolateOptions::new(InterpolateMode::Bilinear {
+    coordinate_transform: CoordinateTransformMode::HalfPixel,
+})
```

Use `AlignCorners` for the previous `true`/default alignment and `a: -0.75` for the previous cubic
coefficient. For `Interpolate1dConfig` and `Interpolate2dConfig`, move these settings into
`InterpolateMode::{Linear, Cubic, Lanczos}`; update serialized configurations accordingly.
Grid sampling now uses `GridSampleMode::{Nearest, Bilinear}`.

Explicit scales now also drive scale-dependent coordinate mapping. Use `.with_output_size(...)`
to retain size-derived mapping. See the [interpolation guide](building-blocks/module.md#interpolation)
for configuration and backend limitations.
([#6154](https://github.com/tracel-ai/burn/pull/6154), [@Sadik00789](https://github.com/Sadik00789))

#### Lazy parameters

- `Param::lazy_dtype` reports a parameter's data type without initializing it, beside
  `lazy_shape` and `lazy_device`: the default for its kind on the device it will initialize on,
  which `Param::uninitialized` now documents its initializer creates the value at.
  `Parameter` gains `dtype` and `default_dtype`.

#### Linear layer initialization

- Column-major linear layers now use the same Kaiming initialization scale as row-major layers,
  based on `d_input` in fan-in mode and `d_output` in fan-out mode.

#### Linear-algebra layers behind `linalg`

**Breaking:** `burn` and `burn-nn` no longer build `burn-linalg` unless the `linalg` feature is
enabled. `CosineSimilarity`, `PairwiseDistance`, `CosineEmbeddingLoss`, `TripletMarginLoss`, and
`Initializer::Orthogonal` are now behind it. Add `linalg` to your `burn` features (or `burn-nn`
features) to keep using them. ([#6327](https://github.com/tracel-ai/burn/pull/6327))

#### Module derivation

`#[derive(Module)]` now supports generic fields, associated types, and recursive modules. Trait
bounds are inferred from the actual field types, and generics can be shared between module fields
and skipped configuration or caches. This makes reusable module definitions easier to write.
([#6059](https://github.com/tracel-ai/burn/pull/6059))

Enum variants can also hold named fields, such as `Wide { first: Linear, second: Linear }`. Their
tensors are saved under `Wide.first` and `Wide.second`, the same paths as a tuple variant wrapping
a struct with those fields. ([#6388](https://github.com/tracel-ai/burn/pull/6388))

#### Module input validation

- Reject incompatible devices and dtypes in convolution, linear, normalization, and attention
  operations before backend execution, including mismatches introduced by dequantization.
  Packed quantized linear weights remain supported.
  ([#6225](https://github.com/tracel-ai/burn/pull/6225)) [@onenewcode](https://github.com/onenewcode)

#### Orthogonal initialization

- Avoid retaining temporary QR buffers after orthogonal parameter initialization.
  ([#6172](https://github.com/tracel-ai/burn/pull/6172))
  [@EthanAlmloff](https://github.com/EthanAlmloff) [@laggui](https://github.com/laggui)

#### Pooling

- Add `AvgPool3d`, `MaxPool3d`, `LpPool1d`, and `LpPool2d` pooling modules.
  ([#5801](https://github.com/tracel-ai/burn/pull/5801),
  [#5977](https://github.com/tracel-ai/burn/pull/5977))

- Add dilation to average pooling with `AvgPoolOptions::with_dilation`, matching max pooling.
  CubeCL backends use CubeK kernels for dilated 1D/2D average pooling, preserving the NHWC layout
  optimization. `count_include_pad` counts the dilated taps that land in padding. **Breaking:** Add
  `dilation: [1; N]` to `AvgPoolOptions` struct literals. **Breaking for third-party backends:**
  The `ModuleOps` average pooling methods and their backward passes take a `dilation` argument after
  `padding`, as do `module::avg_pool2d_backward` and `module::avg_pool3d_backward`.
  ([#6235](https://github.com/tracel-ai/burn/pull/6235))
  [@ashokram-si](https://github.com/ashokram-si)

- Fix CubeCL `max_pool3d`, which did not compile on WebGPU or any other WGSL target.
  [@vboussot](https://github.com/vboussot)

- Correct max-pooling SAME padding with dilation.
  ([#6023](https://github.com/tracel-ai/burn/pull/6023))

- Fix incorrect `max_pool3d` gradients on CubeCL backends.
  ([#6428](https://github.com/tracel-ai/burn/pull/6428)) [@laggui](https://github.com/laggui)

#### Stateful feed-forward activations

Stateful `PositionWiseFeedForward` activations such as PReLU and SwiGLU are now trained and
persisted. Older checkpoints lack these activation parameters; retain their initialized values when
loading those checkpoints by filtering to `linear_inner` and `linear_outer`.
([#5932](https://github.com/tracel-ai/burn/pull/5932))

### Training and data

#### Binary cross-entropy loss

- Reject invalid binary-cross-entropy inputs.
  ([#5969](https://github.com/tracel-ai/burn/pull/5969))

#### Classification metrics

- Reduce classification metric memory use by storing confusion codes as U8 on devices that support
  it, retaining the default integer dtype otherwise.
  ([#6224](https://github.com/tracel-ai/burn/pull/6224))
  [@Mikyx-1](https://github.com/Mikyx-1)

- Add the Matthews correlation coefficient metric for binary and multiclass classification.
  ([#5818](https://github.com/tracel-ai/burn/pull/5818))

- Default the F-beta metric to F1 and require a finite, positive beta.
  ([#5965](https://github.com/tracel-ai/burn/pull/5965))

#### Cross-entropy loss

- Add `CrossEntropyLossConfig::ignore_index` to exclude positions by target value, including
  negative sentinels such as PyTorch's `-100`, from both the loss and its normalizer.
  Both `ignore_index` and `pad_tokens` can designate values outside the class range.
  Values outside the target dtype's range match no positions.
  **Breaking:** Add `ignore_index: None` to existing `CrossEntropyLossConfig` and
  `CrossEntropyLoss` struct literals to retain their behavior.
  [@dundysm](https://github.com/dundysm)

- Accumulate masked and weighted cross-entropy means in `f32` for low-precision inputs so
  that large loss sums or valid counts can yield a finite mean in the input dtype.

#### CTC loss

- Improve half-precision CTC loss accuracy. Fix CTC execution through router and remote backends
  and reject CTC inputs exceeding the device shared-memory limit.
  ([#6103](https://github.com/tracel-ai/burn/pull/6103),
  [#6001](https://github.com/tracel-ai/burn/pull/6001),
  [#6029](https://github.com/tracel-ai/burn/pull/6029))

#### Dataloader prefetch

A multi-threaded dataloader now queues at most two finished batches per worker ahead of the
consumer by default, down from a fixed 100. A batcher that builds batches on a device keeps every
queued batch resident there, which could exhaust the memory of a small GPU during training. Set the
queue with `DataLoaderBuilder::prefetch(n)` or `MultiThreadDataLoader::with_prefetch(n)`: lower it
when device memory is tight, raise it when batches are slow to build, or use `0` to hand each batch
over directly. An explicit `n` is the total queue capacity, shared by all workers; only the default
scales with their number. With four workers, the default queues eight batches, while `prefetch(2)`
queues two. Each worker also holds the batch it is waiting to send.
([#6252](https://github.com/tracel-ai/burn/pull/6252))

#### Dataloader progress and training completion

**Breaking:** Progress counts samples in yielded batches, independently of iterator exhaustion.
Training no longer treats reaching the reported total as completion, supporting custom batching
strategies that buffer or drop samples and loaders with unknown output counts.

Replace `Progress::items_total` with `total: Option<usize>` (`None` means unknown), and use iterator
exhaustion instead of `Progress::is_completed()`. Custom loaders and batching strategies can
implement `expected_num_items()` to report their output sample count; `DataLoader::num_items()`
describes the input dataset size.

Split-start events now carry `Progress`. Update terminal event matches to
`EndSplit { epoch, progress }` and `EndTest { progress }`. Progress logger callbacks for starting,
updating, and ending splits now receive `&Progress`, including final snapshots for empty,
interrupted, or failed splits. ([#6184](https://github.com/tracel-ai/burn/pull/6184))

For example, update custom progress logger implementations:

```diff
- fn end_split(&mut self);
+ fn end_split(&mut self, progress: &Progress);

- fn end_test(&mut self);
+ fn end_test(&mut self, progress: &Progress);
```

- Add `DataLoaderBuilder::drop_last(bool)` and `FixBatchStrategy::with_drop_last(bool)` to discard
  the final incomplete batch, including with multiple workers. The default keeps it. Expected
  output counts and progress exclude dropped samples; `num_items()` keeps reporting the input
  dataset size. ([#5911](https://github.com/tracel-ai/burn/pull/5911))
  [@ProgrammerProfi](https://github.com/ProgrammerProfi)

- Flush partial gradient accumulation only after normal dataloader exhaustion. An interruption or
  error observed before that update discards the pending window.
  ([#6184](https://github.com/tracel-ai/burn/pull/6184))

#### Datasets

- Return errors instead of panicking when `InMemDataset::from_json_rows` encounters unreadable
  lines, invalid UTF-8, or JSON that cannot be deserialized.
  ([#6284](https://github.com/tracel-ai/burn/pull/6284))
  [@onenewcode](https://github.com/onenewcode)

- Add `ImageFolderDataset::class_name` to look up the class name of a label.
  ([#6310](https://github.com/tracel-ai/burn/pull/6310))

#### LBFGS optimizer

- Keep LBFGS parameter updates aligned when some parameters have no gradients, including when
  optimizer history exists. ([#6121](https://github.com/tracel-ai/burn/pull/6121))

#### LPIPS pretrained weights

- Reject incomplete LPIPS pretrained weights instead of silently using random parameters, and
  correct the AlexNet checkpoint. Use `try_init_pretrained` or `try_load_pretrained_weights` to
  handle loading failures without panicking. ([#6067](https://github.com/tracel-ai/burn/pull/6067))

#### Optimizer-step metrics

**Breaking:** Replace `metric_train_numeric(LearningRateMetric::new())` with
`metrics(LearningRateMetric::new())`. Learning rates are recorded per applied optimizer update
and parameter group, including partial accumulation windows. Custom strategies must emit
`LearnerEvent::OptimizerStep` after each update.
Use `OnOptimizerStep::with(...)` to register standard metrics for optimizer updates.
See [optimizer-step metrics](./building-blocks/metric.md#optimizer-step-metrics).

#### Optimizers

- **Breaking:** Configure gradient clipping on `ModuleOptimizer` after `init()`. Replace
  `with_grad_clipping(Some(GradientClippingConfig::Norm(limit))).init()` with
  `init().with_grad_clipping(GradientClipping::Norm(limit))`. SGD's old setter was
  `with_gradient_clipping`. For saved configs, move `grad_clipping` (`gradient_clipping` for SGD)
  out of the optimizer config and apply it at initialization. Old nested JSON fields are ignored.

- Optimizer checkpoints restore each state tensor in its saved numeric dtype, so training can
  resume when an optimizer's accumulator precision differs from the device default.

- Add `GradientClipping::GlobalNorm(max_norm)` to limit the joint L2 norm of accumulated
  floating-point gradients across all parameter groups before optimizer updates. When using
  `GlobalNorm`, pass `None` for clipping in each `with_group` call.
  **Breaking:** `GradientClipping` and `GradientClippingConfig` are now non-exhaustive.
  Add a wildcard arm to downstream matches and handle `GlobalNorm(_)` explicitly when needed.

- Custom optimizer and scheduler states can now derive `burn::optim::RecordState` in crates
  that depend only on `burn` with the `optim` feature enabled.

- Build `burn-optim` without the `std` feature again. `ModuleOptimizer` no longer depends on the
  standard-library-only learning-rate scheduler module, so fixed learning rates work in `no_std`.
  ([#6475](https://github.com/tracel-ai/burn/issues/6475))

#### Regression metrics

- Add regression evaluation metrics (`MseMetric`, `MaeMetric`, `R2ScoreMetric`) to
  `burn-train`, sharing `RegressionInput` and supported directly by `RegressionOutput`.
  R² accumulates centered statistics across batches and averages target scores uniformly.
  ([#6390](https://github.com/tracel-ai/burn/pull/6390),
  [#6042](https://github.com/tracel-ai/burn/pull/6042))
  [@divakantpandey](https://github.com/divakantpandey), [@Infinty-ux](https://github.com/Infinty-ux)

#### System metrics

- Fix `burn-train` failing to build with systemstat 0.2.8, which new projects resolve to, and the
  `CpuTemperature` metric reading NaN after its first reading with that version.

#### Terminal metrics chart

- The full-history chart draws separate lines for successive validation runs, including when a
  metric is recorded only during validation. Downsampling preserves these breaks, and training curves
  stay connected across epochs.
  ([#6614](https://github.com/tracel-ai/burn/pull/6614))

#### Text generation metrics

- Correct BLEU and ROUGE-L scores and prevent panics when prediction and reference sequence lengths
  differ. ([#6242](https://github.com/tracel-ai/burn/pull/6242))
  [@onenewcode](https://github.com/onenewcode)

- Fix `BleuScore` running and final values to use corpus-wide statistics instead of averaging batch
  scores. ([#6240](https://github.com/tracel-ai/burn/pull/6240))
  [@Arc000007](https://github.com/Arc000007)

#### Text recognition metrics

- Correct CER padding handling and WER calculations when reference and prediction sequence
  lengths differ.
  ([#5945](https://github.com/tracel-ai/burn/pull/5945),
  [#6028](https://github.com/tracel-ai/burn/pull/6028))

### Checkpoints

#### Burnpack reader limits

- Add configurable `burn_pack::ReaderLimits` through `Reader::with_limits`.
  ([#6007](https://github.com/tracel-ai/burn/pull/6007))

#### Checkpoint adapters use `StoreTensor`

**Breaking:** Module adapters now use `StoreTensor` to preserve source tensor layouts during
checkpoint loading. Use `StoreTensor` instead of `burn_pack::Tensor` in module adapters and
`ModuleSnapshot::apply`. Convert pack tensors with `.into()`, use metadata accessors instead of
public fields, and call `into_pack()` when a pack tensor is needed.
([#6113](https://github.com/tracel-ai/burn/pull/6113))

```rust,ignore
let tensor: burn_store::StoreTensor = pack_tensor.into();
let shape = tensor.shape();
let pack_tensor = tensor.into_pack();
```

- Speed up loading strided and transposed PyTorch checkpoint weights.
  ([#6041](https://github.com/tracel-ai/burn/pull/6041),
  [#6113](https://github.com/tracel-ai/burn/pull/6113))

#### PyTorch checkpoint loading

- Add `PytorchReader::from_bytes` for loading checkpoints from memory.
  ([#5755](https://github.com/tracel-ai/burn/pull/5755))

- Fix loading ZIP64 checkpoints affected by ZIP archive offset detection.

#### SafeTensors loading

- Avoid repeated SafeTensors header parsing when loading models with many tensors.
  ([#6269](https://github.com/tracel-ai/burn/pull/6269))
  [@Arc000007](https://github.com/Arc000007)

- Load quantized checkpoints that store each weight's codes and block scales as separate entries
  (`<p>.weight` beside `<p>.scale`): `SafetensorsStore::with_grouping` takes a `TensorGrouping`
  that names, for each file, the entries forming one quantized tensor and its `QuantScheme`, and the
  store reads each group as one `QFloat` tensor without decoding it. The default, `NoGrouping`,
  groups nothing. An entry at a dtype Burn has no plain tensor for (`F8_E4M3`, `F8_E8M0`, `F4`) now
  fails naming the tensor, instead of failing the whole file.

### Extensions

#### Linear algebra (`burn-linalg`)

##### Batched linear solves

`burn::linalg::solve` solves square, nonsingular systems `A @ X = B` with vector or matrix
right-hand sides and broadcast batches. Flex and CubeCL provide optimized factorization and
substitution paths with autodiff support. F16 and BF16 inputs compute in F32 and cast back;
nonsquare or singular systems are rejected.
([#5856](https://github.com/tracel-ai/burn/pull/5856))
[@Mikyx-1](https://github.com/Mikyx-1)

##### Cholesky decomposition

`burn::linalg::cholesky(a, upper)` factors real symmetric positive-definite matrices, including
batches, with optimized Flex CPU and supported CubeCL GPU paths. Autodiff uses the portable tensor
implementation. Pass `false` for a lower triangular factor or `true` for an upper triangular factor;
only the selected input triangle is read. Non-positive or non-finite pivots are rejected.
([#5858](https://github.com/tracel-ai/burn/pull/5858))
[@Mikyx-1](https://github.com/Mikyx-1) [@laggui](https://github.com/laggui)

#### Signal processing (`burn-signal`)

##### FFTs of arbitrary sizes

Real FFTs and their inverses now accept arbitrary sizes, removing the power-of-two restriction.
Complex inverse FFT (`ifft`) is also available.
([#5840](https://github.com/tracel-ai/burn/pull/5840),
[#5757](https://github.com/tracel-ai/burn/pull/5757))

##### Inverse STFT length

- Fix `istft` with `center = true` filling the end of the signal with zeros when `length` reaches
  past the trimmed overlap-add output, as happens when the signal length is not a multiple of
  `hop_length`. Those samples are now reconstructed, matching `torch.istft`.
  ([#6532](https://github.com/tracel-ai/burn/pull/6532))

#### Vision (`burn-vision`)

##### Connected components

- Restore GPU acceleration for connected components.
  ([#6003](https://github.com/tracel-ai/burn/pull/6003))

##### Median blur

- Speed up Flex CPU median blur for F16, BF16, F32, F64, and integer tensors by selecting
  neighborhood medians without stacking the images. U8, I8, and exact normalized RGB8 inputs
  use sliding histograms for larger filters. Floating-point autodiff uses the selected source
  pixels for backward. `median` and `MedianBlur` now also accept `Tensor<4, Int>` images;
  specify `Tensor::<4>` on float constructors if their kind was previously inferred from these calls.
  ([#6219](https://github.com/tracel-ai/burn/pull/6219))
  [@Mikyx-1](https://github.com/Mikyx-1)

##### Morphology

- Prevent CPU morphology from reading or writing past row buffers when processing 64-bit tensors
  with scalar dispatch. ([#6411](https://github.com/tracel-ai/burn/issues/6411))

##### Non-maximum suppression

- Fix CPU non-maximum-suppression results.
  ([#6019](https://github.com/tracel-ai/burn/pull/6019))
