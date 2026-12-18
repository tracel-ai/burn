# Testing

## Tensor operations

Shared tensor tests live in
[`crates/burn-backend-tests/tests/tensor`](https://github.com/tracel-ai/burn/tree/main/crates/burn-backend-tests/tests/tensor).
Register new test modules in the corresponding `mod.rs` or `tests/common/tensor.rs`. The test
executables reuse those modules across precisions; backend features select which runtime to test.
Backend-specific implementation tests also live alongside the backend code.

Attention has its own integration test target in `tests/attention.rs`. Add forward, KV cache and
gradient cases under `tests/attention/`. The target runs F32 and supported F16 cases in one
process. Pass the dtype explicitly when creating float tensors, using `float_options::<FloatElem>()`
on the default device or `(&device, FloatElem::dtype())` on a specific device. Backward tests use
`autodiff_device()` to run with and without gradient checkpointing.

Run the relevant shared suites using the backend aliases defined in
[`crates/burn-backend-tests/.cargo/config.toml`](https://github.com/tracel-ai/burn/blob/main/crates/burn-backend-tests/.cargo/config.toml).
Start from the repository root and change into the crate directory so Cargo discovers its aliases:

```sh
cd crates/burn-backend-tests
cargo test-flex --test tensor
cargo test-flex --test autodiff
cargo test-flex --test attention
```

These aliases run in release mode and select the backend features explicitly. Omit `--test` to run
all test targets for that configuration, or append a test-name filter to narrow the run:

```sh
cargo test-flex
cargo test-flex --test tensor matmul
```

Choose the alias for the backend you are changing, such as `cargo test-cuda`, `cargo test-vulkan`,
or `cargo test-metal`. Aliases for backends that support fusion enable it by default; their
`-no-fusion` variants test without fusion. For example, run both configurations when changing CUDA
operations or fusion behavior:

```sh
cargo test-cuda --test tensor
cargo test-cuda-no-fusion --test tensor
```

From the repository root, use `cargo run-checks` for the repository validation workflow. It defaults
to Flex; select another backend with `cargo run-checks --backend <backend>` when working on
backend-specific code.

## CI suites

The macOS and dedicated GPU runners run the CubeCL autotune tests with their backend feature.
The standard Linux and Windows jobs run the host-only cases. For a local CUDA device, run

```sh
cargo test -p burn-cubecl --lib --features cuda tune::
```

PRs and pushes to `main` run a subset of the fused Metal tensor and autodiff tests. The full
fused and unfused Metal suites run nightly.

Linux and Windows standard tests use four shards:

| Shard | Validation |
| --- | --- |
| `backends` | Flex backend and extension tests, CPU transfer integration tests, dispatch and router unit tests, and Flex FFT kernels |
| `crates` | Workspace tests with Flex, backend-free feature checks, and graph capture tests |
| `crates-features` | Dataset features, vision and training features, and remote FFT and boolean transfer tests on Linux |
| `examples` | Compilation checks for the example packages |

Run a shard from the repository root, for example:

```sh
cargo xtask test --ci crates
cargo xtask test --ci crates-features
```

The Linux and Windows test shards and stable Linux no-std tests use Cargo's normal test profile,
without `--release` or CI-specific profile overrides. This keeps compilation unoptimized and enables
debug assertions and overflow checks. The examples shard runs `cargo check`.

The previous-Rust Linux job checks workspace and opt-in feature compatibility, then builds the
no-std target configurations. Stable Rust runs the no-std builds and execution tests separately.
The macOS and GPU suites keep their existing optimized profiles.

The nightly GPU suites on `main` use `cargo xtask test --ci gpu --backend <backend>`.
Choose `cuda`, `vulkan`, `wgpu`, or `wgpu-msl` (Metal via WGPU). Each runs the backend, linear algebra, and
signal suites alongside the `burn-core` and `burn-vision` unit tests in both fusion modes.
The fused build also runs the `burn-nn`, `burn-optim`, and runtime unit tests (`burn-cuda` for CUDA,
`burn-wgpu` for the others). Only `wgpu` runs CPU/WGSL boolean transfers.
By default the fused group runs first, followed by the unfused group. Use `--fusion true` or
`--fusion false` to run one group.

Use `--suite` to run a single backend integration target. The Vulkan workflow runs attention in
a separate job for each fusion mode and the remaining targets in one job covering both modes.
The isolated jobs set `BURN_TEST_MEASURE_PEAKS=1` to call `Device::measure_device_peaks()`
once before the first test. This lets the candidate ranking use cached throughput measurements
with autotune races disabled. Omit the variable to skip calibration locally.

```sh
export CUBECL_AUTOTUNE_RACE=0
export BURN_TEST_MEASURE_PEAKS=1
cargo xtask test --release --ci gpu --backend vulkan --suite attention --fusion true
cargo xtask test --release --ci gpu --backend vulkan --suite attention --fusion false
cargo xtask test --release --ci gpu --backend vulkan --exclude-suite attention
```

Metal runs each fusion mode in its own job. Its default Cargo target selection includes
additional integration tests and doctests, so `--exclude-suite` is unavailable for `wgpu-msl`.

The `ci:test-gpu` label requests the CUDA, Vulkan, and WGPU suites on a PR. For these three
backends, both nightly and PR runs set
`CUBECL_AUTOTUNE_RACE=0` to test the first viable ranked candidate without benchmarking alternatives.
Dispatch the GPU workflow without a PR number to run with normal autotuning.

Keep CubeCL and CubeK features aligned across the two builds so Cargo can reuse their artifacts.
The fused build includes `burn-cubecl` unit tests. The other includes `burn-cubecl-fusion` unit
tests, which enable the same CubeCL test runtime while leaving backend fusion off.

Within each scheduled GPU or Metal job, binaries share a fresh CubeCL environment for each run
attempt, backend, and fusion mode. This reuses matching autotune results, throughput measurements, and CUDA
kernel artifacts. The gather tuning and execution mode tests bypass the autotune cache.

To reproduce a nightly CUDA run locally, use a fresh environment prefix.

```sh
CUBECL_AUTOTUNE_RACE=0 BURN_TEST_ENVIRONMENT=local-$(date +%s) \
  cargo xtask test --release --ci gpu --backend cuda --keep-going
```

Coverage is collected by the three Linux test shards on pushes to `main`; PR tests run without
instrumentation. Each shard must produce a report containing workspace crate sources before it
can be uploaded. The coverage upload job combines the three reports.

## Autodiff

Shared backward tests for operations other than attention live in
[`crates/burn-backend-tests/tests/autodiff`](https://github.com/tracel-ai/burn/tree/main/crates/burn-backend-tests/tests/autodiff)
and are registered through `tests/common/autodiff.rs`. Graph engine unit tests also live in
`burn-autodiff`. For operations with multiple differentiable inputs, verify every input gradient.

Choose small inputs whose derivatives can be calculated independently. Create source leaves on an
autodiff device and call `require_grad()` before the forward pass. Retrieve their gradients from the
result of `backward()`. Check broadcasting and untracked inputs where relevant; a numerically
correct forward pass does not establish a correct backward implementation.

You can also use PyTorch as a
[reference implementation](https://docs.pytorch.org/devlogs/compiler/2026-07-25-pytorch-a-reference-language/)
to obtain expected outputs and gradients for Burn tests. For example, this small broadcasting case
checks gradients for both operands:

```python
import torch

x = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
y = torch.tensor([5., 6.], requires_grad=True)
output = x * y
output.sum().backward()

print(output.detach().tolist())  # [[5.0, 12.0], [15.0, 24.0]]
print(x.grad.tolist())           # [[5.0, 6.0], [5.0, 6.0]]
print(y.grad.tolist())           # [4.0, 6.0]
```

Use the same inputs, operation parameters, and reduction in the Burn test, and record these values
as expected data so the test does not depend on PyTorch. Here, the gradient for `y` sums
contributions over the broadcast dimension. For other operations, check that the reference uses
matching semantics and dtypes, and compare with an appropriate tolerance as described below.

## Precision

The tensor and autodiff suites define `FloatElem` and `IntElem` aliases for each test executable
and configure the device defaults before creating tensors. Use the aliases in expected data and
use `.elem()` when a literal needs conversion.

For approximate floating-point comparisons, follow nearby tests:

```rust,ignore
actual.into_data().assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
```

For integers, use `IntElem` and skip cases whose inputs cannot be represented by the selected dtype.
Exercise additional precision targets when the change depends on dtype or numerical stability.
