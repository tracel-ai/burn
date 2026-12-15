# Testing

## Tensor operations

Shared tensor tests live in
[`crates/burn-backend-tests/tests/tensor`](https://github.com/tracel-ai/burn/tree/main/crates/burn-backend-tests/tests/tensor).
Register new test modules in the corresponding `mod.rs` or `tests/common/tensor.rs`. The test
executables reuse those modules across precisions; backend features select which runtime to test.
Backend-specific implementation tests also live alongside the backend code.

Run the relevant shared suites using the backend aliases defined in
[`crates/burn-backend-tests/.cargo/config.toml`](https://github.com/tracel-ai/burn/blob/main/crates/burn-backend-tests/.cargo/config.toml).
Start from the repository root and change into the crate directory so Cargo discovers its aliases:

```sh
cd crates/burn-backend-tests
cargo test-flex --test tensor
cargo test-flex --test autodiff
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

The GCP CUDA, Vulkan, and WGPU suites run nightly on `main`. Each job uses two Cargo invocations,
one with fusion and one without. Both run the backend, linear algebra, and signal suites. WGPU
also includes CPU/WGSL boolean transfers in both builds. The GPU jobs select unit tests and the
backend integration targets explicitly. The documentation job runs doctests.

Keep the CubeCL and CubeK dependencies aligned between builds so Cargo can reuse them. Both WGPU
and Vulkan include core and vision in each build for their transitive dependencies. The fused build
runs the `burn-cubecl` unit tests, including autotuning. The other build runs the standalone
`burn-cubecl-fusion` unit tests. Both crates enable CubeCL's test runtime, and the standalone tests
leave fusion disabled on the backend.

CUDA and WGPU use `cargo xtask-llvm` to install LLVM while building `xtask`. Otherwise the
installer creates a file that Cargo watches during the first test build, forcing the second
build to recompile CubeCL and CubeK. Vulkan does not need LLVM.

Use the `ci:test-gpu` label to request the same suites on a pull request. These PR runs use the
first viable candidate on a cache miss (`CUBECL_AUTOTUNE_RACE=0`) and continue after test failures.

Scheduled GPU and Metal jobs start with a fresh CubeCL environment per run attempt, backend,
and fusion mode. Within each group, test binaries reuse matching autotune results and throughput
measurements. CUDA backend tests also cache compiled kernels by source. The gather tuning and
execution mode binaries disable the autotune cache. Nightlies use the default autotune settings.

To reproduce the scheduled behavior locally, give `BURN_TEST_ENVIRONMENT` a fresh prefix. On a CUDA
machine, run

```sh
BURN_TEST_ENVIRONMENT=local-$(date +%s) cargo xtask-llvm test --release --ci gcp-cuda-runner --keep-going
```

Coverage is collected by the three Linux test shards on pushes to `main`; PR tests run without
instrumentation. Each shard must produce a report containing workspace crate sources before it
can be uploaded. The coverage upload job combines the three reports.

## Autodiff

Shared backward tests live in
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

Shared suites define `FloatElem` and `IntElem` aliases for each test executable and configure the
device defaults before creating tensors. They are not associated types of a `TestBackend`. Use the
aliases in expected data and use `.elem()` when a literal needs conversion.

For approximate floating-point comparisons, follow nearby tests:

```rust,ignore
actual.into_data().assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
```

For integers, use `IntElem` and skip cases whose inputs cannot be represented by the selected dtype.
Exercise additional precision targets when the change depends on dtype or numerical stability.
