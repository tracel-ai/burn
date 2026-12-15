use std::collections::BTreeSet;
use tracel_xtask::{
    prelude::{clap::ValueEnum, *},
    utils::process::run_process,
};

use crate::NO_STD_CRATES;

mod runner;

use runner::TestRunner;

#[macros::extend_command_args(TestCmdArgs, Target, TestSubCommand)]
pub struct BurnTestCmdArgs {
    /// Test in CI mode which excludes unsupported crates.
    #[arg(long)]
    pub ci: CiTestType,
    /// Finish independent GPU test suites before reporting failures.
    #[arg(long, conflicts_with = "miri")]
    pub keep_going: bool,
}

// `cargo check` for examples
impl std::convert::TryInto<CompileCmdArgs> for BurnTestCmdArgs {
    type Error = anyhow::Error;
    fn try_into(self) -> Result<CompileCmdArgs, Self::Error> {
        Ok(CompileCmdArgs {
            target: self.target,
            exclude: self.exclude,
            only: self.only,
        })
    }
}

#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, ValueEnum, PartialEq)]
pub enum CiTestType {
    // Github runner shards
    Backends,
    /// Workspace defaults and graph capture.
    Crates,
    /// Dataset, remote, vision, and training feature configurations.
    CratesFeatures,
    Examples,
    // Other runners
    GithubRunner,
    /// Fused Metal tensor and autodiff tests for PRs and pushes to main.
    GithubMacRunner,
    GithubMacRunnerFusion,
    GithubMacRunnerNoFusion,
    GcpCudaRunner,
    GcpVulkanRunner,
    GcpWgpuRunner,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, strum::Display, strum::IntoStaticStr)]
pub(crate) enum TestBackend {
    #[strum(to_string = "cuda")]
    Cuda,
    #[strum(to_string = "metal")]
    Metal,
    #[strum(to_string = "vulkan")]
    Vulkan,
    #[strum(to_string = "wgpu")]
    Wgpu,
    #[allow(unused)]
    #[strum(to_string = "rocm")]
    Rocm,
    #[strum(to_string = "flex")]
    Flex,
}

fn set_burn_device(device: &str) {
    // SAFETY: This is called in a single-threaded context within the xtask before spawning child processes.
    unsafe {
        std::env::set_var("BURN_DEVICE", device);
    }
}

const BACKEND_SUITES: [&str; 3] = ["burn-backend-tests", "burn-linalg", "burn-signal"];

/// One Cargo invocation per backend and fusion mode. Qualify features so adding
/// unit-test packages cannot enable their namesake features on other packages.
struct BackendTests {
    device: &'static str,
    fusion: bool,
    packages: Vec<&'static str>,
    features: Vec<String>,
}

impl BackendTests {
    fn new(device: &'static str, fusion: bool) -> Self {
        let mut tests = Self {
            device,
            fusion,
            packages: BACKEND_SUITES.to_vec(),
            features: Vec::new(),
        };
        for package in BACKEND_SUITES {
            tests.features.push(format!("{package}/{device}"));
            tests.features.push(format!("{package}/std"));
            if fusion {
                tests.features.push(format!("{package}/fusion"));
            }
        }
        tests.features.extend([
            "burn-linalg/autotune".into(),
            "burn-signal/autotune".into(),
            "burn-signal/autodiff".into(),
        ]);
        tests
    }

    fn gpu(backend: TestBackend, fusion: bool, args: &BurnTestCmdArgs) -> Self {
        let device = backend.into();
        let mut tests = Self::new(device, fusion);
        tests
            .features
            .extend(args.features.iter().flatten().cloned());
        if backend == TestBackend::Wgpu {
            // Only CPU/WGSL bool_transfer needs both runtimes.
            tests.features.push("burn-backend-tests/cpu".into());
        }
        // Both crates enable CubeCL's test runtime. Keep the dependency graph
        // stable without enabling fusion on the second build's backend.
        if fusion {
            tests.add("burn-cubecl", &["default", device]);
        } else {
            tests.add_unit(args, "burn-cubecl-fusion", &["default"]);
        }
        if matches!(backend, TestBackend::Vulkan | TestBackend::Wgpu) {
            let api = if backend == TestBackend::Wgpu {
                "webgpu"
            } else {
                "vulkan"
            };
            // Core and vision keep transitive features aligned. Their defaults enable fusion.
            let base = if fusion { "default" } else { "std" };
            tests.add_unit(args, "burn-core", &[base, api]);
            tests.add_unit(args, "burn-vision", &[base, api]);
            if fusion {
                tests.add_unit(args, "burn-wgpu", &["default", api]);
                tests.add_unit(args, "burn-optim", &["default"]);
                tests.add_unit(args, "burn-nn", &["default"]);
            }
        }
        tests
    }

    fn add(&mut self, package: &'static str, features: &[&str]) {
        self.packages.push(package);
        self.features
            .extend(features.iter().map(|f| format!("{package}/{f}")));
    }

    fn add_unit(&mut self, args: &BurnTestCmdArgs, package: &'static str, features: &[&str]) {
        if (args.only.is_empty() || args.only.iter().any(|p| p == package))
            && !args.exclude.iter().any(|p| p == package)
        {
            let features = if args.no_default_features {
                features.strip_prefix(&["default"]).unwrap_or(features)
            } else {
                features
            };
            self.add(package, features);
        }
    }

    // --tests would also build every integration test from the unit-test
    // packages. Discover only the backend suites, including newly added targets.
    fn integration_tests<'a>(&self, metadata: &'a cargo_metadata::Metadata) -> BTreeSet<&'a str> {
        metadata
            .workspace_packages()
            .into_iter()
            .filter(|p| BACKEND_SUITES.contains(&p.name.as_str()))
            .flat_map(|p| {
                p.targets.iter().filter(move |target| {
                    target.is_test()
                        && target
                            .required_features
                            .iter()
                            .all(|f| self.features.contains(&format!("{}/{f}", p.name)))
                })
            })
            .map(|target| target.name.as_str())
            .collect()
    }

    fn run(
        mut self,
        runner: &mut TestRunner,
        release: bool,
        targets: &[&str],
    ) -> anyhow::Result<()> {
        let device = self.device;
        let mode = if self.fusion { "fusion" } else { "no-fusion" };
        let environment = std::env::var("BURN_TEST_ENVIRONMENT")
            .ok()
            .filter(|prefix| device != "flex" && !prefix.is_empty())
            .map(|prefix| format!("{prefix}-{device}-{mode}"));
        if environment.is_some() {
            self.features
                .push("burn-backend-tests/shared-environment".into());
        }
        runner.test_group(
            &self.packages,
            &self.features.iter().map(String::as_str).collect::<Vec<_>>(),
            targets,
            release,
            &format!("{device} tests ({mode})"),
            environment.as_deref(),
        )
    }
}

pub(crate) fn handle_backend_tests(
    args: TestCmdArgs,
    backend: TestBackend,
    context: Context,
) -> anyhow::Result<()> {
    let mut runner = TestRunner::default();
    let backend_name = backend.into();
    set_burn_device(backend_name);

    if matches!(context, Context::NoStd) {
        // Keep the portable suites independent of each other's dependency features.
        runner.test_crate(
            "burn-backend-tests",
            &["--no-default-features", "--features", backend_name],
            args.release,
            "backend tests",
        )?;
        return runner.test_group(
            &["burn-linalg", "burn-signal"],
            &[
                &format!("burn-linalg/{backend_name}"),
                &format!("burn-signal/{backend_name}"),
                "burn-signal/autodiff",
            ],
            &[],
            args.release,
            "extension backend tests",
            None,
        );
    }

    if backend != TestBackend::Flex {
        BackendTests::new(backend_name, true).run(&mut runner, args.release, &[])?;
    }

    if matches!(backend, TestBackend::Wgpu) {
        // Only the transfer tests need both CPU and WGSL in the same binary.
        for (suite, features) in [
            ("fusion", "std,cpu,wgpu,fusion"),
            ("no fusion", "std,cpu,wgpu"),
        ] {
            runner.test_crate(
                "burn-backend-tests",
                &[
                    "--no-default-features",
                    "--features",
                    features,
                    "--test",
                    "bool_transfer",
                ],
                args.release,
                &format!("CPU/WGSL bool transfer tests ({suite})"),
            )?;
        }
    }

    BackendTests::new(backend_name, false).run(&mut runner, args.release, &[])?;

    if matches!(backend, TestBackend::Flex) {
        // These targets need two concrete backends. Keep CPU runtime dependencies out of
        // the portable/no-std suites and run the shared suites with only Flex selected.
        let features = [
            "burn-backend-tests/flex,burn-backend-tests/cpu,burn-backend-tests/std",
            "burn-core/flex,burn-core/cpu,burn-core/std",
            "burn-dispatch/flex,burn-dispatch/cpu,burn-dispatch/std,burn-dispatch/autodiff",
            "burn/flex,burn/cpu,burn/std,burn/autodiff,burn/extension,burn/external,burn/optim",
        ]
        .join(",");
        // Dispatch unit tests and transfer integration targets share the same CPU stack.
        // Keep defaults disabled so the transfer tests do not enable fusion.
        group!("Tests: Flex/CPU transfer integration tests");
        let result = run_process(
            "cargo",
            &handle_test_args(
                &[
                    "test",
                    "--color",
                    "always",
                    "--no-default-features",
                    "-p",
                    "burn-backend-tests",
                    "-p",
                    "burn-dispatch",
                    "-p",
                    "burn-router",
                    "-p",
                    "burn-core",
                    "-p",
                    "burn",
                    "--features",
                    &features,
                    "--lib",
                    "--test",
                    "autodiff_transfer",
                    "--test",
                    "lazy_param_device",
                    "--test",
                    "layer_placement",
                    "--test",
                    "backend_extension_runtime",
                    "--test",
                    "autodiff_signal",
                    "--test",
                    "training_pipeline",
                ],
                args.release,
            ),
            None,
            None,
            "Flex/CPU transfer tests",
        );
        endgroup!();
        result?;
    }
    Ok(())
}

fn handle_gpu_tests(
    backend: TestBackend,
    args: &BurnTestCmdArgs,
    runner: &mut TestRunner,
) -> anyhow::Result<()> {
    set_burn_device(backend.into());
    let metadata = cargo_metadata::MetadataCommand::new().no_deps().exec()?;
    let jobs = args.jobs.map(|n| n.to_string());
    let threads = args.threads.map(|n| n.to_string());
    for fusion in [true, false] {
        let tests = BackendTests::gpu(backend, fusion, args);
        let mut targets = vec!["--lib", "--bins", "--examples"];
        for target in tests.integration_tests(&metadata) {
            targets.extend(["--test", target]);
        }
        if let Some(jobs) = &jobs {
            targets.extend(["--jobs", jobs]);
        }
        if args.test.is_some() || threads.is_some() || args.no_capture {
            targets.push("--");
        }
        if let Some(filter) = &args.test {
            targets.push(filter);
        }
        if let Some(threads) = &threads {
            targets.extend(["--test-threads", threads]);
        }
        if args.no_capture {
            targets.push("--nocapture");
        }
        tests.run(runner, args.release, &targets)?;
    }
    Ok(())
}

fn run_macos_standard_tests(release: bool) -> anyhow::Result<()> {
    set_burn_device("wgpu-msl");

    let mut cargo_test_args = handle_test_args(&["test", "--locked"], release);
    cargo_test_args.extend([
        "-p",
        "burn-backend-tests",
        "--no-default-features",
        "--features",
        "std,wgpu-msl,fusion",
    ]);
    let run_tests = |selection: &[&str], description: &str| {
        let mut args = cargo_test_args.clone();
        args.extend_from_slice(selection);
        run_process("cargo", &args, None, None, description)
    };

    // The full attention and KV-cache suites run nightly.
    run_tests(
        &[
            "--test",
            "tensor",
            "--test",
            "tensor_f16",
            "--",
            "--skip",
            "::module::attention::",
            "--skip",
            "::module::attention_cache::",
        ],
        "Metal tensor tests",
    )?;

    // Attention and convolution backward account for most slow autodiff cases.
    run_tests(
        &[
            "--test",
            "autodiff",
            "--test",
            "autodiff_f16",
            "--",
            "--skip",
            "::attention::",
            "--skip",
            "::conv1d::",
            "--skip",
            "::conv2d::",
            "--skip",
            "::conv3d::",
            "--skip",
            "::conv_transpose1d::",
            "--skip",
            "::conv_transpose2d::",
            "--skip",
            "::conv_transpose3d::",
            "--skip",
            "::deform_conv2d::",
        ],
        "Metal autodiff tests",
    )
}

/// GitHub's virtual device needs wgpu's Metal path. Native Metal requires Metal 3.
fn handle_macos_tests(release: bool, fusion: bool, runner: &mut TestRunner) -> anyhow::Result<()> {
    let device = "wgpu-msl";
    let mut tests = BackendTests::new(device, fusion);
    if fusion {
        tests.add("burn-wgpu", &["default", device]);
        tests.add("burn-core", &["default", device, "extension-tests"]);
        tests.add("burn-vision", &["default", device]);
    } else {
        runner.test_crate(
            "burn-cubecl",
            &["--lib", "--features", device, "tune::"],
            release,
            "GPU autotune tests",
        )?;
    }
    set_burn_device(device);
    tests.run(runner, release, &[])
}

fn run_test_group(
    packages: &[&str],
    features: &[&str],
    release: bool,
    description: &str,
) -> anyhow::Result<()> {
    TestRunner::default().test_group(packages, features, &[], release, description, None)
}

const EXCLUDE_CRATES: &[&str] = &[
    "burn-cpu",
    "burn-cuda",
    "burn-rocm",
    // Router unit tests run in the Flex/CPU group with external routing enabled.
    "burn-router",
    "burn-wgpu",
    // Requires wgpu runtime
    "burn-cubecl-fusion",
    // Backends are tested individually
    "burn-backend-tests",
    "burn-flex",
];

fn enumerate_examples() -> anyhow::Result<Vec<String>> {
    let metadata = cargo_metadata::MetadataCommand::new().no_deps().exec()?;

    let workspace_root = metadata.workspace_root.as_std_path();
    let examples_dir = workspace_root.join("examples");

    Ok(metadata
        .workspace_packages()
        .into_iter()
        .filter(|package| {
            // Check if the package's Cargo.toml lives inside the examples/ folder
            package.manifest_path.starts_with(&examples_dir)
        })
        .map(|package| package.name.to_string())
        .collect())
}

/// Discover opt-in feature coverage without maintaining another crate allowlist.
/// Apply the same platform/package exclusions as the workspace-default suite.
fn feature_test_group(
    metadata: &cargo_metadata::Metadata,
    feature: &str,
    excluded: &[String],
) -> (Vec<String>, Vec<String>) {
    let examples_dir = metadata.workspace_root.join("examples");
    let mut packages: Vec<_> = metadata
        .workspace_packages()
        .into_iter()
        .filter(|package| {
            !package.manifest_path.starts_with(&examples_dir)
                && !excluded.iter().any(|name| name == package.name.as_str())
                && package.features.contains_key(feature)
        })
        .collect();
    packages.sort_by(|a, b| a.name.cmp(&b.name));

    let mut features = Vec::new();
    for package in &packages {
        features.push(format!("{}/{feature}", package.name));
        // run_test_group disables defaults globally; restore each package's
        // defaults explicitly when that feature exists.
        if package.features.contains_key("default") {
            features.push(format!("{}/default", package.name));
        }
        // Execution tests need an explicit backend, including capture/replay coverage.
        if feature != "flex" && package.features.contains_key("flex") {
            features.push(format!("{}/flex", package.name));
        }
    }
    (
        packages
            .iter()
            .map(|package| package.name.to_string())
            .collect(),
        features,
    )
}

/// Run the requested workspace configurations without widening their feature sets.
fn handle_crate_tests(
    mut args: BurnTestCmdArgs,
    env: Environment,
    context: Context,
) -> anyhow::Result<()> {
    // Default `Target::Workspace`
    // Exclude crates that are not supported on CI
    args.exclude
        .extend(EXCLUDE_CRATES.iter().map(|&s| s.to_string()));
    // Exclude examples
    // workspace feature unification will cause binary bloat with examples default features
    args.exclude.extend(enumerate_examples()?);

    // Burn remote tests don't work on windows for now
    #[cfg(target_os = "windows")]
    {
        args.exclude.extend(vec!["burn-remote".to_string()]);
    };

    if matches!(args.ci, CiTestType::Crates) {
        // Select the execution backend explicitly now that defaults are backend-free.
        let metadata = cargo_metadata::MetadataCommand::new().no_deps().exec()?;
        let (_, features) = feature_test_group(&metadata, "flex", &args.exclude);
        args.features.get_or_insert_with(Vec::new).extend(features);
        // The linalg-backed layers are opt-in; keep their tests covered.
        if !args.exclude.iter().any(|name| name == "burn-nn") {
            args.features
                .get_or_insert_with(Vec::new)
                .push("burn-nn/linalg".to_string());
        }
        set_burn_device("flex"); // default device for base tests
        base_commands::test::handle_command(
            args.clone().try_into().unwrap(),
            env.clone(),
            context.clone(),
        )?;
        // Capture is intentionally opt-in, so workspace-default tests don't compile
        // the dispatch, tensor, core, or facade integration tests that exercise it.
        if !args.exclude.iter().any(|name| name == "burn") {
            super::validate::check_backend_features()?;
        }
        let metadata = cargo_metadata::MetadataCommand::new().no_deps().exec()?;
        let (packages, features) = feature_test_group(&metadata, "capture", &args.exclude);
        run_test_group(
            &packages.iter().map(String::as_str).collect::<Vec<_>>(),
            &features.iter().map(String::as_str).collect::<Vec<_>>(),
            args.release,
            "std with graph capture",
        )?;
    } else {
        // Both websocket endpoints use Flex, including when remote fusion is enabled.
        #[cfg(target_os = "linux")]
        if !args.exclude.iter().any(|name| name == "burn-remote") {
            for features in ["client,server,websocket", "client,server,websocket,fusion"] {
                build_helpers::custom_crates_tests(
                    vec!["burn-remote"],
                    handle_test_args(
                        &[
                            "--no-default-features",
                            "--features",
                            features,
                            "--test",
                            "websocket",
                            "bool_transfer::",
                        ],
                        args.release,
                    ),
                    None,
                    None,
                    "remote bool transfer tests",
                )?;
            }
        }

        // The relocated websocket FFT test requires explicit server features.
        #[cfg(target_os = "linux")]
        if !args.exclude.iter().any(|name| name == "burn-signal") {
            for features in ["flex,std,remote-tests", "flex,std,remote-tests,fusion"] {
                build_helpers::custom_crates_tests(
                    vec!["burn-signal"],
                    handle_test_args(
                        &[
                            "--no-default-features",
                            "--features",
                            features,
                            "--test",
                            "remote",
                        ],
                        args.release,
                    ),
                    None,
                    None,
                    "signal FFT over websocket",
                )?;
            }
        }

        // Keep all-features coverage in this shard to avoid consuming
        // another runner from the organization's concurrency limit.
        build_helpers::custom_crates_tests(
            vec!["burn-dataset"],
            handle_test_args(&["--all-features"], args.release),
            None,
            None,
            "std dataset all features",
        )?;

        // Both suites use Flex; share their training and model dependencies.
        set_burn_device("flex");
        run_test_group(
            &["burn-vision", "burn-train"],
            &[
                "burn-vision/default",
                "burn-vision/flex",
                "burn-vision/loss",
                "burn-train/default",
                "burn-train/rl",
                "burn-train/vision",
            ],
            args.release,
            "std vision and training (flex)",
        )?;
    }
    Ok(())
}

pub(crate) fn handle_command(
    mut args: BurnTestCmdArgs,
    env: Environment,
    context: Context,
) -> anyhow::Result<()> {
    if cfg!(target_os = "linux")
        && matches!(
            args.ci,
            CiTestType::GcpWgpuRunner | CiTestType::GcpVulkanRunner
        )
    {
        // These GCP runners use x86_64 Linux. Handle shutdown crashes per test binary so
        // Cargo still runs the remaining integration tests and preserves real failures.
        // TODO: Investigate GPU shutdown and remove this workaround once it is fixed.
        let mut runner = std::env::current_exe()?.into_os_string();
        runner.push(" wgpu-test-runner");
        // SAFETY: xtask configures the environment before spawning test processes.
        unsafe {
            std::env::set_var("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER", runner);
        }
    }

    match context {
        Context::NoStd => {
            // burn-flex's unit tests use `std::f32::consts` and bare `vec!`
            // macros directly in test modules, so they only compile under std.
            // The build step (`xtask build --no-std`) still validates that
            // the crate itself compiles as no_std via `cargo build`, which
            // does not pull in test modules.
            let no_std_test_crates: Vec<&str> = NO_STD_CRATES
                .iter()
                .copied()
                .filter(|&c| c != "burn-flex" && c != "burn-optim")
                .collect();
            ["Default"].iter().try_for_each(|test_target| {
                let mut test_args = vec!["--no-default-features"];
                if *test_target != "Default" {
                    test_args.extend(vec!["--target", *test_target]);
                }
                build_helpers::custom_crates_tests(
                    no_std_test_crates.clone(),
                    handle_test_args(&test_args, args.release),
                    None,
                    None,
                    "no-std",
                )
            })?;
            handle_backend_tests(args.clone().try_into().unwrap(), TestBackend::Flex, context)?;

            Ok(())
        }
        Context::Std => {
            let mut runner = TestRunner::new(args.keep_going);
            // 1) Tests with default features
            // ------------------------------
            match args.ci {
                CiTestType::Backends | CiTestType::GithubRunner => {
                    // Backend ops
                    handle_backend_tests(
                        args.clone().try_into().unwrap(),
                        TestBackend::Flex,
                        context.clone(),
                    )?;

                    // Native FFT kernels are opt-in, but keep their backend unit tests covered.
                    build_helpers::custom_crates_tests(
                        vec!["burn-flex"],
                        handle_test_args(&["--features", "fft"], args.release),
                        None,
                        None,
                        "Flex backend with FFT kernels",
                    )?;
                }
                CiTestType::Crates | CiTestType::CratesFeatures => {
                    handle_crate_tests(args.clone(), env.clone(), context.clone())?;
                }
                CiTestType::Examples => {
                    // NOTE: for the examples we simply run `cargo checks` (no tests, faster validation)
                    // TODO: switch to `cargo xtask build` or `check` eventually instead of including this in the tests
                    args.target = Target::AllPackages;
                    args.only.extend(enumerate_examples()?);
                    base_commands::compile::handle_command(
                        args.clone().try_into().unwrap(),
                        env.clone(),
                        context.clone(),
                    )?;
                }
                CiTestType::GithubMacRunner => {
                    run_macos_standard_tests(args.release)?;
                }
                CiTestType::GithubMacRunnerFusion => {
                    handle_macos_tests(args.release, true, &mut runner)?;
                }
                CiTestType::GithubMacRunnerNoFusion => {
                    handle_macos_tests(args.release, false, &mut runner)?;
                }
                CiTestType::GcpCudaRunner => {
                    handle_gpu_tests(TestBackend::Cuda, &args, &mut runner)?
                }
                CiTestType::GcpVulkanRunner => {
                    handle_gpu_tests(TestBackend::Vulkan, &args, &mut runner)?
                }
                CiTestType::GcpWgpuRunner => {
                    handle_gpu_tests(TestBackend::Wgpu, &args, &mut runner)?
                }
            }

            runner.finish()
        }
        Context::All => Context::value_variants()
            .iter()
            .filter(|ctx| **ctx != Context::All)
            .try_for_each(|ctx| handle_command(args.clone(), env.clone(), ctx.clone())),
    }
}

fn handle_test_args<'a>(args: &'a [&'a str], release: bool) -> Vec<&'a str> {
    let mut args = args.to_vec();
    if release {
        args.push("--release");
    }
    args
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Command;
    use tracel_xtask::prelude::{XtaskArgs, clap::Parser};

    #[test]
    fn gpu_groups_select_device_compatible_integration_tests() {
        let metadata = cargo_metadata::MetadataCommand::new()
            .no_deps()
            .exec()
            .unwrap();
        for backend in [TestBackend::Wgpu, TestBackend::Vulkan, TestBackend::Cuda] {
            let runner = format!("gcp-{backend}-runner");
            let Command::Test(args) =
                XtaskArgs::<Command>::parse_from(["xtask", "test", "--ci", &runner]).command
            else {
                unreachable!()
            };
            for fusion in [true, false] {
                let tests = BackendTests::gpu(backend, fusion, &args);
                let targets = tests.integration_tests(&metadata);
                assert!(targets.contains("tensor") && targets.contains("backend"));
                assert_eq!(
                    targets.contains("bool_transfer"),
                    backend == TestBackend::Wgpu
                );
                assert!(!targets.contains("autodiff_transfer"));
                assert!(!targets.contains("layer_placement"));
            }
        }
    }
}
