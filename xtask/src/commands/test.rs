use std::{
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
};

use tracel_xtask::{
    prelude::{clap::ValueEnum, *},
    utils::process::run_process,
};

use crate::NO_STD_CRATES;

#[macros::extend_command_args(TestCmdArgs, Target, TestSubCommand)]
pub struct BurnTestCmdArgs {
    /// Test in CI mode which excludes unsupported crates.
    #[arg(long)]
    pub ci: CiTestType,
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
    GithubMacRunner,
    /// Fused Metal tensor and autodiff tests for PRs and pushes to main.
    GithubMacRunnerStandard,
    GithubMacRunnerFusion,
    GithubMacRunnerNoFusion,
    GcpCudaRunner,
    GcpVulkanRunner,
    GcpWgpuRunner,
}

#[derive(Debug, Clone, ValueEnum, PartialEq, strum::Display)]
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

pub(crate) fn handle_backend_tests(
    args: TestCmdArgs,
    backend: TestBackend,
    context: Context,
) -> anyhow::Result<()> {
    let backend_name = backend.to_string();
    set_burn_device(&backend_name); // default device

    let mut test_args = vec!["--no-default-features", "--features", &backend_name];
    if !matches!(context, Context::NoStd) {
        test_args.extend(["--features", "std"])
    }

    let linalg_backend = format!("burn-linalg/{backend_name}");
    let signal_backend = format!("burn-signal/{backend_name}");
    let extension_packages = vec!["burn-linalg", "burn-signal"];
    let mut extension_features = vec![linalg_backend.as_str()];
    if !matches!(context, Context::NoStd) {
        extension_features.extend(["burn-linalg/std", "burn-linalg/autotune"]);
    }
    extension_features.extend([signal_backend.as_str(), "burn-signal/autodiff"]);
    if !matches!(context, Context::NoStd) {
        extension_features.extend(["burn-signal/std", "burn-signal/autotune"]);
    }

    // TODO: Re-enable collective (all-reduce) tests once NCCL is installed and loadable on
    // the CUDA CI runners. The documented runner image setup does not install NCCL.
    // if matches!(backend, TestBackend::Cuda) {
    //     // Collective (all-reduce) tests require a CUDA build with NCCL, which the CI runner
    //     // provides. Kept behind its own feature so plain `--features cuda` still works without it.
    //     test_args.extend(["--features", "distributed"]);
    // }

    if !matches!(backend, TestBackend::Flex) {
        // Fusion enabled tests first
        let mut fusion_args = test_args.clone();
        fusion_args.extend(["--features", "fusion"]);

        build_helpers::custom_crates_tests(
            vec!["burn-backend-tests"],
            handle_test_args(&fusion_args, args.release),
            None,
            None,
            "fusion backend tests",
        )?;

        let mut extension_fusion_features = extension_features.clone();
        extension_fusion_features.extend(["burn-linalg/fusion", "burn-signal/fusion"]);
        run_test_group(
            &extension_packages,
            &extension_fusion_features,
            args.release,
            "linalg and signal fusion backend tests",
        )?;
    }

    if matches!(backend, TestBackend::Wgpu) && matches!(context, Context::Std) {
        for (features, remote_features) in [
            ("std,cpu,wgpu,fusion", "client,server,websocket,fusion"),
            ("std,cpu,wgpu", "client,server,websocket"),
        ] {
            build_helpers::custom_crates_tests(
                vec!["burn-backend-tests"],
                handle_test_args(
                    &[
                        "--no-default-features",
                        "--features",
                        features,
                        "--test",
                        "bool_transfer",
                    ],
                    args.release,
                ),
                None,
                None,
                "CPU/WGSL bool transfer tests",
            )?;
            build_helpers::custom_crates_tests(
                vec!["burn-remote"],
                handle_test_args(
                    &[
                        "--no-default-features",
                        "--features",
                        remote_features,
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

    let group_cpu_tests = matches!(backend, TestBackend::Flex) && matches!(context, Context::Std);
    if group_cpu_tests {
        // Keep each backend separate, and leave SIMD/threading defaults to the
        // standalone backend crate tests. The extension suites request autotuning.
        let mut packages = vec!["burn-backend-tests"];
        packages.extend_from_slice(&extension_packages);
        let backend_feature = format!("burn-backend-tests/{backend_name}");
        let mut features = extension_features.clone();
        features.extend([backend_feature.as_str(), "burn-backend-tests/std"]);
        run_test_group(
            &packages,
            &features,
            args.release,
            &format!("{backend_name} backend and extension tests"),
        )?;
    } else {
        build_helpers::custom_crates_tests(
            vec!["burn-backend-tests"],
            handle_test_args(&test_args, args.release),
            None,
            None,
            "backend tests",
        )?;
    }

    if matches!(backend, TestBackend::Flex) && matches!(context, Context::Std) {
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

    if !group_cpu_tests {
        run_test_group(
            &extension_packages,
            &extension_features,
            args.release,
            "extension backend tests",
        )?;
    }
    Ok(())
}

fn run_crate_unit_tests(packages: &[&str], args: &TestCmdArgs) -> anyhow::Result<()> {
    let mut selected = args.clone();
    selected.only = packages
        .iter()
        .filter(|package| args.only.is_empty() || args.only.iter().any(|only| only == *package))
        .map(|package| (*package).to_owned())
        .collect();
    // An empty selection means all crates to xtask, so skip an empty intersection.
    if selected.only.is_empty() {
        return Ok(());
    }
    base_commands::test::run_unit(&Target::Crates, &selected)
}

fn run_gpu_autotune_tests(runtime: &str, release: bool) -> anyhow::Result<()> {
    build_helpers::custom_crates_tests(
        vec!["burn-cubecl"],
        handle_test_args(&["--lib", "--features", runtime, "tune::"], release),
        None,
        None,
        "GPU autotune tests",
    )
}

enum MacosTestSuite {
    Fusion,
    NoFusion,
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
    run_macos_attention_tests(&cargo_test_args)?;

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

fn run_macos_attention_tests(cargo_test_args: &[&str]) -> anyhow::Result<()> {
    let tests = [
        "tensor::float::module::attention::test_attention_causal_chunk",
        "tensor::float::module::attention::test_attention_decode_steps",
    ];
    let mut child = Command::new("cargo")
        .args(cargo_test_args)
        .args(["--test", "tensor", "--", "--exact"])
        .args(tests)
        .stdout(Stdio::piped())
        .spawn()?;

    // An exact libtest filter can succeed after matching no tests.
    let expected = format!("test result: ok. {} passed;", tests.len());
    let mut reader = BufReader::new(child.stdout.take().expect("Cargo stdout is piped"));
    let mut stdout = std::io::stdout().lock();
    let mut line = Vec::new();
    let mut passed = false;
    while reader.read_until(b'\n', &mut line)? != 0 {
        stdout.write_all(&line)?;
        passed |= String::from_utf8_lossy(&line).contains(&expected);
        line.clear();
    }

    let status = child.wait()?;
    anyhow::ensure!(
        status.success(),
        "Metal attention tests failed with {status}"
    );
    anyhow::ensure!(
        passed,
        "Expected {} passing Metal attention tests",
        tests.len()
    );
    Ok(())
}

/// Compile compatible Metal suites together instead of rebuilding their shared GPU stack
/// for every package. Keep defaults out of the non-fusion group: the WGPU, core, and
/// vision defaults enable fusion transitively.
///
/// The suites run on wgpu's Metal path: cubecl's own Metal runtime needs Metal 3, which the
/// GitHub macOS runners' paravirtual device lacks.
fn handle_macos_tests(release: bool, suite: MacosTestSuite) -> anyhow::Result<()> {
    set_burn_device("wgpu-msl");

    let mut packages = vec!["burn-backend-tests", "burn-linalg", "burn-signal"];
    let mut features = vec![
        "burn-backend-tests/wgpu-msl",
        "burn-backend-tests/std",
        "burn-linalg/wgpu-msl",
        "burn-linalg/std",
        "burn-linalg/autotune",
        "burn-signal/wgpu-msl",
        "burn-signal/std",
        "burn-signal/autodiff",
        "burn-signal/autotune",
    ];

    if matches!(suite, MacosTestSuite::NoFusion) {
        return run_test_group(&packages, &features, release, "Metal without fusion");
    }

    packages.extend(["burn-wgpu", "burn-core", "burn-vision"]);
    features.extend([
        "burn-backend-tests/fusion",
        "burn-linalg/fusion",
        "burn-signal/fusion",
        // Extension tests share this Metal/Fusion build and use BURN_DEVICE=wgpu-msl.
        "burn-core/extension-tests",
        // Preserve the default-feature coverage of the former standalone crate tests.
        // Qualify every feature so adding a package cannot enable its namesake feature.
        "burn-wgpu/default",
        "burn-wgpu/wgpu-msl",
        "burn-core/default",
        "burn-core/wgpu-msl",
        "burn-vision/default",
        "burn-vision/wgpu-msl",
    ]);
    run_test_group(&packages, &features, release, "Metal with fusion")
}

fn run_test_group(
    packages: &[&str],
    features: &[&str],
    release: bool,
    description: &str,
) -> anyhow::Result<()> {
    // An empty discovered group must not turn into an implicit workspace test.
    if packages.is_empty() {
        return Ok(());
    }
    let features = features.join(",");
    let mut args = vec!["test", "--color", "always", "--no-default-features"];
    for package in packages {
        args.extend(["-p", package]);
    }
    args.extend(["--features", &features]);
    if release {
        args.push("--release");
    }

    // custom_crates_tests loops over packages and invokes Cargo once per package.
    // One invocation is required here for Cargo to unify their dependency features.
    group!("Tests: {}", description);
    let result = run_process("cargo", &args, None, None, description);
    endgroup!();
    result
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
                    run_gpu_autotune_tests("wgpu-msl", args.release)?;
                    handle_macos_tests(args.release, MacosTestSuite::Fusion)?;
                    handle_macos_tests(args.release, MacosTestSuite::NoFusion)?;
                }
                CiTestType::GithubMacRunnerStandard => {
                    run_macos_standard_tests(args.release)?;
                }
                CiTestType::GithubMacRunnerFusion => {
                    handle_macos_tests(args.release, MacosTestSuite::Fusion)?;
                }
                CiTestType::GithubMacRunnerNoFusion => {
                    run_gpu_autotune_tests("wgpu-msl", args.release)?;
                    handle_macos_tests(args.release, MacosTestSuite::NoFusion)?;
                }
                CiTestType::GcpCudaRunner => {
                    run_gpu_autotune_tests("cuda", args.release)?;
                    handle_backend_tests(
                        args.clone().try_into().unwrap(),
                        TestBackend::Cuda,
                        context,
                    )?;
                }
                CiTestType::GcpVulkanRunner => {
                    run_gpu_autotune_tests("vulkan", args.release)?;
                    handle_backend_tests(
                        args.clone().try_into().unwrap(),
                        TestBackend::Vulkan,
                        context,
                    )?;

                    let mut args_vulkan = args.clone();
                    args_vulkan
                        .features
                        .get_or_insert_with(Vec::new)
                        .push("vulkan".to_string());

                    let args_vulkan = args_vulkan.try_into().unwrap();
                    run_crate_unit_tests(&["burn-wgpu", "burn-core", "burn-vision"], &args_vulkan)?;

                    // Enable burn-core/vulkan
                    args.features
                        .get_or_insert_with(Vec::new)
                        .push("burn-core/vulkan".to_string());
                    let args_vulkan = args.clone().try_into().unwrap();
                    run_crate_unit_tests(&["burn-optim", "burn-nn"], &args_vulkan)?;
                }
                CiTestType::GcpWgpuRunner => {
                    run_gpu_autotune_tests("wgpu", args.release)?;
                    handle_backend_tests(
                        args.clone().try_into().unwrap(),
                        TestBackend::Wgpu,
                        context,
                    )?;
                    run_crate_unit_tests(
                        &["burn-cubecl-fusion"],
                        &args.clone().try_into().unwrap(),
                    )?;

                    let mut args_wgpu = args.clone();
                    args_wgpu
                        .features
                        .get_or_insert_with(Vec::new)
                        .push("webgpu".to_string());

                    let args_wgpu = args_wgpu.try_into().unwrap();
                    run_crate_unit_tests(&["burn-wgpu", "burn-core", "burn-vision"], &args_wgpu)?;

                    // Enable burn-core/webgpu
                    args.features
                        .get_or_insert_with(Vec::new)
                        .push("burn-core/webgpu".to_string());
                    let args_wgpu = args.clone().try_into().unwrap();
                    run_crate_unit_tests(&["burn-optim", "burn-nn"], &args_wgpu)?;
                }
            }

            Ok(())
        }
        Context::All => Context::value_variants()
            .iter()
            .filter(|ctx| **ctx != Context::All)
            .try_for_each(|ctx| {
                handle_command(
                    BurnTestCmdArgs {
                        command: args.command.clone(),
                        target: args.target.clone(),
                        exclude: args.exclude.clone(),
                        only: args.only.clone(),
                        threads: args.threads,
                        jobs: args.jobs,
                        ci: args.ci.clone(),
                        features: args.features.clone(),
                        no_default_features: args.no_default_features,
                        release: args.release,
                        test: args.test.clone(),
                        force: args.force,
                        no_capture: args.no_capture,
                        miri: args.miri,
                    },
                    env.clone(),
                    ctx.clone(),
                )
            }),
    }
}

fn handle_test_args<'a>(args: &'a [&'a str], release: bool) -> Vec<&'a str> {
    let mut args = args.to_vec();
    if release {
        args.push("--release");
    }
    args
}
