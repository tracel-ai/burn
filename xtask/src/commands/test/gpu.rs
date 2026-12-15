//! GCP test jobs use one Cargo graph per fusion mode. Keep the CubeCL and CubeK
//! dependency trees identical so Cargo can reuse their release artifacts.

use super::{BurnTestCmdArgs, TestBackend, TestRunner, set_burn_device, test_environment};
use std::collections::BTreeSet;
use tracel_xtask::prelude::anyhow;

const SUITES: [&str; 3] = ["burn-backend-tests", "burn-linalg", "burn-signal"];

pub(super) fn run(
    backend: TestBackend,
    args: &BurnTestCmdArgs,
    runner: &mut TestRunner,
) -> anyhow::Result<()> {
    let device = backend.to_string();
    set_burn_device(&device);
    let metadata = cargo_metadata::MetadataCommand::new().no_deps().exec()?;
    for fusion in [true, false] {
        let group = Group::new(&backend, fusion, args);
        let mode = if fusion {
            "with fusion"
        } else {
            "without fusion"
        };
        let mut targets = vec!["--lib", "--bins", "--examples"];
        for target in group.integration_tests(&metadata) {
            targets.extend(["--test", target]);
        }
        let jobs = args.jobs.map(|n| n.to_string());
        if let Some(jobs) = &jobs {
            targets.extend(["--jobs", jobs]);
        }
        let threads = args.threads.map(|n| n.to_string());
        if args.test.is_some() || threads.is_some() || args.no_capture {
            targets.push("--");
            if let Some(filter) = &args.test {
                targets.push(filter);
            }
            if let Some(threads) = &threads {
                targets.extend(["--test-threads", threads]);
            }
            if args.no_capture {
                targets.push("--nocapture");
            }
        }
        let features = group
            .features
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        runner.test_group(
            &group.packages,
            &features,
            &targets,
            args.release,
            &format!("{device} tests {mode}"),
            test_environment(&device, fusion),
        )?;
    }
    Ok(())
}

struct Group {
    packages: Vec<&'static str>,
    features: Vec<String>,
}

impl Group {
    fn new(backend: &TestBackend, fusion: bool, args: &BurnTestCmdArgs) -> Self {
        let mut group = Self {
            packages: Vec::new(),
            features: args.features.clone().unwrap_or_default(),
        };
        let runtime = backend.to_string();

        // Only WGPU links the CPU runtime, for the CPU/WGSL bool_transfer target.
        group.add("burn-backend-tests", &["std", &runtime]);
        if *backend == TestBackend::Wgpu {
            group.features.push("burn-backend-tests/cpu".into());
        }
        group.add("burn-linalg", &["std", &runtime, "autotune"]);
        group.add("burn-signal", &["std", &runtime, "autotune", "autodiff"]);
        if fusion {
            group.features.extend(SUITES.map(|p| format!("{p}/fusion")));
            // Includes the autotune unit tests. The defaults turn on fusion.
            group.add("burn-cubecl", &["default", &runtime]);
        } else {
            // Both CubeCL test crates pull in cubecl/test-runtime. Testing the
            // standalone fusion library here does not enable fusion on the backend.
            group.add_unit(args, "burn-cubecl-fusion", &["default"]);
        }
        if matches!(backend, TestBackend::Vulkan | TestBackend::Wgpu) {
            // Core and vision bring transitive features used by CubeCL in both
            // graphs. Their defaults would enable fusion on the second build.
            let api = if *backend == TestBackend::Wgpu {
                "webgpu"
            } else {
                "vulkan"
            };
            let base = if fusion { "default" } else { "std" };
            group.add_unit(args, "burn-core", &[base, api]);
            group.add_unit(args, "burn-vision", &[base, api]);
            if fusion {
                group.add_unit(args, "burn-wgpu", &["default", api]);
                group.add_unit(args, "burn-optim", &["default"]);
                group.add_unit(args, "burn-nn", &["default"]);
            }
        }
        group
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
            .filter(|p| SUITES.contains(&p.name.as_str()))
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
        let Command::Test(args) =
            XtaskArgs::<Command>::parse_from(["xtask", "test", "--ci", "gcp-wgpu-runner"]).command
        else {
            unreachable!()
        };
        for backend in [TestBackend::Wgpu, TestBackend::Vulkan, TestBackend::Cuda] {
            for fusion in [true, false] {
                let group = Group::new(&backend, fusion, &args);
                let tests = group.integration_tests(&metadata);
                assert!(tests.contains("tensor") && tests.contains("backend"));
                assert_eq!(
                    tests.contains("bool_transfer"),
                    backend == TestBackend::Wgpu
                );
                assert!(!tests.contains("autodiff_transfer"));
                assert!(!tests.contains("layer_placement"));
            }
        }
    }
}
