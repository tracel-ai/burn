use tracel_xtask::{prelude::*, utils::process::run_process};

#[derive(Default)]
pub(super) struct TestRunner {
    keep_going: bool,
    failures: Vec<String>,
}

impl TestRunner {
    pub(super) fn new(keep_going: bool) -> Self {
        Self {
            keep_going,
            ..Self::default()
        }
    }

    pub(super) fn keep_going(&self) -> bool {
        self.keep_going
    }

    pub(super) fn test_crate(
        &mut self,
        package: &str,
        args: &[&str],
        release: bool,
        description: &str,
    ) -> anyhow::Result<()> {
        let mut cargo_args = vec!["-p", package];
        cargo_args.extend_from_slice(args);
        self.run_cargo_test(&cargo_args, release, description, None)
    }

    pub(super) fn test_group(
        &mut self,
        packages: &[&str],
        features: &[&str],
        release: bool,
        description: &str,
        environment: Option<String>,
    ) -> anyhow::Result<()> {
        // An empty discovered group must not turn into an implicit workspace test.
        if packages.is_empty() {
            return Ok(());
        }
        let mut features = features.join(",");
        if environment.is_some() {
            features.push_str(",burn-backend-tests/shared-environment");
        }
        let mut args = vec!["--no-default-features", "--features", &features];
        for package in packages {
            args.extend(["-p", package]);
        }

        // One invocation lets Cargo unify dependency features across these packages.
        self.run_cargo_test(&args, release, description, environment.as_deref())
    }

    pub(super) fn finish(self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.failures.is_empty(),
            "{} test suite(s) failed:\n- {}",
            self.failures.len(),
            self.failures.join("\n- ")
        );
        Ok(())
    }
}

impl TestRunner {
    pub(super) fn run_cargo_test(
        &mut self,
        args: &[&str],
        release: bool,
        description: &str,
        environment: Option<&str>,
    ) -> anyhow::Result<()> {
        let mut cargo_args = vec!["test", "--color", "always"];
        if release {
            cargo_args.push("--release");
        }
        if self.keep_going {
            cargo_args.push("--no-fail-fast");
        }
        cargo_args.extend_from_slice(args);

        group!("Tests: {}", description);
        let envs = environment.map(|name| {
            println!("CubeCL environment: {name}");
            [("CUBECL_ENVIRONMENT", name)].into()
        });
        let result = run_process("cargo", &cargo_args, envs, None, description);
        endgroup!();
        self.record_failure(description, result)
    }

    fn record_failure(
        &mut self,
        description: &str,
        result: anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        match result {
            Err(error) if self.keep_going => {
                log::error!("{error:#}");
                self.failures.push(description.to_owned());
                Ok(())
            }
            result => result,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TestRunner;
    use tracel_xtask::prelude::anyhow;

    #[test]
    fn keep_going_reports_all_failed_suites() {
        let mut runner = TestRunner::new(true);
        runner
            .record_failure("autotune", Err(anyhow::anyhow!("snapshot mismatch")))
            .unwrap();
        runner.record_failure("fusion", Ok(())).unwrap();
        runner
            .record_failure("no fusion", Err(anyhow::anyhow!("test assertion")))
            .unwrap();

        assert_eq!(
            runner.finish().unwrap_err().to_string(),
            "2 test suite(s) failed:\n- autotune\n- no fusion"
        );
    }

    #[test]
    fn default_runner_returns_the_first_error_immediately() {
        let mut runner = TestRunner::default();
        let error = runner
            .record_failure("autotune", Err(anyhow::anyhow!("snapshot mismatch")))
            .unwrap_err();

        assert_eq!(error.to_string(), "snapshot mismatch");
    }
}
