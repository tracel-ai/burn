//! The global logger is installed in a child process so the test can capture stderr.

#![cfg(any(unix, windows))]

use burn_train::{ApplicationLoggerInstaller, FileApplicationLoggerInstaller};
use std::{fs, process::Command};

#[test]
fn experiment_log_recovers_after_a_failed_open() {
    const CHILD: &str = "BURN_TEST_EXPERIMENT_LOG_RECOVERY_CHILD";
    if std::env::var_os(CHILD).is_some() {
        retry_at_another_path();
        return;
    }

    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "experiment_log_recovers_after_a_failed_open"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("running 1 test"),
        "{stdout}\n{stderr}"
    );
    assert!(
        stderr
            .lines()
            .any(|line| line.starts_with("Failed to open '") && line.contains("directory.log':")),
        "{stderr}"
    );
}

fn retry_at_another_path() {
    let dir = tempfile::tempdir().unwrap();
    let invalid = dir.path().join("directory.log");
    fs::create_dir(&invalid).unwrap();
    FileApplicationLoggerInstaller::new(&invalid)
        .install()
        .expect_err("opening a directory as a log file should fail");

    let path = dir.path().join("nested").join("experiment.log");
    FileApplicationLoggerInstaller::new(&path)
        .install()
        .unwrap();
    log::info!("logged after the retry");

    let logs = fs::read_to_string(path).unwrap();
    assert!(logs.contains("logged after the retry"));
}
