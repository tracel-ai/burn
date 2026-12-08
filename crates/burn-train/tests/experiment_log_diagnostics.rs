//! Run the installer in a child process so the test can capture its stderr.

#![cfg(any(unix, windows))]

use burn_train::{ApplicationLoggerInstaller, FileApplicationLoggerInstaller};
use std::{fs, process::Command};

#[test]
fn open_failure_is_reported_once_with_an_application_logger() {
    const CHILD: &str = "BURN_TEST_APPLICATION_LOGGER_CHILD";
    if std::env::var_os(CHILD).is_some() {
        report_failed_open_with_application_logger();
        return;
    }

    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "open_failure_is_reported_once_with_an_application_logger",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(output.status.success(), "{stdout}\n{stderr}");
    assert!(
        stderr.contains("Failed to install the experiment logger: Failed to open"),
        "{stderr}"
    );
    assert_eq!(stderr.matches("Failed to open").count(), 1, "{stderr}");
}

fn report_failed_open_with_application_logger() {
    log::set_logger(&StderrLogger).unwrap();
    log::set_max_level(log::LevelFilter::Warn);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("directory.log");
    fs::create_dir(&path).unwrap();
    let error = FileApplicationLoggerInstaller::new(&path)
        .install()
        .expect_err("opening a directory as a log file should fail");
    log::warn!("Failed to install the experiment logger: {error}");
}

struct StderrLogger;

impl log::Log for StderrLogger {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        eprintln!("{}", record.args());
    }

    fn flush(&self) {}
}
