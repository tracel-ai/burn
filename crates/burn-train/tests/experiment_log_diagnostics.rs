//! Each test uses a child process to isolate global logging state.

#![cfg(any(unix, windows))]

use burn_train::{ApplicationLoggerInstaller, FileApplicationLoggerInstaller};
use std::{fs, process::Command};

#[test]
fn open_failure_is_reported_once_with_an_application_logger() {
    let Some(stderr) = run_in_child(
        "open_failure_is_reported_once_with_an_application_logger",
        || {
            log::set_logger(&StderrLogger).unwrap();
            log::set_max_level(log::LevelFilter::Warn);

            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("directory.log");
            fs::create_dir(&path).unwrap();
            let error = FileApplicationLoggerInstaller::new(&path)
                .install()
                .expect_err("opening a directory as a log file should fail");
            log::warn!("Failed to install the experiment logger: {error}");
        },
    ) else {
        return;
    };

    assert!(
        stderr.contains("Failed to install the experiment logger: Failed to open"),
        "{stderr}"
    );
    assert_eq!(stderr.matches("Failed to open").count(), 1, "{stderr}");
}

#[cfg(target_os = "linux")]
#[test]
fn different_native_paths_are_distinguishable_in_the_warning() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

    run_in_child(
        "different_native_paths_are_distinguishable_in_the_warning",
        || {
            let dir = tempfile::tempdir().unwrap();
            let active = dir.path().join(OsStr::from_bytes(b"experiment-\xff.log"));
            let requested = dir.path().join(OsStr::from_bytes(b"experiment-\xfe.log"));
            FileApplicationLoggerInstaller::new(&active)
                .install()
                .unwrap();
            let error = FileApplicationLoggerInstaller::new(&requested)
                .install()
                .expect_err("requesting a second path should fail");
            assert!(error.contains(r"experiment-\xFF.log"), "{error}");
            assert!(error.contains(r"experiment-\xFE.log"), "{error}");
        },
    );
}

fn run_in_child(test: &str, run: impl FnOnce()) -> Option<String> {
    const CHILD: &str = "BURN_TEST_APPLICATION_LOGGER_CHILD";
    if std::env::var_os(CHILD).is_some() {
        run();
        return None;
    }

    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("running 1 test"),
        "{stdout}\n{stderr}"
    );
    Some(stderr.into_owned())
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
