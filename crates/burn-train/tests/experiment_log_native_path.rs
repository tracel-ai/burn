//! The file logger owns process-wide tracing, so this test runs in its own process.

#![cfg(target_os = "linux")]

use burn_train::{ApplicationLoggerInstaller, FileApplicationLoggerInstaller};
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;

#[test]
fn experiment_log_preserves_native_paths() {
    let dir = tempfile::tempdir().unwrap();
    let active = dir.path().join(OsStr::from_bytes(b"experiment-\xff.log"));

    FileApplicationLoggerInstaller::new(&active)
        .install()
        .unwrap();
    log::info!("logged at the native path");

    let logs = std::fs::read_to_string(active).unwrap();
    assert!(logs.contains("logged at the native path"));

    let requested = dir.path().join(OsStr::from_bytes(b"experiment-\xfe.log"));
    let error = FileApplicationLoggerInstaller::new(&requested)
        .install()
        .expect_err("requesting a second path should fail");
    assert!(error.contains(r"experiment-\xFF.log"), "{error}");
    assert!(error.contains(r"experiment-\xFE.log"), "{error}");
}
