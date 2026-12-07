//! The file logger owns process-wide tracing, so this test runs in its own process.

#![cfg(target_os = "linux")]

use burn_train::{ApplicationLoggerInstaller, FileApplicationLoggerInstaller};
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;

#[test]
fn experiment_log_uses_the_exact_native_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(OsStr::from_bytes(b"experiment-\xff.log"));

    FileApplicationLoggerInstaller::new(&path)
        .install()
        .unwrap();
    log::info!("logged at the native path");

    let logs = std::fs::read_to_string(path).unwrap();
    assert!(logs.contains("logged at the native path"));
}
