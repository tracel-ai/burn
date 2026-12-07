//! The experiment log file holds the process's global tracing subscriber, so this file runs alone in
//! its process.

use burn_train::{ApplicationLoggerInstaller, FileApplicationLoggerInstaller};
use tracing_core::Dispatch;

#[test]
fn experiment_log_stays_in_the_first_file() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.log");
    let second = dir.path().join("second.log");
    // A scoped subscriber that has ended leaves the global slot free.
    tracing_core::dispatcher::with_default(&Dispatch::new(tracing_subscriber::registry()), || {});

    FileApplicationLoggerInstaller::new(&first)
        .install()
        .unwrap();
    FileApplicationLoggerInstaller::new(&first)
        .install()
        .unwrap();
    let err = FileApplicationLoggerInstaller::new(&second)
        .install()
        .unwrap_err();
    log::info!("logged after every install");

    assert!(err.contains(&first.display().to_string()));
    assert!(err.contains(&second.display().to_string()));
    let logs = std::fs::read_to_string(&first).unwrap();
    assert!(logs.contains("logged after every install"));
    assert!(!second.exists());
}
