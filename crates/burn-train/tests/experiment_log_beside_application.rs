//! The application holds the process's global tracing subscriber, so this file runs alone in its
//! process.

use burn_train::{ApplicationLoggerInstaller, FileApplicationLoggerInstaller};
use tracing_core::Dispatch;

#[test]
fn experiment_log_installs_nothing_beside_the_application_subscriber() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("experiment.log");
    tracing_core::dispatcher::set_global_default(Dispatch::new(tracing_subscriber::registry()))
        .unwrap();

    FileApplicationLoggerInstaller::new(&path)
        .install()
        .unwrap();

    assert!(!path.exists());
}
