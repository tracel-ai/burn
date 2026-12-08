use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use tracing_core::{Dispatch, Level, LevelFilter};
use tracing_log::AsLog;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::fmt::writer::OptionalWriter;
use tracing_subscriber::prelude::*;
use tracing_subscriber::{Layer, registry};

/// This trait is used to install an application logger.
pub trait ApplicationLoggerInstaller {
    /// Install the application logger.
    fn install(&self) -> Result<(), String>;
}

/// This struct is used to install a local file application logger to output logs to a given file path.
///
/// # Guarantees
///
/// If the application already holds the global tracing subscriber, that subscriber handles
/// logging. Otherwise, Burn claims the subscriber before opening the file and retains it for the
/// life of the process. A failed open returns an error and a later install can retry with any path.
/// If Burn registered `LogTracer` as the global `log` logger, it also reports the error on stderr.
/// After the first successful open, an install for a different path fails and names both paths.
pub struct FileApplicationLoggerInstaller {
    path: PathBuf,
}

impl FileApplicationLoggerInstaller {
    /// Create a new file application logger.
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
        }
    }
}

impl ApplicationLoggerInstaller for FileApplicationLoggerInstaller {
    fn install(&self) -> Result<(), String> {
        let mut installed = INSTALLED_LOG.lock().unwrap_or_else(PoisonError::into_inner);
        if installed.is_none() {
            *installed = install_global_subscriber();
        }
        let Some(logger) = installed.as_ref() else {
            return Ok(());
        };
        if let Some(path) = logger.file.path() {
            if path != self.path {
                return Err(format!(
                    "The experiment logs already go to {path:?}, not to {:?}.",
                    self.path
                ));
            }
            return Ok(());
        }

        if let Err(error) = logger.file.open(&self.path) {
            let report_to_stderr = logger.installed_log_tracer;
            drop(installed);

            let message = format!("Failed to open {:?}: {error}", self.path);
            if report_to_stderr {
                // LogTracer would send the caller's warning to the unopened file writer.
                let _ = writeln!(io::stderr().lock(), "{message}");
            }
            return Err(message);
        }

        let hook = std::panic::take_hook();
        let file_path = self.path.to_owned();

        std::panic::set_hook(Box::new(move |info| {
            log::error!("PANIC => {info}");
            eprintln!(
                "=== PANIC ===\nA fatal error happened, you can check the experiment logs here => \
                    '{}'\n=============",
                file_path.display()
            );
            hook(info);
        }));

        Ok(())
    }
}

/// The file logger that holds the process's global tracing subscriber, once burn installed one.
static INSTALLED_LOG: Mutex<Option<InstalledLog>> = Mutex::new(None);

struct InstalledLog {
    pub file: LogFile,
    pub installed_log_tracer: bool,
}

struct OpenedLog {
    path: PathBuf,
    file: File,
}

/// The file a file logger writes to, opened only once the logger holds the global subscriber, so
/// that a process whose application holds it gets no empty file.
#[derive(Clone, Default)]
struct LogFile(Arc<OnceLock<OpenedLog>>);

impl LogFile {
    fn path(&self) -> Option<&Path> {
        self.0.get().map(|log| log.path.as_path())
    }

    fn open(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        // Only the installer holding INSTALLED_LOG can set the destination.
        let _ = self.0.set(OpenedLog {
            path: path.to_owned(),
            file,
        });
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for LogFile {
    type Writer = OptionalWriter<&'a File>;

    fn make_writer(&'a self) -> Self::Writer {
        self.0.get().map(|log| &log.file).into()
    }
}

/// Returns the installation state if Burn claims the process-wide subscriber.
fn install_global_subscriber() -> Option<InstalledLog> {
    let file = LogFile::default();
    let layer = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(file.clone())
        .with_filter(LevelFilter::INFO)
        .with_filter(filter_fn(|m| {
            if let Some(path) = m.module_path() {
                // The wgpu crate is logging too much, so we skip `info` level.
                if path.starts_with("wgpu") && *m.level() >= Level::INFO {
                    return false;
                }
            }
            true
        }));
    if tracing_core::dispatcher::set_global_default(Dispatch::new(registry().with(layer))).is_err()
    {
        return None;
    }
    // This fails when the application has a `log` logger of its own, which then keeps the records
    // of the `log` crate: the file gets only the tracing events.
    let installed_log_tracer = tracing_log::LogTracer::builder()
        .with_max_level(LevelFilter::current().as_log())
        .init()
        .is_ok();
    Some(InstalledLog {
        file,
        installed_log_tracer,
    })
}

#[cfg(all(test, any(unix, windows)))]
mod tests;
