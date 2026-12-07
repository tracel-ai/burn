use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use tracing_appender::rolling::{RollingFileAppender, RollingWriter, Rotation};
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
/// It installs nothing in a process whose application holds the global tracing subscriber: the
/// application logs through its own, and a process holds only one. Once installed, the logger stays
/// for the whole process: a later install for the same file keeps writing to it, and one for another
/// file fails, naming both.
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
        let file = match installed.as_ref() {
            Some(log) if log.path != self.path => {
                return Err(format!(
                    "The experiment logs already go to '{}', not to '{}'.",
                    log.path.display(),
                    self.path.display()
                ));
            }
            Some(log) => log.file.clone(),
            None => {
                let file = LogFile::default();
                if !install_global_subscriber(file.clone()) {
                    return Ok(());
                }
                *installed = Some(InstalledLog {
                    path: self.path.clone(),
                    file: file.clone(),
                });
                file
            }
        };
        if file.is_open() {
            return Ok(());
        }
        file.open(&self.path)?;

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
    path: PathBuf,
    file: LogFile,
}

/// The file a file logger writes to, opened only once the logger holds the global subscriber, so
/// that a process whose application holds it gets no empty file.
#[derive(Clone, Default)]
struct LogFile(Arc<OnceLock<RollingFileAppender>>);

impl LogFile {
    fn is_open(&self) -> bool {
        self.0.get().is_some()
    }

    fn open(&self, path: &Path) -> Result<(), String> {
        let file_name = path
            .file_name()
            .ok_or_else(|| format!("The path '{}' should point to a file.", path.display()))?;
        let file = RollingFileAppender::builder()
            .rotation(Rotation::NEVER)
            .filename_prefix(file_name.to_string_lossy())
            .build(path.parent().unwrap_or_else(|| Path::new(".")))
            .map_err(|err| format!("Failed to open '{}': {err}", path.display()))?;
        // Only the caller holding `INSTALLED_LOG` opens the file, so it was still unset.
        let _ = self.0.set(file);
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for LogFile {
    type Writer = OptionalWriter<RollingWriter<'a>>;

    fn make_writer(&'a self) -> Self::Writer {
        self.0.get().map(|file| file.make_writer()).into()
    }
}

/// Makes a subscriber writing to `file` the global one, and returns whether it could: it can't when
/// the application already holds that slot.
fn install_global_subscriber(file: LogFile) -> bool {
    let layer = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(file)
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
        return false;
    }
    // This fails when the application has a `log` logger of its own, which then keeps the records
    // of the `log` crate: the file gets only the tracing events.
    let _ = tracing_log::LogTracer::builder()
        .with_max_level(LevelFilter::current().as_log())
        .init();
    true
}
