//! Record the scope in which every backward operation runs, based on the scope of the forward
//! operation that registered it.

mod capturer;
mod placer;

pub(crate) use capturer::installed_capturer;
pub use capturer::{ScopeCapturer, StepScope};
pub use placer::StepPlacer;
