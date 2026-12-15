use crate::Device;
use alloc::string::String;
use burn_backend::{Backend, ProfileDuration, ProfileOptions, ProfileToken};
use burn_dispatch::Dispatch;
use burn_std::{ExecutionError, backtrace::BackTrace, stream::StreamId};

/// A profiling window open on a device's stream, from
/// [`Device::open_profile_window`] until it is [closed](Self::close) or dropped.
///
/// A window dropped before its close is abandoned, since an open window keeps costing the
/// device.
#[derive(Debug)]
#[must_use = "a window dropped before its close measures nothing"]
pub struct ProfileWindow {
    device: Device,
    /// The stream that opened the window, whose queue a flushed close forces out.
    opened_by: StreamId,
    /// `None` once closed.
    token: Option<ProfileToken>,
}

impl ProfileWindow {
    /// Close the window at the current position of the stream that opened it, and answer the
    /// device time of the work that stream ran between the open and the close.
    ///
    /// As with [`Device::profile`], work a backend still holds queued at the close falls out of
    /// the window (the fusion backend batches a stream's last operations), and work the stream
    /// owed from before the open falls in. [`close_with`](Self::close_with) and
    /// [`ProfileOptions::flush`] force the queue out first.
    ///
    /// # Errors
    ///
    /// The device could not record the window's end.
    pub fn close(self) -> Result<ProfileDuration, ExecutionError> {
        self.close_with(ProfileOptions::default())
    }

    /// [`close`](Self::close) with [`ProfileOptions`].
    ///
    /// # Errors
    ///
    /// The device could not record the window's end, or `options` flush and the calling
    /// thread is not the stream that opened the window: a flush forces out the calling
    /// stream's queue, which would leave the opener's queued work out of the window.
    pub fn close_with(
        mut self,
        options: ProfileOptions,
    ) -> Result<ProfileDuration, ExecutionError> {
        if options.flushes() && StreamId::current() != self.opened_by {
            return Err(ExecutionError::Generic {
                reason: String::from(
                    "a flushed profiling window closes from the stream that opened it",
                ),
                backtrace: BackTrace::capture(),
            });
        }
        let token = self.token.take().expect("an open window holds its token");
        Dispatch::profile_end(self.device.as_dispatch(), token, options)
    }
}

impl ProfileWindow {
    pub(crate) fn open(device: Device) -> Result<Option<Self>, ExecutionError> {
        let token = Dispatch::profile_start(device.as_dispatch())?;
        Ok(token.map(|token| Self {
            device,
            opened_by: StreamId::current(),
            token: Some(token),
        }))
    }
}

impl Drop for ProfileWindow {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() {
            Dispatch::profile_abandon(self.device.as_dispatch(), token);
        }
    }
}

#[cfg(all(test, feature = "flex"))]
mod tests {
    use crate::Device;

    #[test]
    fn a_device_without_windows_opens_none() {
        assert!(Device::flex().open_profile_window().unwrap().is_none());
    }
}
