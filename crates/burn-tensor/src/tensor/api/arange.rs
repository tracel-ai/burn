use super::check::arange_endpoint;
use core::fmt::Debug;
use core::ops::{Range, RangeInclusive};
use num_traits::PrimInt;

/// A bounded integer range for [`Tensor::arange`](crate::Tensor::arange)
/// and [`Tensor::arange_step`](crate::Tensor::arange_step).
#[derive(Clone, Debug)]
pub struct IntRange {
    range: Range<i64>,
    includes_max: bool,
}

impl<T: PrimInt + Debug> From<Range<T>> for IntRange {
    fn from(range: Range<T>) -> Self {
        Self {
            range: arange_endpoint(range.start)..arange_endpoint(range.end),
            includes_max: false,
        }
    }
}

impl<T: PrimInt + Debug> From<RangeInclusive<T>> for IntRange {
    fn from(range: RangeInclusive<T>) -> Self {
        let start = arange_endpoint(*range.start());
        let end = arange_endpoint(*range.end());
        // An exhausted inclusive iterator can still have equal endpoints.
        if range.is_empty() {
            return (start..start).into();
        }

        Self {
            range: start..end.saturating_add(1),
            includes_max: end == i64::MAX,
        }
    }
}

impl IntRange {
    pub(super) fn into_backend_range(self, step: usize) -> (Range<i64>, bool) {
        // The backend accepts an exclusive end. Append MAX separately only if the step reaches it.
        let distance = self.range.start.abs_diff(i64::MAX);
        let append_max = self.includes_max && distance.is_multiple_of(step as u64);
        (self.range, append_max)
    }
}
