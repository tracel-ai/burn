use core::fmt;
use core::ops::{Range, RangeInclusive};
use num_traits::PrimInt;

/// A bounded integer range for [`Tensor::arange`](crate::Tensor::arange)
/// and [`Tensor::arange_step`](crate::Tensor::arange_step).
///
/// [`IntRange::try_from`] accepts exclusive and inclusive ranges and returns a
/// [`RangeEndpointError`] if either endpoint cannot be represented as an `i64`.
#[derive(Clone, Debug)]
pub struct IntRange {
    range: Range<i64>,
    includes_max: bool,
}

/// An integer range endpoint that cannot be represented as an `i64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeEndpointError<T> {
    /// The endpoint that failed conversion.
    pub endpoint: T,
}

impl<T: fmt::Debug> fmt::Display for RangeEndpointError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Range endpoint {:?} does not fit in i64.", self.endpoint)
    }
}

impl<T: fmt::Debug> core::error::Error for RangeEndpointError<T> {}

fn try_endpoint<T: PrimInt>(endpoint: T) -> Result<i64, RangeEndpointError<T>> {
    endpoint.to_i64().ok_or(RangeEndpointError { endpoint })
}

impl<T: PrimInt> TryFrom<Range<T>> for IntRange {
    type Error = RangeEndpointError<T>;

    fn try_from(range: Range<T>) -> Result<Self, Self::Error> {
        Ok(Self {
            range: try_endpoint(range.start)?..try_endpoint(range.end)?,
            includes_max: false,
        })
    }
}

impl<T: PrimInt> TryFrom<RangeInclusive<T>> for IntRange {
    type Error = RangeEndpointError<T>;

    fn try_from(range: RangeInclusive<T>) -> Result<Self, Self::Error> {
        let start = try_endpoint(*range.start())?;
        let end = try_endpoint(*range.end())?;
        // An exhausted inclusive iterator can still have equal endpoints.
        if range.is_empty() {
            return Ok(Self {
                range: start..start,
                includes_max: false,
            });
        }

        Ok(Self {
            range: start..end.saturating_add(1),
            includes_max: end == i64::MAX,
        })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arange_conversion_returns_unrepresentable_endpoint() {
        assert_eq!(
            IntRange::try_from(0..u64::MAX).unwrap_err().endpoint,
            u64::MAX
        );
        assert_eq!(
            IntRange::try_from(i128::MIN..=0).unwrap_err().endpoint,
            i128::MIN
        );
    }
}
