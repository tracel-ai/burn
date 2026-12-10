use cubecl::tile::launch::Decline;

/// Why a trace's write block could not receive a tile routine's output.
#[derive(Debug, PartialEq, Eq)]
pub enum TileSinkError {
    /// The launcher ran the trace twice, and the routine's launch was consumed by the first.
    RanTwice,
    /// The trace holds other than one block for a single-block sink launch.
    NotOneBlock { block_count: usize },
    /// The block stores in lines of another width than the routine's.
    BlockWidth {
        block_width: usize,
        store_width: usize,
    },
    /// The block covers another count of elements than the routine stores.
    BlockCoverage {
        block_elements: usize,
        store_elements: usize,
    },
    /// The routine declined the sink launch.
    Routine(Decline),
}

impl core::fmt::Display for TileSinkError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::RanTwice => write!(f, "the launcher ran the trace twice"),
            Self::NotOneBlock { block_count } => {
                write!(f, "the trace holds {block_count} blocks, not one")
            }
            Self::BlockWidth {
                block_width,
                store_width,
            } => write!(
                f,
                "the block stores lines of {block_width}, the routine lines of {store_width}"
            ),
            Self::BlockCoverage {
                block_elements,
                store_elements,
            } => write!(
                f,
                "the block covers {block_elements} elements, the routine stores {store_elements}"
            ),
            Self::Routine(why) => write!(f, "the routine declined: {why:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_formats_width_and_coverage_mismatches() {
        let width = TileSinkError::BlockWidth {
            block_width: 2,
            store_width: 4,
        };
        assert!(width.to_string().contains("2"));
        assert!(width.to_string().contains("4"));

        let coverage = TileSinkError::BlockCoverage {
            block_elements: 16,
            store_elements: 32,
        };
        assert!(coverage.to_string().contains("16"));
        assert!(coverage.to_string().contains("32"));
    }
}
