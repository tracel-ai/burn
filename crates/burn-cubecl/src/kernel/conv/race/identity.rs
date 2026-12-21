use crate::tune::CandidateIdentity;
use cubek::convolution::kernels::tiled::CubeStagedConvSettings;

/// What a candidate of a race is identified by: a tile setting, or any other kernel by name.
pub(crate) type ConvIdentity = CandidateIdentity<CubeStagedConvSettings>;
