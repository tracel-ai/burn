//! Tile anchor operation families for unified tile fusion: [`TileAnchor`].

use serde::{Deserialize, Serialize};

/// The tile-engine anchor family driving a fused region's iteration space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TileAnchor {
    /// Matrix multiplication (`cubek::matmul`).
    Matmul,
    /// Convolution (`cubek::convolution`).
    Conv,
    /// Single-stage reduction (`cubek::reduce`).
    Reduce,
    /// Spatial pooling (`cubek::pool`).
    Pool,
    /// Spatial interpolation (`cubek::interpolate`).
    Interpolate,
}
