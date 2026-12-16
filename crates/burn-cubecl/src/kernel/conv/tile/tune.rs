//! Tiled convolution dispatch through `cubek::convolution::kernels::tiled::ConvLauncher`.

use cubecl::client::Client;
use cubecl::tile::launch::Decline;
use cubek::convolution::kernels::tiled::{ConvLauncher, ConvRoutineKind, ConvTensors};
use cubek::std::Hardware;

/// Run tiled compositional convolution over `tensors`.
///
/// # Errors
///
/// Returns a [`Decline`] if the compositional planner declines `tensors`.
pub fn conv_tile_autotune(client: &Client, tensors: ConvTensors) -> Result<(), Decline> {
    let hw = Hardware::from_client(client);
    ConvLauncher::new(ConvRoutineKind::CubeStaged).launch(&hw, tensors)
}
