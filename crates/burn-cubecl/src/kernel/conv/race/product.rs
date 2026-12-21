use crate::{tensor::CubeTensor, tune::CandidateIdentity};
use cubecl::{client::Client, tune::AutotuneOutput};
use cubek::convolution::kernels::tiled::CubeStagedConvSettings;

/// What a candidate of a race hands back: the output it wrote, and the client it lives on, which
/// the autotune checks read two candidates' outputs through.
#[derive(Clone)]
pub(crate) struct ConvProduct {
    #[cfg_attr(not(feature = "autotune-checks"), allow(dead_code))]
    client: Client,
    #[cfg_attr(not(feature = "autotune-checks"), allow(dead_code))]
    out: CubeTensor,
}

impl ConvProduct {
    /// Runs `launch` and hands back `out`, the tensor it wrote.
    pub(crate) fn produce(
        out: CubeTensor,
        launch: impl FnOnce() -> Result<(), String>,
    ) -> Result<Self, String> {
        let client = out.client.clone();
        launch()?;
        Ok(Self {
            client,
            out: settled(out),
        })
    }
}

/// `out` as the candidate that just ran left it. Every candidate writes the one shared `out`, and
/// the checks compare after all have run, so each product holds its own copy.
#[cfg(feature = "autotune-checks")]
fn settled(out: CubeTensor) -> CubeTensor {
    let bytes = out
        .client
        .read_one(out.handle.clone())
        .expect("the output reads back");
    CubeTensor {
        handle: out.client.create(bytes),
        ..out
    }
}

#[cfg(not(feature = "autotune-checks"))]
fn settled(out: CubeTensor) -> CubeTensor {
    out
}

impl AutotuneOutput for ConvProduct {
    #[cfg(feature = "autotune-checks")]
    fn check_equivalence(&self, other: Self) -> Result<(), String> {
        crate::tune::check_equivalent(&self.client, self.out.clone().into(), other.out.into())
    }
}

/// What a candidate of a race is identified by: a tile setting, or any other kernel by name.
pub(crate) type ConvIdentity = CandidateIdentity<CubeStagedConvSettings>;
