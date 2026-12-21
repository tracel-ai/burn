use cubecl::{client::Client, std::tensor::TensorHandle, tune::AutotuneOutput};

/// The buffer one candidate of an autotune writes its output into, and what it hands back.
///
/// Without `autotune-checks` it is the race's destination itself. Under them each candidate gets a
/// buffer of its own, laid out as the destination and filled with NaN, so a candidate that writes
/// nothing, or only part of its output, cannot pass the checks with values another candidate left.
/// The race's chosen product is then copied into the destination by [`deliver`](Self::deliver).
///
/// # Assumptions
///
/// - The destination is a float buffer, which the checks read back as `f32`.
#[derive(Clone)]
pub(crate) struct CheckedOutput {
    #[cfg_attr(not(feature = "autotune-checks"), allow(dead_code))]
    client: Client,
    handle: TensorHandle,
}

impl CheckedOutput {
    /// The buffer a candidate writing `destination`, a buffer of `client`, writes instead.
    pub fn of(client: &Client, destination: &TensorHandle) -> Self {
        Self {
            client: client.clone(),
            handle: Self::candidate_buffer(client, destination),
        }
    }

    /// Where the candidate writes, in the destination's shape and strides.
    pub fn handle(&self) -> TensorHandle {
        self.handle.clone()
    }

    /// Copies this product into `destination`, which the candidates did not write under the
    /// checks.
    #[cfg_attr(not(feature = "autotune-checks"), allow(unused_variables))]
    pub fn deliver(&self, destination: &TensorHandle) {
        #[cfg(feature = "autotune-checks")]
        cubecl::std::tensor::copy_into(
            &self.client,
            self.handle.clone().binding(),
            destination.clone().binding(),
            destination.dtype,
        );
    }

    #[cfg(feature = "autotune-checks")]
    fn candidate_buffer(client: &Client, destination: &TensorHandle) -> TensorHandle {
        let count = destination.handle.size_in_used() as usize / destination.dtype.size();
        let handle = client.create_from_slice(&nan_bytes(destination.dtype, count));
        TensorHandle::from_metadata(handle, *destination.metadata.clone(), destination.dtype)
    }

    #[cfg(not(feature = "autotune-checks"))]
    fn candidate_buffer(_client: &Client, destination: &TensorHandle) -> TensorHandle {
        destination.clone()
    }
}

impl AutotuneOutput for CheckedOutput {
    #[cfg(feature = "autotune-checks")]
    fn check_equivalence(&self, other: Self) -> Result<(), String> {
        super::check_equivalent(&self.client, self.handle.clone(), other.handle)
    }
}

/// `count` NaNs of the float `dtype`, as the bytes of a buffer.
#[cfg(feature = "autotune-checks")]
fn nan_bytes(dtype: cubecl::ir::ElemType, count: usize) -> Vec<u8> {
    use cubecl::ir::{ElemType, FloatKind};
    match dtype {
        ElemType::Float(FloatKind::F32 | FloatKind::Flex32 | FloatKind::TF32) => {
            bytemuck::cast_slice(&vec![f32::NAN; count]).to_vec()
        }
        ElemType::Float(FloatKind::F16) => {
            bytemuck::cast_slice(&vec![half::f16::NAN; count]).to_vec()
        }
        ElemType::Float(FloatKind::BF16) => {
            bytemuck::cast_slice(&vec![half::bf16::NAN; count]).to_vec()
        }
        elem => panic!("an output is a float the routines write, not {elem:?}"),
    }
}
