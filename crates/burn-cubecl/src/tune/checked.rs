use cubecl::{client::Client, std::tensor::TensorHandle, tune::AutotuneOutput};

/// Declares a module of the device tests of the autotune checks, which run only where a runtime
/// and the feature are on.
macro_rules! checks_tests_mod {
    ($vis:vis $name:ident) => {
        #[cfg(all(
            test,
            feature = "autotune-checks",
            any(
                feature = "wgpu",
                feature = "metal",
                feature = "cpu",
                feature = "cuda",
                feature = "hip"
            )
        ))]
        $vis mod $name;
    };
}

/// The buffer one candidate of an autotune writes its output into, and what it hands back.
///
/// Without `autotune-checks` it is the race's destination itself. Under them each candidate gets a
/// buffer of its own, laid out as the destination and filled with NaN (all ones for an integer
/// output), so a candidate that writes nothing, or only part of its output, cannot pass the checks
/// with values another candidate left. The product of the run that answers the call is copied into
/// the destination by [`deliver`](Self::deliver).
///
/// # Assumptions
///
/// - The destination is a float or an integer buffer.
/// - Nothing reads the gaps a strided destination leaves: delivery overwrites them.
///
/// # Guarantees
///
/// - Under the checks, a candidate's buffer holds NaN, or all ones, wherever it is not written.
#[derive(Clone)]
pub(crate) struct CheckedOutput {
    client: Client,
    handle: TensorHandle,
}

/// A race call that names the buffer its candidates write.
pub(crate) trait HasDestination: Sized {
    /// The client the destination lives on.
    fn client(&self) -> Client;

    /// The buffer the call writes.
    fn destination(&self) -> TensorHandle;

    /// This call writing `destination` instead.
    fn with_destination(self, destination: TensorHandle) -> Self;

    /// Runs `launch` on this call writing the candidate's own buffer, handing back that buffer.
    #[cfg(feature = "autotune")]
    fn produce(
        self,
        launch: impl FnOnce(Self) -> Result<(), String>,
    ) -> Result<CheckedOutput, String> {
        let (call, product) = CheckedOutput::swapped(self);
        launch(call)?;
        Ok(product)
    }
}

impl CheckedOutput {
    /// `call` writing the candidate's own buffer, and that buffer as the candidate's product.
    pub fn swapped<C: HasDestination>(call: C) -> (C, Self) {
        let client = call.client();
        let handle = strategy::candidate_buffer(&client, &call.destination());
        let output = Self { client, handle };
        (call.with_destination(output.handle.clone()), output)
    }

    /// Copies this product into `destination`, which the candidates did not write under the
    /// checks.
    pub fn deliver(&self, destination: &TensorHandle) {
        strategy::deliver(&self.client, &self.handle, destination);
    }

    /// Whether this product is `destination`'s own buffer.
    #[cfg(all(test, any(feature = "cuda", feature = "wgpu", feature = "metal")))]
    pub fn is_buffer_of(&self, destination: &TensorHandle) -> bool {
        use cubecl::server::Overlap;
        matches!(
            self.handle.handle.overlap(&destination.handle),
            Overlap::Same
        )
    }
}

checks_tests_mod!(delivery);

#[cfg(feature = "autotune-checks")]
pub(super) mod strategy {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};

    pub fn candidate_buffer(client: &Client, destination: &TensorHandle) -> TensorHandle {
        let count = destination.handle.size_in_used() as usize / destination.dtype.size();
        let handle = client.create_from_slice(&unwritten_bytes(destination.dtype, count));
        TensorHandle::from_metadata(handle, *destination.metadata.clone(), destination.dtype)
    }

    /// A byte copy of the whole buffer, which holds for any layout and tiling: both buffers have
    /// the destination's size and metadata.
    pub fn deliver(client: &Client, from: &TensorHandle, to: &TensorHandle) {
        let flat = |buffer: &TensorHandle| {
            let count = buffer.handle.size_in_used() as usize / buffer.dtype.size();
            TensorHandle::new(buffer.handle.clone(), [count], [1], buffer.dtype)
        };
        cubecl::std::tensor::copy_into(client, flat(from).binding(), flat(to).binding(), to.dtype);
    }

    impl AutotuneOutput for CheckedOutput {
        fn check_equivalence(&self, other: Self) -> Result<(), String> {
            crate::tune::check_equivalent(&self.client, self.handle.clone(), other.handle)
        }
    }

    /// `count` elements of `dtype` that no routine writes: NaN, or all ones for an integer.
    fn unwritten_bytes(dtype: ElemType, count: usize) -> Vec<u8> {
        match dtype {
            ElemType::Float(FloatKind::F32 | FloatKind::Flex32 | FloatKind::TF32) => {
                bytemuck::cast_slice(&vec![f32::NAN; count]).to_vec()
            }
            ElemType::Float(FloatKind::F64) => {
                bytemuck::cast_slice(&vec![f64::NAN; count]).to_vec()
            }
            ElemType::Float(FloatKind::F16) => {
                bytemuck::cast_slice(&vec![half::f16::NAN; count]).to_vec()
            }
            ElemType::Float(FloatKind::BF16) => {
                bytemuck::cast_slice(&vec![half::bf16::NAN; count]).to_vec()
            }
            ElemType::Float(kind) => panic!("an output is not a {kind:?} float"),
            _ => vec![u8::MAX; count * dtype.size()],
        }
    }
}

#[cfg(not(feature = "autotune-checks"))]
mod strategy {
    use super::*;

    pub fn candidate_buffer(_client: &Client, destination: &TensorHandle) -> TensorHandle {
        destination.clone()
    }

    pub fn deliver(_client: &Client, _from: &TensorHandle, _to: &TensorHandle) {}

    impl AutotuneOutput for CheckedOutput {}
}
