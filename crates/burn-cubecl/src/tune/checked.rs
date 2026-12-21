use cubecl::{client::Client, std::tensor::TensorHandle, tune::AutotuneOutput};

/// The buffers one candidate of an autotune writes its output into, and what it hands back.
///
/// Without `autotune-checks` they are the race's destinations themselves. Under them a candidate
/// cannot pass the checks with values another candidate left, by one of two ways:
/// - [`swapped`](Self::swapped), where the call can be rebuilt over other buffers: each candidate
///   writes a buffer of its own, laid out as the destination and filled with NaN (all ones for an
///   integer output), and the product of the run that answers the call is copied into the
///   destination by [`deliver`](Self::deliver).
/// - [`written_by`](Self::written_by), where the operands are opaque and can only write the
///   destinations: they are filled with NaN before the launch and copied after it.
///
/// # Assumptions
///
/// - The destination is a float or an integer buffer.
///
/// # Guarantees
///
/// - Under the checks, a candidate's buffer holds NaN, or all ones, wherever it is not written.
#[derive(Clone)]
pub(crate) struct CheckedOutput {
    client: Client,
    handles: Vec<TensorHandle>,
}

/// Operands that only write `outputs`, for an autotune whose operand type cannot be rebuilt over
/// other buffers.
#[derive(Clone)]
pub(crate) struct Written<T> {
    pub operands: T,
    pub outputs: Vec<TensorHandle>,
}

impl<T> Written<T> {
    /// `operands`, which write `output`.
    pub fn new(operands: T, output: TensorHandle) -> Self {
        Self {
            operands,
            outputs: vec![output],
        }
    }

    /// What `launch` of the operands leaves in the outputs.
    pub fn run(
        self,
        client: &Client,
        launch: impl FnOnce(T) -> Result<(), String>,
    ) -> Result<CheckedOutput, String> {
        CheckedOutput::written_by(client, &self.outputs, || launch(self.operands))
    }
}

/// A race call that names the buffer its candidates write.
pub(crate) trait HasDestination: Sized {
    /// The client the destination lives on.
    fn client(&self) -> Client;

    /// The buffer the call writes.
    fn destination(&self) -> TensorHandle;

    /// This call writing `destination` instead.
    fn with_destination(self, destination: TensorHandle) -> Self;
}

impl CheckedOutput {
    /// `call` writing the candidate's own buffer, and that buffer as the candidate's product.
    pub fn swapped<C: HasDestination>(call: C) -> (C, Self) {
        let client = call.client();
        let handle = strategy::candidate_buffer(&client, &call.destination());
        let output = Self {
            client,
            handles: vec![handle.clone()],
        };
        (call.with_destination(handle), output)
    }

    /// What `launch`, which writes `destinations`, leaves in them.
    pub fn written_by(
        client: &Client,
        destinations: &[TensorHandle],
        launch: impl FnOnce() -> Result<(), String>,
    ) -> Result<Self, String> {
        strategy::clear(client, destinations);
        launch()?;
        Ok(Self {
            client: client.clone(),
            handles: strategy::copy_of(client, destinations),
        })
    }

    /// Copies this product of [`swapped`](Self::swapped) into `destination`, which the candidates
    /// did not write under the checks.
    pub fn deliver(&self, destination: &TensorHandle) {
        strategy::deliver(&self.client, &self.handles[0], destination);
    }

    /// Whether this product is `destination`'s own buffer.
    #[cfg(test)]
    pub fn is_buffer_of(&self, destination: &TensorHandle) -> bool {
        use cubecl::server::Overlap;
        matches!(
            self.handles[0].handle.overlap(&destination.handle),
            Overlap::Same
        )
    }
}

crate::tune::checks_tests_mod!(delivery);

#[cfg(feature = "autotune-checks")]
pub(crate) use strategy::unwritten_bytes;

#[cfg(feature = "autotune-checks")]
mod strategy {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};

    pub(super) fn candidate_buffer(client: &Client, destination: &TensorHandle) -> TensorHandle {
        let count = destination.handle.size_in_used() as usize / destination.dtype.size();
        let handle = client.create_from_slice(&unwritten_bytes(destination.dtype, count));
        TensorHandle::from_metadata(handle, *destination.metadata.clone(), destination.dtype)
    }

    /// A byte copy of the whole buffer, which holds for any layout and tiling: both buffers have
    /// the destination's size and metadata.
    pub(super) fn deliver(client: &Client, from: &TensorHandle, to: &TensorHandle) {
        let flat = |buffer: &TensorHandle| {
            let count = buffer.handle.size_in_used() as usize / buffer.dtype.size();
            TensorHandle::new(buffer.handle.clone(), [count], [1], buffer.dtype)
        };
        cubecl::std::tensor::copy_into(client, flat(from).binding(), flat(to).binding(), to.dtype);
    }

    /// Fills `destinations` with what no routine writes, so a launch that leaves one unwritten is
    /// seen.
    pub(super) fn clear(client: &Client, destinations: &[TensorHandle]) {
        for destination in destinations {
            deliver(client, &candidate_buffer(client, destination), destination);
        }
    }

    pub(super) fn copy_of(client: &Client, destinations: &[TensorHandle]) -> Vec<TensorHandle> {
        destinations
            .iter()
            .map(|destination| {
                let copy = candidate_buffer(client, destination);
                deliver(client, destination, &copy);
                copy
            })
            .collect()
    }

    impl AutotuneOutput for CheckedOutput {
        fn check_equivalence(&self, other: Self) -> Result<(), String> {
            if self.handles.len() != other.handles.len() {
                return Err("the candidates wrote a different number of outputs".into());
            }
            for (index, (reference, other)) in self.handles.iter().zip(other.handles).enumerate() {
                crate::tune::check_equivalent(&self.client, reference.clone(), other)
                    .map_err(|why| format!("output {index}: {why}"))?;
            }
            Ok(())
        }
    }

    /// `count` elements of `dtype` that no routine writes: NaN, or all ones for an integer.
    pub(crate) fn unwritten_bytes(dtype: ElemType, count: usize) -> Vec<u8> {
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

    pub(super) fn candidate_buffer(_client: &Client, destination: &TensorHandle) -> TensorHandle {
        destination.clone()
    }

    pub(super) fn deliver(_client: &Client, _from: &TensorHandle, _to: &TensorHandle) {}

    pub(super) fn clear(_client: &Client, _destinations: &[TensorHandle]) {}

    pub(super) fn copy_of(_client: &Client, destinations: &[TensorHandle]) -> Vec<TensorHandle> {
        destinations.to_vec()
    }

    impl AutotuneOutput for CheckedOutput {}
}
