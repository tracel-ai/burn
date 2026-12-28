use super::{
    deferred,
    held::{self, HeldInput},
};
use crate::{
    Client, FusionBackend, FusionRuntime,
    stream::{Operation, StreamId},
};
use burn_backend::ops::ReadFuture;
use burn_backend::{DType, ExecutionError, Shape, TensorData, TensorMetadata};
use burn_ir::{OperationIr, TensorId, TensorIr, TensorStatus};
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};

/// Tensor primitive for the [fusion backend](crate::FusionBackend) for all kind.
pub struct FusionTensor<R: FusionRuntime> {
    /// Tensor id.
    pub id: TensorId,
    /// The shape of the tensor.
    pub shape: Shape,
    /// The fusion client.
    pub client: Client<R>,
    /// The datatype of the tensor.
    pub dtype: DType,
    /// The current stream id this tensor is on.
    pub stream: StreamId,
    /// The clones sharing the tensor, counting this one until [`into_ir`](Self::into_ir) hands its
    /// reference over.
    pub(crate) count: Option<Arc<AtomicU32>>,
    /// Whether the underlying storage cannot be mutated in place (e.g. imported host memory).
    read_only: bool,
}

impl<R: FusionRuntime> Clone for FusionTensor<R> {
    fn clone(&self) -> Self {
        let current = StreamId::current();
        if self.stream != current {
            return self.shared_view(current);
        }

        let count = self.count();
        count.fetch_add(1, Ordering::Acquire);

        Self {
            id: self.id,
            shape: self.shape.clone(),
            client: self.client.clone(),
            dtype: self.dtype,
            stream: self.stream,
            count: Some(count.clone()),
            read_only: self.read_only,
        }
    }
}

impl<R: FusionRuntime> core::fmt::Debug for FusionTensor<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            format!(
                "{{ id: {:?}, shape: {:?}, device: {:?} }}",
                self.id,
                self.shape,
                self.client.device(),
            )
            .as_str(),
        )
    }
}

impl<R: FusionRuntime> TensorMetadata for FusionTensor<R> {
    type Device = R::FusionDevice;
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn shape(&self) -> Shape {
        self.shape.clone()
    }

    fn rank(&self) -> usize {
        self.shape.num_dims()
    }

    fn device(&self) -> Self::Device {
        self.client.device().clone()
    }

    fn can_mut(&self) -> bool {
        // Same rule as `into_ir`: a tensor another clone shares is read-only, a
        // unique one is read-write and the fused kernel may write its buffer in
        // place.
        matches!(self.status(self.holders()), TensorStatus::ReadWrite)
    }
}

impl<R: FusionRuntime> FusionTensor<R> {
    /// Intermediate representation to be used when using an uninitialized tensor as output.
    pub fn to_ir_out(&self) -> TensorIr {
        TensorIr {
            status: TensorStatus::NotInit,
            shape: self.shape.clone(),
            id: self.id,
            dtype: self.dtype,
        }
    }

    /// Intermediate representation to be used when using an initialized tensor used as input.
    ///
    /// The operation it goes into must be submitted through the client on this thread, without
    /// yielding in between: until then this thread holds a read-only input's reference for it.
    pub fn into_ir(mut self) -> TensorIr {
        let current = StreamId::current();
        if self.stream != current {
            self = self.shared_view(current);
        }

        let status = self.status(self.holders());

        let mut shape_out = Shape::from(Vec::<usize>::new());
        core::mem::swap(&mut self.shape, &mut shape_out);

        // Handed over rather than released: a consumed tensor's reference passes to the operation,
        // and a read-only input's is held until the operation is submitted.
        let count = self
            .count
            .take()
            .expect("a tensor holds its reference until it is consumed");
        if let TensorStatus::ReadOnly = status {
            held::hold(HeldInput::new(&self, count));
        }

        TensorIr {
            status,
            shape: shape_out,
            id: self.id,
            dtype: self.dtype,
        }
    }
}

impl<R: FusionRuntime> FusionTensor<R> {
    pub(crate) fn new(
        id: TensorId,
        shape: Shape,
        dtype: DType,
        client: Client<R>,
        stream: StreamId,
    ) -> Self {
        Self::with_read_only(id, shape, dtype, client, stream, false)
    }

    pub(crate) fn with_read_only(
        id: TensorId,
        shape: Shape,
        dtype: DType,
        client: Client<R>,
        stream: StreamId,
        read_only: bool,
    ) -> Self {
        Self {
            id,
            shape,
            client,
            dtype,
            stream,
            count: Some(Arc::new(AtomicU32::new(1))),
            read_only,
        }
    }

    pub(crate) fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub(crate) fn with_read_only_flag(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
    }

    fn count(&self) -> &Arc<AtomicU32> {
        self.count
            .as_ref()
            .expect("a tensor holds its reference until it is consumed")
    }

    fn status(&self, count: u32) -> TensorStatus {
        match (self.read_only, count) {
            (false, 0 | 1) => TensorStatus::ReadWrite,
            _ => TensorStatus::ReadOnly,
        }
    }

    /// The clones holding the tensor, less those this thread holds for the operation it is
    /// building: an operation reading a tensor twice decides as if its first read had let go.
    fn holders(&self) -> u32 {
        match self.count().load(Ordering::Acquire) {
            count @ (0 | 1) => count,
            count => count - held::count(self.id),
        }
    }

    /// Create a fresh `FusionTensor` on `current` that aliases the same backing
    /// handle as `self`. Used by [`Clone`] and [`Self::into_ir`] when the tensor is
    /// crossing stream boundaries — the rest of the pipeline only ever sees ids
    /// whose home stream is the calling stream.
    ///
    /// The cross-stream coordination (draining the source stream so the handle
    /// exists, then aliasing it under a fresh id) is done by
    /// [`MultiStream::tag_shared_view`](crate::stream::MultiStream::tag_shared_view).
    /// See that type's docs for the full strategy — how shares are tagged, how the
    /// buffer's lifetime is managed across the two sides, and why a single drain
    /// per source is enough.
    fn shared_view(&self, current: StreamId) -> Self {
        let new_id = self.client.create_empty_handle();

        self.client.tag_shared_view(self.stream, self.id, new_id);

        Self::with_read_only(
            new_id,
            self.shape.clone(),
            self.dtype,
            self.client.clone(),
            current,
            self.read_only,
        )
    }

    pub(crate) fn into_data<B>(self) -> impl ReadFuture<TensorData>
    where
        B: FusionBackend<FusionRuntime = R>,
    {
        let id = self.stream;
        let client = self.client.clone();
        let desc = self.into_ir();
        client.read_tensor_float::<B>(desc, id)
    }

    pub(crate) fn q_into_data<B>(self) -> impl ReadFuture<TensorData>
    where
        B: FusionBackend<FusionRuntime = R>,
    {
        if let DType::QFloat(_scheme) = self.dtype {
            let id = self.stream;
            let client = self.client.clone();
            let desc = self.into_ir();
            client.read_tensor_quantized::<B>(desc, id)
        } else {
            panic!("Expected quantized float dtype, got {:?}", self.dtype)
        }
    }

    pub(crate) fn int_into_data<B>(self) -> impl ReadFuture<TensorData>
    where
        B: FusionBackend<FusionRuntime = R>,
    {
        let id = self.stream;
        let client = self.client.clone();
        let desc = self.into_ir();
        client.read_tensor_int::<B>(desc, id)
    }

    pub(crate) fn bool_into_data<B>(self) -> impl ReadFuture<TensorData>
    where
        B: FusionBackend<FusionRuntime = R>,
    {
        let id = self.stream;
        let client = self.client.clone();
        let desc = self.into_ir();
        client.read_tensor_bool::<B>(desc, id)
    }
}

#[derive(new, Debug)]
pub(crate) struct DropOp {
    pub(crate) id: TensorId,
}

impl<RO: FusionRuntime> Operation<RO> for DropOp {
    fn execute(
        &self,
        handles: &mut burn_ir::HandleContainer<RO::FusionHandle>,
    ) -> Result<(), ExecutionError> {
        handles.remove_handle(self.id);
        Ok(())
    }
}
impl<R: FusionRuntime> Drop for FusionTensor<R> {
    fn drop(&mut self) {
        let Some(count) = self.count.take() else {
            return;
        };
        let count = count.fetch_sub(1, Ordering::Acquire);

        if count > 1 {
            return;
        }

        let mut shape = Shape::from(Vec::<usize>::new());
        core::mem::swap(&mut shape, &mut self.shape);

        let ir = TensorIr {
            id: self.id,
            shape,
            status: TensorStatus::ReadWrite,
            dtype: self.dtype,
        };
        let (client, stream, id, read_only) =
            (self.client.clone(), self.stream, self.id, self.read_only);

        // A foreign drop interleaves at a nondeterministic point in the home
        // stream's pending fused segment, and a read-only drop would promote a
        // queued `ReadOnly` input to `ReadWrite` if enqueued as an
        // `OperationIr::Drop`. Route both through a path that never touches
        // the queue. Deciding inside the closure keeps the choice the same
        // whether it runs now or is replayed: replaying happens on the thread
        // that deferred it, so `current()` answers the same either way.
        let register = move || {
            if !read_only && StreamId::current() == stream {
                client.register(stream, OperationIr::Drop(ir), DropOp { id });
            } else {
                client.foreign_drop(stream, ir);
            }
        };

        // A drop raised while the thread is unwinding cannot register now:
        // registering re-enters the client, which can drain the stream and run
        // queued work, and a panic raised there while this one is still
        // unwinding aborts the process. It is set aside and replayed at the
        // next call into the client on this thread — a normal call stack — so
        // the entry is released rather than leaked.
        if std::thread::panicking() {
            deferred::defer(register);
        } else {
            register();
        }
    }
}
