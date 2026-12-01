use crate::{
    Backend, TensorMetadata,
    distributed::{ReduceOperation, Sharding, ShardingError},
    tensor::{BoolTensor, Device, FloatTensor, IntTensor},
};
use alloc::{boxed::Box, vec, vec::Vec};
use burn_std::quantization::inner_level;
use burn_std::{
    Bytes, DType, QuantScheme, QuantizedBytes, Shape, Slice, TensorData, coarser_scales_size,
    coarser_shape, params_shape,
    quantization::{BlockExtent, BlockSize},
    scale_size,
};
use core::{marker::PhantomData, ops::Range};

/// Collectives over a group of devices, called once with every member's tensor.
///
/// Member `i` is position `i` of the tensors given, each on its own member's device and every one
/// of one shape. A chunk is a member's share of a dimension, as even as possible with the first
/// members holding one more; a dimension split into chunks holds at least one element per member,
/// since a backend never receives an empty slice. The defaults emulate each collective with
/// transfers, slices, concatenations and additions, so every backend runs them; a backend with a
/// native collective between its devices overrides them.
pub trait CollectiveOps<B: Backend> {
    /// Every member receives `op` over every member's tensor.
    fn float_all_reduce(tensors: Vec<FloatTensor<B>>, op: ReduceOperation) -> Vec<FloatTensor<B>> {
        EmulatedCollectives::<B>::float_all_reduce(tensors, op)
    }

    /// Every member receives every member's tensor, concatenated along `dim` in member order.
    fn float_all_gather(tensors: Vec<FloatTensor<B>>, dim: usize) -> Vec<FloatTensor<B>> {
        EmulatedCollectives::<B>::float_all_gather(tensors, dim)
    }

    /// Member `i` receives chunk `i` along `dim` of `op` over every member's tensor.
    fn float_reduce_scatter(
        tensors: Vec<FloatTensor<B>>,
        dim: usize,
        op: ReduceOperation,
    ) -> Vec<FloatTensor<B>> {
        EmulatedCollectives::<B>::float_reduce_scatter(tensors, dim, op)
    }

    /// Member `i` receives chunk `i` along `split_dim` of every member's tensor, concatenated along
    /// `concat_dim` in member order.
    fn float_all_to_all(
        tensors: Vec<FloatTensor<B>>,
        split_dim: usize,
        concat_dim: usize,
    ) -> Vec<FloatTensor<B>> {
        EmulatedCollectives::<B>::float_all_to_all(tensors, split_dim, concat_dim)
    }

    /// Each of `devices` receives `tensor`.
    fn float_broadcast(tensor: FloatTensor<B>, devices: &[Device<B>]) -> Vec<FloatTensor<B>> {
        EmulatedCollectives::<B>::float_broadcast(tensor, devices)
    }

    /// Every member receives `op` over every member's tensor.
    fn int_all_reduce(tensors: Vec<IntTensor<B>>, op: ReduceOperation) -> Vec<IntTensor<B>> {
        EmulatedCollectives::<B>::int_all_reduce(tensors, op)
    }

    /// Every member receives every member's tensor, concatenated along `dim` in member order.
    fn int_all_gather(tensors: Vec<IntTensor<B>>, dim: usize) -> Vec<IntTensor<B>> {
        EmulatedCollectives::<B>::int_all_gather(tensors, dim)
    }

    /// Member `i` receives chunk `i` along `dim` of `op` over every member's tensor.
    fn int_reduce_scatter(
        tensors: Vec<IntTensor<B>>,
        dim: usize,
        op: ReduceOperation,
    ) -> Vec<IntTensor<B>> {
        EmulatedCollectives::<B>::int_reduce_scatter(tensors, dim, op)
    }

    /// Member `i` receives chunk `i` along `split_dim` of every member's tensor, concatenated along
    /// `concat_dim` in member order.
    fn int_all_to_all(
        tensors: Vec<IntTensor<B>>,
        split_dim: usize,
        concat_dim: usize,
    ) -> Vec<IntTensor<B>> {
        EmulatedCollectives::<B>::int_all_to_all(tensors, split_dim, concat_dim)
    }

    /// Each of `devices` receives `tensor`.
    fn int_broadcast(tensor: IntTensor<B>, devices: &[Device<B>]) -> Vec<IntTensor<B>> {
        EmulatedCollectives::<B>::int_broadcast(tensor, devices)
    }

    /// Every member receives every member's tensor, concatenated along `dim` in member order.
    fn bool_all_gather(tensors: Vec<BoolTensor<B>>, dim: usize) -> Vec<BoolTensor<B>> {
        EmulatedCollectives::<B>::bool_all_gather(tensors, dim)
    }

    /// Member `i` receives chunk `i` along `split_dim` of every member's tensor, concatenated along
    /// `concat_dim` in member order.
    fn bool_all_to_all(
        tensors: Vec<BoolTensor<B>>,
        split_dim: usize,
        concat_dim: usize,
    ) -> Vec<BoolTensor<B>> {
        EmulatedCollectives::<B>::bool_all_to_all(tensors, split_dim, concat_dim)
    }

    /// Each of `devices` receives `tensor`.
    fn bool_broadcast(tensor: BoolTensor<B>, devices: &[Device<B>]) -> Vec<BoolTensor<B>> {
        EmulatedCollectives::<B>::bool_broadcast(tensor, devices)
    }
}

/// The collectives of every tensor kind emulated with ordinary tensor ops, transfers between
/// devices, slices, concatenations and additions. Its methods are [`CollectiveOps`]' defaults, by a
/// name an override can call when it falls back.
pub struct EmulatedCollectives<B> {
    _backend: PhantomData<B>,
}

impl<B: Backend> EmulatedCollectives<B> {
    /// See [`CollectiveOps::float_all_reduce`].
    pub fn float_all_reduce(
        tensors: Vec<FloatTensor<B>>,
        op: ReduceOperation,
    ) -> Vec<FloatTensor<B>> {
        Self::all_reduce(tensors, B::float_to_device, |parts| {
            Self::float_reduced(parts, op)
        })
    }

    /// See [`CollectiveOps::float_all_gather`].
    pub fn float_all_gather(tensors: Vec<FloatTensor<B>>, dim: usize) -> Vec<FloatTensor<B>> {
        Self::all_gather(tensors, dim, B::float_to_device, B::float_cat)
    }

    /// See [`CollectiveOps::float_reduce_scatter`].
    pub fn float_reduce_scatter(
        tensors: Vec<FloatTensor<B>>,
        dim: usize,
        op: ReduceOperation,
    ) -> Vec<FloatTensor<B>> {
        Self::reduce_scatter(tensors, dim, B::float_to_device, B::float_slice, |parts| {
            Self::float_reduced(parts, op)
        })
    }

    /// See [`CollectiveOps::float_all_to_all`].
    pub fn float_all_to_all(
        tensors: Vec<FloatTensor<B>>,
        split_dim: usize,
        concat_dim: usize,
    ) -> Vec<FloatTensor<B>> {
        Self::all_to_all(
            tensors,
            split_dim,
            concat_dim,
            B::float_to_device,
            B::float_slice,
            B::float_cat,
        )
    }

    /// See [`CollectiveOps::float_broadcast`].
    pub fn float_broadcast(tensor: FloatTensor<B>, devices: &[Device<B>]) -> Vec<FloatTensor<B>> {
        Self::broadcast(tensor, devices, B::float_to_device)
    }

    /// See [`CollectiveOps::int_all_reduce`].
    pub fn int_all_reduce(tensors: Vec<IntTensor<B>>, op: ReduceOperation) -> Vec<IntTensor<B>> {
        Self::all_reduce(tensors, B::int_to_device, |parts| {
            Self::int_reduced(parts, op)
        })
    }

    /// See [`CollectiveOps::int_all_gather`].
    pub fn int_all_gather(tensors: Vec<IntTensor<B>>, dim: usize) -> Vec<IntTensor<B>> {
        Self::all_gather(tensors, dim, B::int_to_device, B::int_cat)
    }

    /// See [`CollectiveOps::int_reduce_scatter`].
    pub fn int_reduce_scatter(
        tensors: Vec<IntTensor<B>>,
        dim: usize,
        op: ReduceOperation,
    ) -> Vec<IntTensor<B>> {
        Self::reduce_scatter(tensors, dim, B::int_to_device, B::int_slice, |parts| {
            Self::int_reduced(parts, op)
        })
    }

    /// See [`CollectiveOps::int_all_to_all`].
    pub fn int_all_to_all(
        tensors: Vec<IntTensor<B>>,
        split_dim: usize,
        concat_dim: usize,
    ) -> Vec<IntTensor<B>> {
        Self::all_to_all(
            tensors,
            split_dim,
            concat_dim,
            B::int_to_device,
            B::int_slice,
            B::int_cat,
        )
    }

    /// See [`CollectiveOps::int_broadcast`].
    pub fn int_broadcast(tensor: IntTensor<B>, devices: &[Device<B>]) -> Vec<IntTensor<B>> {
        Self::broadcast(tensor, devices, B::int_to_device)
    }

    /// See [`CollectiveOps::bool_all_gather`].
    pub fn bool_all_gather(tensors: Vec<BoolTensor<B>>, dim: usize) -> Vec<BoolTensor<B>> {
        Self::all_gather(tensors, dim, Self::bool_to_device, B::bool_cat)
    }

    /// See [`CollectiveOps::bool_all_to_all`].
    pub fn bool_all_to_all(
        tensors: Vec<BoolTensor<B>>,
        split_dim: usize,
        concat_dim: usize,
    ) -> Vec<BoolTensor<B>> {
        Self::all_to_all(
            tensors,
            split_dim,
            concat_dim,
            Self::bool_to_device,
            B::bool_slice,
            B::bool_cat,
        )
    }

    /// See [`CollectiveOps::bool_broadcast`].
    pub fn bool_broadcast(tensor: BoolTensor<B>, devices: &[Device<B>]) -> Vec<BoolTensor<B>> {
        Self::broadcast(tensor, devices, Self::bool_to_device)
    }

    fn bool_to_device(tensor: BoolTensor<B>, device: &Device<B>) -> BoolTensor<B> {
        let dtype = tensor.dtype().into();
        B::bool_to_device(tensor, device, dtype)
    }

    /// Reduces once on the first member and broadcasts the result, so each tensor crosses a link
    /// once each way rather than to every member.
    fn all_reduce<T, D, R>(tensors: Vec<T>, to_device: D, reduce: R) -> Vec<T>
    where
        T: TensorMetadata<Device = Device<B>>,
        D: Fn(T, &Device<B>) -> T,
        R: Fn(Vec<T>) -> T,
    {
        let devices = Self::devices(&tensors);
        let Some(root) = devices.first() else {
            return Vec::new();
        };
        let reduced = reduce(Self::moved_to(&tensors, root, &to_device));
        Self::broadcast(reduced, &devices, to_device)
    }

    fn all_gather<T, D, C>(tensors: Vec<T>, dim: usize, to_device: D, cat: C) -> Vec<T>
    where
        T: TensorMetadata<Device = Device<B>>,
        D: Fn(T, &Device<B>) -> T,
        C: Fn(Vec<T>, usize) -> T,
    {
        Self::devices(&tensors)
            .iter()
            .map(|device| cat(Self::moved_to(&tensors, device, &to_device), dim))
            .collect()
    }

    /// Only each member's chunk moves to it.
    fn reduce_scatter<T, D, S, R>(
        tensors: Vec<T>,
        dim: usize,
        to_device: D,
        slice: S,
        reduce: R,
    ) -> Vec<T>
    where
        T: TensorMetadata<Device = Device<B>>,
        D: Fn(T, &Device<B>) -> T,
        S: Fn(T, &[Slice]) -> T,
        R: Fn(Vec<T>) -> T,
    {
        let split = DimSplit::new(&tensors, dim);
        Self::devices(&tensors)
            .iter()
            .enumerate()
            .map(|(member, device)| {
                let chunks =
                    Self::member_chunks(&tensors, &split, member, device, &to_device, &slice);
                reduce(chunks)
            })
            .collect()
    }

    /// Only the chunks that change member move.
    fn all_to_all<T, D, S, C>(
        tensors: Vec<T>,
        split_dim: usize,
        concat_dim: usize,
        to_device: D,
        slice: S,
        cat: C,
    ) -> Vec<T>
    where
        T: TensorMetadata<Device = Device<B>>,
        D: Fn(T, &Device<B>) -> T,
        S: Fn(T, &[Slice]) -> T,
        C: Fn(Vec<T>, usize) -> T,
    {
        let split = DimSplit::new(&tensors, split_dim);
        Self::devices(&tensors)
            .iter()
            .enumerate()
            .map(|(member, device)| {
                let chunks =
                    Self::member_chunks(&tensors, &split, member, device, &to_device, &slice);
                cat(chunks, concat_dim)
            })
            .collect()
    }

    fn broadcast<T, D>(tensor: T, devices: &[Device<B>], to_device: D) -> Vec<T>
    where
        T: Clone,
        D: Fn(T, &Device<B>) -> T,
    {
        devices
            .iter()
            .map(|device| to_device(tensor.clone(), device))
            .collect()
    }

    fn devices<T>(tensors: &[T]) -> Vec<Device<B>>
    where
        T: TensorMetadata<Device = Device<B>>,
    {
        tensors.iter().map(TensorMetadata::device).collect()
    }

    fn moved_to<T, D>(tensors: &[T], device: &Device<B>, to_device: &D) -> Vec<T>
    where
        T: Clone,
        D: Fn(T, &Device<B>) -> T,
    {
        tensors
            .iter()
            .map(|tensor| to_device(tensor.clone(), device))
            .collect()
    }

    /// `member`'s chunk of every member's tensor, moved to `device`.
    fn member_chunks<T, D, S>(
        tensors: &[T],
        split: &DimSplit,
        member: usize,
        device: &Device<B>,
        to_device: &D,
        slice: &S,
    ) -> Vec<T>
    where
        T: Clone,
        D: Fn(T, &Device<B>) -> T,
        S: Fn(T, &[Slice]) -> T,
    {
        let slices = split.slices(member);
        tensors
            .iter()
            .map(|tensor| to_device(slice(tensor.clone(), &slices), device))
            .collect()
    }

    /// A mean divides each part first, as NCCL averages floats, so a sum past the type's range
    /// still averages.
    fn float_reduced(parts: Vec<FloatTensor<B>>, op: ReduceOperation) -> FloatTensor<B> {
        let members = parts.len();
        let parts = parts.into_iter().map(|part| match op {
            ReduceOperation::Sum => part,
            ReduceOperation::Mean => B::float_div_scalar(part, members.into()),
        });
        parts.reduce(B::float_add).expect("a group has a member")
    }

    /// A mean divides the sum, so it truncates once, as the backend's integer division does.
    fn int_reduced(parts: Vec<IntTensor<B>>, op: ReduceOperation) -> IntTensor<B> {
        let members = parts.len();
        let sum = parts
            .into_iter()
            .reduce(B::int_add)
            .expect("a group has a member");
        match op {
            ReduceOperation::Sum => sum,
            ReduceOperation::Mean => B::int_div_scalar(sum, members.into()),
        }
    }
}

/// Dimension `dim`, of length `len`, cut into one chunk per member, a member being one of the
/// tensors a collective is given: as even as possible, with the first members holding one more.
///
/// A caller that splits a tensor itself must cut it the same way, so this is public.
#[derive(Clone, Copy, Debug)]
pub struct DimSplit {
    /// The dimension the chunks cut along.
    pub dim: usize,
    /// How many elements that dimension holds.
    pub len: usize,
    /// How many chunks it is cut into, one per member.
    pub members: usize,
}

impl DimSplit {
    fn new<T: TensorMetadata>(tensors: &[T], dim: usize) -> Self {
        let split = Self {
            dim,
            len: tensors.first().map_or(0, |tensor| tensor.shape()[dim]),
            members: tensors.len(),
        };
        assert!(
            split.len >= split.members,
            "dimension {dim} holds {} elements, fewer than the {} members it splits over",
            split.len,
            split.members,
        );
        split
    }

    /// The chunk member `member` of `members` holds of a split into `chunks`: the members form
    /// that many contiguous groups, each holding its chunk alike.
    ///
    /// # Assumptions
    ///
    /// `member` is below `members`, and `chunks` is at least one and divides `members`.
    pub fn chunk_of(member: usize, members: usize, chunks: usize) -> usize {
        member / (members / chunks)
    }

    /// `dims`, a tensor's extents, cut to the shard member `member` of `members` holds under
    /// `sharding`: a split dim to its chunk, every other dim whole.
    ///
    /// # Assumptions
    ///
    /// `sharding` is one `members` members can hold a tensor of `dims` under: its split dim is
    /// one of `dims`, and its chunks are as [`chunk_of`](Self::chunk_of) assumes. `member` is
    /// below `members`.
    pub fn cut_to_member(dims: &mut [usize], sharding: Sharding, member: usize, members: usize) {
        if let (Some(dim), Some(chunks)) = (sharding.split_dim(), sharding.num_chunks(members)) {
            let split = Self {
                dim,
                len: dims[dim],
                members: chunks,
            };
            dims[dim] = split.range(Self::chunk_of(member, members, chunks)).len();
        }
    }

    /// The indices along `dim` that `member` holds.
    pub fn range(&self, member: usize) -> Range<usize> {
        let base = self.len / self.members;
        let longer = self.len % self.members;
        let start = member * base + member.min(longer);
        start..start + base + usize::from(member < longer)
    }

    /// The slices that select `member`'s chunk.
    pub fn slices(&self, member: usize) -> Vec<Slice> {
        let range = self.range(member);
        (0..=self.dim)
            .map(|axis| match axis == self.dim {
                true => Slice::new(range.start as isize, Some(range.end as isize), 1),
                false => Slice::full(),
            })
            .collect()
    }

    /// Whether every chunk of a tensor of `rank` dims quantized by `scheme` holds whole blocks, so
    /// its codes and scales cut without changing any of them, and, along the packed axis, whole
    /// packed words, which a device stores a quantized tensor in.
    pub fn cuts_whole_quantized_units(&self, scheme: &QuantScheme, rank: usize) -> bool {
        let block = scheme
            .levels()
            .map(|level| match self.level_extent(&level.size, rank) {
                BlockExtent::Values(values) => values.get() as usize,
                BlockExtent::WholeAxis => 1,
            })
            .fold(1, least_common_multiple);
        let packed = match scheme.packing_dim() {
            Some(packed_dim) if rank - 1 - packed_dim == self.dim => scheme.num_quants(),
            _ => 1,
        };
        match least_common_multiple(block, packed) {
            1 => true,
            unit => self.len.is_multiple_of(self.members * unit),
        }
    }

    /// How far one scale of a tensor of `rank` dims quantized by `scheme` reaches along the split:
    /// one over the whole axis is each chunk's too, and any other is cut with the values.
    fn scale_extent(&self, scheme: &QuantScheme, rank: usize) -> BlockExtent {
        self.level_extent(&inner_level(scheme).size, rank)
    }

    /// How far a block of `size` reaches along the split dim of a tensor of `rank` dims.
    fn level_extent(&self, size: &BlockSize, rank: usize) -> BlockExtent {
        let from_last = rank - 1 - self.dim;
        (size.extents_in_rank(rank).nth_back(from_last))
            .expect("the split should be along one of the dims")
    }

    /// Whether a two-level scheme's coarser scales vary along the split dim of a tensor of `rank`
    /// dims, so each chunk holds its own part of their grid rather than the whole of it.
    fn cuts_coarser(&self, scheme: &QuantScheme, rank: usize) -> bool {
        (scheme.levels().nth(1))
            .is_some_and(|coarser| self.level_extent(&coarser.size, rank) != BlockExtent::WholeAxis)
    }

    /// Each member's chunk of `data`, in member order, cut on the host. A quantized chunk keeps
    /// its codes and scales as they are.
    ///
    /// # Panics
    ///
    /// When `dim` does not hold `len` elements, or when `data` is quantized and the chunks would
    /// not [hold whole units](Self::cuts_whole_quantized_units).
    pub fn data_chunks(self, data: &TensorData) -> Box<dyn Iterator<Item = TensorData> + '_> {
        match data.dtype() {
            DType::QFloat(_) => Box::new(self.quantized_chunks(data).into_iter()),
            _ => Box::new(self.plain_chunks(data)),
        }
    }

    /// The whole of the data `chunks` cut into, the inverse of
    /// [`data_chunks`](Self::data_chunks).
    ///
    /// # Errors
    ///
    /// When quantized chunks differ in a scale the whole keeps once: a per-tensor scale, or a
    /// two-level scheme's global one.
    ///
    /// # Panics
    ///
    /// When there is not one chunk per member, or a chunk does not hold its member's range.
    pub fn whole_data(self, chunks: &[TensorData]) -> Result<TensorData, ShardingError> {
        assert_eq!(chunks.len(), self.members, "one chunk per member");
        match chunks[0].dtype() {
            DType::QFloat(_) => self.whole_quantized(chunks),
            _ => Ok(self.whole_plain(chunks)),
        }
    }

    fn quantized_chunks(self, data: &TensorData) -> Vec<TensorData> {
        let parts = QuantizedParts::new(data);
        assert!(
            self.cuts_whole_quantized_units(&parts.scheme, data.shape().num_dims()),
            "{} chunks of dimension {} of a tensor of shape {:?} cut its blocks or packed words \
             under {:?}",
            self.members,
            self.dim,
            data.shape(),
            parts.scheme,
        );
        let (values, scales) = (parts.values.as_bytes(), parts.scales.as_bytes());
        let values_split = self.stored_split(&parts, &parts.values);
        let scales_split = match self.scale_extent(&parts.scheme, data.shape().num_dims()) {
            BlockExtent::Values(_) => Some(self.stored_split(&parts, &parts.scales)),
            BlockExtent::WholeAxis => None,
        };
        let cuts_coarser = self.cuts_coarser(&parts.scheme, data.shape().num_dims());
        (0..self.members)
            .map(|member| {
                let mut shape = data.shape().clone();
                shape[self.dim] = self.range(member).len();
                let values =
                    (values_split.byte_ranges(&parts.values, member)).map(|range| &values[range]);
                let scales: Vec<_> = match scales_split {
                    Some(split) => (split.byte_ranges(&parts.scales, member))
                        .map(|range| &scales[range])
                        .collect(),
                    None => vec![scales],
                };
                let coarser: Vec<_> = match (&parts.coarser, cuts_coarser) {
                    (Some(coarser), true) => (self.stored_split(&parts, coarser))
                        .byte_ranges(coarser, member)
                        .map(|range| &coarser.as_bytes()[range])
                        .collect(),
                    (Some(coarser), false) => vec![coarser.as_bytes()],
                    (None, _) => Vec::new(),
                };
                parts.chunk(shape, values.chain(scales).chain(coarser))
            })
            .collect()
    }

    fn whole_quantized(self, chunks: &[TensorData]) -> Result<TensorData, ShardingError> {
        let parts: Vec<_> = chunks.iter().map(QuantizedParts::new).collect();
        let rank = chunks[0].shape().num_dims();
        let extent = self.scale_extent(&parts[0].scheme, rank);
        let cuts_coarser = self.cuts_coarser(&parts[0].scheme, rank);
        if let Some(shard) =
            (parts.iter()).position(|part| !part.joins(&parts[0], extent, cuts_coarser))
        {
            return Err(ShardingError::QuantizedScales { shard });
        }
        // Chunks quantized each on their own can end inside a packed word, whose padding the
        // whole must not keep.
        let num_quants = parts[0].scheme.num_quants();
        let (_, leading) = chunks.split_last().expect("one chunk per member");
        if parts[0].packed_axis == Some(self.dim)
            && leading
                .iter()
                .any(|chunk| chunk.shape()[self.dim] % num_quants != 0)
        {
            return Ok(self.whole_decoded(chunks));
        }
        let joined = |section: fn(&QuantizedParts) -> &TensorData| {
            let sections: Vec<_> = parts.iter().map(|part| section(part).clone()).collect();
            let split = self.stored_split(&parts[0], &sections[0]);
            let len = sections.iter().map(|chunk| chunk.shape()[split.dim]).sum();
            DimSplit { len, ..split }.whole_plain(&sections)
        };
        let values = joined(|part| &part.values);
        let scales = match extent {
            BlockExtent::WholeAxis => parts[0].scales.clone(),
            BlockExtent::Values(_) => joined(|part| &part.scales),
        };
        let coarser = parts[0].coarser.as_ref().map(|first| match cuts_coarser {
            true => joined(|part| {
                (part.coarser.as_ref())
                    .expect("every chunk of a two-level scheme holds its coarser scales")
            }),
            false => first.clone(),
        });
        let mut shape = chunks[0].shape().clone();
        shape[self.dim] = self.len;
        let pieces = [values.as_bytes(), scales.as_bytes()].into_iter();
        Ok(parts[0].chunk(
            shape,
            pieces.chain(coarser.as_ref().map(TensorData::as_bytes)),
        ))
    }

    /// The whole of quantized `chunks`, their codes and scales decoded, joined and quantized
    /// again.
    fn whole_decoded(self, chunks: &[TensorData]) -> TensorData {
        let DType::QFloat(scheme) = chunks[0].dtype() else {
            unreachable!("Only quantized data has codes and scales")
        };
        let mut coarser_chunks = Vec::new();
        let (codes, scales): (Vec<_>, Vec<_>) = (chunks.iter())
            .map(|chunk| {
                let shape = chunk.shape().clone();
                let (codes, scales) = QuantizedBytes {
                    bytes: chunk.bytes().clone(),
                    scheme,
                    shape: shape.clone(),
                }
                .into_vec_i8();
                coarser_chunks.extend(
                    (scales.coarser.zip(coarser_shape(&shape, &scheme)))
                        .map(|(coarser, grid)| TensorData::new(coarser, grid)),
                );
                let block = TensorData::new(scales.block, params_shape(&shape, &scheme));
                (TensorData::new(codes, shape), block)
            })
            .unzip();
        let codes = self.whole_plain(&codes);
        let scales = match self.scale_extent(&scheme, codes.shape().num_dims()) {
            BlockExtent::WholeAxis => scales[0].clone(),
            BlockExtent::Values(_) => {
                let len = scales.iter().map(|scale| scale.shape()[self.dim]).sum();
                DimSplit { len, ..self }.whole_plain(&scales)
            }
        };
        let coarser = coarser_chunks.first().map(|first| {
            match self.cuts_coarser(&scheme, codes.shape().num_dims()) {
                true => {
                    let len = coarser_chunks
                        .iter()
                        .map(|grid| grid.shape()[self.dim])
                        .sum();
                    DimSplit { len, ..self }.whole_plain(&coarser_chunks)
                }
                false => first.clone(),
            }
        });
        let coarser = coarser.map(|grid| grid.try_into_vec::<f32>().expect("Scales are f32"));
        let shape = codes.shape().clone();
        let codes = codes.try_into_vec::<i8>().expect("Codes are i8");
        let scales = scales.try_into_vec::<f32>().expect("Scales are f32");
        TensorData::quantized(codes, shape, scheme, &scales, coarser.as_deref())
    }

    /// The same split over a section of a quantized tensor's stored bytes: along the dim it lies
    /// on there, as long as the section is there.
    fn stored_split(self, parts: &QuantizedParts, section: &TensorData) -> Self {
        let dim = parts.stored_dim(self.dim);
        Self {
            dim,
            len: section.shape()[dim],
            ..self
        }
    }

    fn plain_chunks(self, data: &TensorData) -> impl Iterator<Item = TensorData> + '_ {
        let shape = data.shape();
        assert!(
            shape.as_slice().get(self.dim) == Some(&self.len),
            "dimension {} of a tensor of shape {shape:?} does not hold {} elements",
            self.dim,
            self.len,
        );
        (0..self.members).map(move |member| {
            let mut chunk_shape = shape.clone();
            chunk_shape[self.dim] = self.range(member).len();
            TensorData::from_bytes(self.chunk_bytes(data, member), chunk_shape, data.dtype())
        })
    }

    /// `member`'s bytes of `data`. A chunk in one piece is a window into `data` where its storage
    /// has windows, so a file-backed tensor reads only that range.
    fn chunk_bytes(&self, data: &TensorData, member: usize) -> Bytes {
        let pieces = self.byte_ranges(data, member);
        if pieces.len() == 1
            && let Some(piece) = pieces.clone().next()
            && let Ok(window) = data.bytes().view(piece.start, piece.end)
        {
            return window;
        }
        concatenated(data.as_bytes(), pieces)
    }

    /// Where `member`'s chunk sits in `data`: one byte range for each index of the dims before
    /// `dim`.
    fn byte_ranges(
        &self,
        data: &TensorData,
        member: usize,
    ) -> impl ExactSizeIterator<Item = Range<usize>> + Clone + use<> {
        let shape = data.shape().as_slice();
        let blocks: usize = shape[..self.dim].iter().product();
        let row_size = shape[self.dim + 1..].iter().product::<usize>() * data.dtype().size();
        let rows = self.range(member);
        let len = self.len;
        (0..blocks).map(move |block| {
            let start = (block * len + rows.start) * row_size;
            start..start + rows.len() * row_size
        })
    }

    fn whole_plain(self, chunks: &[TensorData]) -> TensorData {
        let dtype = chunks[0].dtype();
        let mut shape = chunks[0].shape().clone();
        shape[self.dim] = self.len;
        let outer: usize = shape[..self.dim].iter().product();
        let row_size = shape[self.dim + 1..].iter().product::<usize>() * dtype.size();
        let len = shape.num_elements() * dtype.size();
        let mut whole =
            Bytes::from_elems(Vec::<u128>::with_capacity(len.div_ceil(size_of::<u128>())));
        for block in 0..outer {
            for (member, chunk) in chunks.iter().enumerate() {
                let rows = self.range(member).len();
                assert_eq!(
                    chunk.shape()[self.dim],
                    rows,
                    "chunk {member} holds its range"
                );
                let size = rows * row_size;
                whole.extend_from_byte_slice(&chunk.as_bytes()[block * size..(block + 1) * size]);
            }
        }
        TensorData::from_bytes(whole, shape, dtype)
    }
}

fn least_common_multiple(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

/// A quantized tensor's stored bytes as the plain tensors they are: its values as the words or
/// bytes that hold them, its block scales, and a two-level scheme's coarser scales. Each cuts and
/// joins along a dim like any plain tensor, so no code or scale is decoded on the way.
///
/// A store packed along an outer axis lays its words, and its block scales, with that axis
/// innermost and the innermost axis in its place ([`PackedOrder`](burn_std::PackedOrder)).
struct QuantizedParts {
    scheme: QuantScheme,
    /// The axis the values are packed along, `None` for a native store.
    packed_axis: Option<usize>,
    /// The words, or the bytes of a native store, in stored order.
    values: TensorData,
    /// One scale per block in stored order, or a single one for a per-tensor scheme.
    scales: TensorData,
    /// A two-level scheme's coarser scales, in the stored order the block scales follow: a grid
    /// each chunk holds its part of along a dim it varies along, and keeps whole along any other.
    coarser: Option<TensorData>,
}

impl QuantizedParts {
    fn new(data: &TensorData) -> Self {
        let DType::QFloat(scheme) = data.dtype() else {
            unreachable!("Only quantized data has codes and scales")
        };
        let shape = data.shape();
        let packed_axis = (scheme.packing_dim()).map(|packed| shape.num_dims() - 1 - packed);
        let lay = |mut dims: Shape| {
            if let Some(axis) = packed_axis {
                dims.as_mut_slice().swap(axis, shape.num_dims() - 1);
            }
            dims
        };
        let mut values_shape = lay(shape.clone());
        let value_bytes = match packed_axis {
            Some(_) => {
                let last = values_shape.num_dims() - 1;
                values_shape[last] = values_shape[last].div_ceil(scheme.num_quants());
                scheme.size_bits_stored().div_ceil(u8::BITS as usize)
            }
            None => size_of::<i8>(),
        };
        let scales_shape = match inner_level(&scheme).size {
            BlockSize::TENSOR => params_shape(shape, &scheme),
            _ => lay(params_shape(shape, &scheme)),
        };
        let scale_bytes = scale_size(inner_level(&scheme).dtype);
        let values_end = values_shape.num_elements() * value_bytes;
        let scales_end = values_end + scales_shape.num_elements() * scale_bytes;
        let section = |start: usize, end: usize| {
            (data.bytes().view(start, end))
                .unwrap_or_else(|_| Bytes::from_bytes_vec(data.as_bytes()[start..end].to_vec()))
        };
        Self {
            scheme,
            packed_axis,
            values: TensorData::from_bytes(
                section(0, values_end),
                values_shape,
                unsigned_of_size(value_bytes),
            ),
            scales: TensorData::from_bytes(
                section(values_end, scales_end),
                scales_shape,
                unsigned_of_size(scale_bytes),
            ),
            coarser: coarser_shape(shape, &scheme).map(|grid| {
                let grid = match scheme.levels().nth(1).map(|level| level.size) {
                    Some(BlockSize::TENSOR) => grid,
                    _ => lay(grid),
                };
                let coarser_end = scales_end + coarser_scales_size(&scheme, shape);
                TensorData::from_bytes(
                    section(scales_end, coarser_end),
                    grid,
                    unsigned_of_size(size_of::<f32>()),
                )
            }),
        }
    }

    /// Where dim `dim` of the tensor lies in its stored sections.
    fn stored_dim(&self, dim: usize) -> usize {
        let last = self.values.shape().num_dims() - 1;
        match self.packed_axis {
            Some(axis) if dim == axis => last,
            Some(axis) if dim == last => axis,
            _ => dim,
        }
    }

    /// Whether these parts and `first` share the scales a whole joined along an axis keeps once:
    /// the block scales where they reach `extent` of it, the coarser ones unless the split
    /// `cuts_coarser`.
    fn joins(&self, first: &Self, extent: BlockExtent, cuts_coarser: bool) -> bool {
        let coarser_joins = cuts_coarser
            || self.coarser.as_ref().map(TensorData::as_bytes)
                == first.coarser.as_ref().map(TensorData::as_bytes);
        coarser_joins
            && (extent != BlockExtent::WholeAxis
                || self.scales.as_bytes() == first.scales.as_bytes())
    }

    /// The quantized tensor of `shape` whose values, block scales and coarser scales are `pieces`
    /// end to end: each byte is copied once.
    fn chunk<'a>(&'a self, shape: Shape, pieces: impl Iterator<Item = &'a [u8]>) -> TensorData {
        let pieces: Vec<_> = pieces.collect();
        let len = pieces.iter().map(|piece| piece.len()).sum::<usize>();
        let mut bytes =
            Bytes::from_elems(Vec::<u128>::with_capacity(len.div_ceil(size_of::<u128>())));
        for piece in pieces {
            bytes.extend_from_byte_slice(piece);
        }
        TensorData::from_bytes(bytes, shape, DType::QFloat(self.scheme))
    }
}

/// The unsigned integer type `bytes` wide, which a stored section of that element size is read as.
fn unsigned_of_size(bytes: usize) -> DType {
    match bytes {
        1 => DType::U8,
        2 => DType::U16,
        4 => DType::U32,
        8 => DType::U64,
        _ => unreachable!("A quantized store or scale is 1, 2, 4 or 8 bytes wide, not {bytes}"),
    }
}

/// The `ranges` of `bytes` end to end, in a u128 buffer: it is aligned to `MAX_ALIGN`, so the
/// result is not copied again to reach it.
fn concatenated(bytes: &[u8], ranges: impl Iterator<Item = Range<usize>> + Clone) -> Bytes {
    let len: usize = ranges.clone().map(|range| range.len()).sum();
    let mut concatenated =
        Bytes::from_elems(Vec::<u128>::with_capacity(len.div_ceil(size_of::<u128>())));
    for range in ranges {
        concatenated.extend_from_byte_slice(&bytes[range]);
    }
    concatenated
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    #[cfg(feature = "std")]
    use burn_std::Reader;
    use burn_std::{BlockScale, QuantStore, QuantValue, ScaleDtype};

    #[test]
    fn a_split_gives_the_first_members_one_more() {
        let split = DimSplit {
            dim: 0,
            len: 7,
            members: 3,
        };
        let ranges: Vec<_> = (0..3).map(|member| split.range(member)).collect();

        assert_eq!(ranges, [0..3, 3..5, 5..7]);
    }

    #[test]
    fn a_replicated_split_cuts_every_member_of_a_group_to_its_chunk() {
        let sharding = Sharding::ReplicatedSplit { dim: 0, groups: 2 };
        let cut = |member| {
            let mut dims = [3, 2];
            DimSplit::cut_to_member(&mut dims, sharding, member, 4);
            dims
        };

        assert_eq!(
            (0..4).map(cut).collect::<Vec<_>>(),
            [[2, 2], [2, 2], [1, 2], [1, 2]]
        );
    }

    #[test]
    fn a_replicated_tensor_is_whole_on_every_member() {
        let mut dims = [3, 2];
        DimSplit::cut_to_member(&mut dims, Sharding::Replicated, 1, 2);

        assert_eq!(dims, [3, 2]);
    }

    #[test]
    fn data_chunks_cut_every_block_along_an_inner_dim() {
        let data = TensorData::new((0..12).collect::<Vec<i32>>(), [2, 3, 2]);
        let split = DimSplit {
            dim: 1,
            len: 3,
            members: 2,
        };

        let chunks: Vec<_> = split.data_chunks(&data).collect();

        assert_eq!(
            chunks,
            [
                TensorData::new(vec![0, 1, 2, 3, 6, 7, 8, 9], [2, 2, 2]),
                TensorData::new(vec![4, 5, 10, 11], [2, 1, 2]),
            ]
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn data_chunks_along_the_first_dim_read_only_their_range_of_a_file() {
        let whole = TensorData::new((0..12).collect::<Vec<i32>>(), [4, 3]);
        let path = std::env::temp_dir().join(format!("burn-data-chunks-{}", std::process::id()));
        std::fs::write(&path, whole.as_bytes()).unwrap();
        let bytes = Bytes::from_file(&path, 48, 0);
        let data = TensorData::from_bytes(bytes, [4, 3], DType::I32);
        let split = DimSplit {
            dim: 0,
            len: 4,
            members: 2,
        };

        let chunks: Vec<_> = split.data_chunks(&data).collect();

        assert_eq!(
            chunks,
            [
                TensorData::new(vec![0, 1, 2, 3, 4, 5], [2, 3]),
                TensorData::new(vec![6, 7, 8, 9, 10, 11], [2, 3]),
            ]
        );
        assert!(data.bytes().read(Reader::new().no_copy()).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[should_panic(expected = "dimension 2 of a tensor of shape")]
    fn data_chunks_refuse_a_dim_the_tensor_lacks() {
        let data = TensorData::new((0..12).collect::<Vec<i32>>(), [2, 6]);
        let split = DimSplit {
            dim: 2,
            len: 4,
            members: 2,
        };

        let _ = split.data_chunks(&data);
    }

    fn packed_two_level(packed_dim: usize) -> QuantScheme {
        QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_store(QuantStore::PackedU32(packed_dim))
            .with_levels([
                BlockScale::per_block([2], ScaleDtype::F32),
                BlockScale::per_tensor(ScaleDtype::F32),
            ])
    }

    #[test]
    fn quantized_chunks_keep_every_code_and_scale() {
        // Packed along an outer dim, the block scales are stored out of row-major order.
        for packed_dim in [0, 1] {
            let scheme = packed_two_level(packed_dim);
            let codes: Vec<i8> = (0..32).map(|i| (i % 16) as i8 - 8).collect();
            let scales: Vec<f32> = (1..=16).map(|i| i as f32 * 0.25).collect();
            let data = TensorData::quantized(codes.clone(), [2, 16], scheme, &scales, Some(&[3.0]));
            let split = DimSplit {
                dim: 1,
                len: 16,
                members: 2,
            };

            let chunks: Vec<_> = split.data_chunks(&data).collect();

            let expected: Vec<_> = (0..2)
                .map(|member| {
                    let rows = 0..2;
                    let codes: Vec<i8> = rows
                        .clone()
                        .flat_map(|row| codes[row * 16 + member * 8..][..8].to_vec())
                        .collect();
                    let scales: Vec<f32> = rows
                        .flat_map(|row| scales[row * 8 + member * 4..][..4].to_vec())
                        .collect();
                    TensorData::quantized(codes, [2, 8], scheme, &scales, Some(&[3.0]))
                })
                .collect();
            assert_eq!(
                chunks, expected,
                "packed along dim {packed_dim} from the last"
            );
            assert_eq!(split.whole_data(&chunks), Ok(data));
        }
    }

    /// The chunks of `data` cut as its decoded codes and scales, then quantized again: what the
    /// stored bytes must cut into, without decoding them.
    fn decoded_chunks(split: DimSplit, data: &TensorData) -> Vec<TensorData> {
        let DType::QFloat(scheme) = data.dtype() else {
            unreachable!("quantized data")
        };
        let shape = data.shape().clone();
        let (codes, scales) = QuantizedBytes {
            bytes: data.bytes().clone(),
            scheme,
            shape: shape.clone(),
        }
        .into_vec_i8();
        let codes = TensorData::new(codes, shape.clone());
        let block_scales = TensorData::new(scales.block, params_shape(&shape, &scheme));
        let block_chunks: Vec<_> = match split.scale_extent(&scheme, shape.num_dims()) {
            BlockExtent::WholeAxis => vec![block_scales; split.members],
            BlockExtent::Values(_) => DimSplit {
                len: block_scales.shape()[split.dim],
                ..split
            }
            .plain_chunks(&block_scales)
            .collect(),
        };
        let coarser_chunks: Vec<Option<Vec<f32>>> =
            match (scales.coarser, coarser_shape(&shape, &scheme)) {
                (Some(coarser), Some(grid)) if split.cuts_coarser(&scheme, shape.num_dims()) => {
                    let grid = TensorData::new(coarser, grid);
                    DimSplit {
                        len: grid.shape()[split.dim],
                        ..split
                    }
                    .plain_chunks(&grid)
                    .map(|chunk| Some(chunk.try_to_vec::<f32>().unwrap()))
                    .collect()
                }
                (coarser, _) => vec![coarser; split.members],
            };
        split
            .plain_chunks(&codes)
            .zip(block_chunks)
            .zip(coarser_chunks)
            .map(|((codes, block), coarser)| {
                let shape = codes.shape().clone();
                let block = block.try_to_vec::<f32>().unwrap();
                TensorData::quantized(
                    codes.try_to_vec::<i8>().unwrap(),
                    shape,
                    scheme,
                    &block,
                    coarser.as_deref(),
                )
            })
            .collect()
    }

    #[test]
    fn quantized_chunks_cut_the_stored_bytes_as_decoding_would() {
        // MXFP4 under one coarser scale a column, its words and blocks down the dim before the
        // last: the row-factored weight as a projection serves it.
        let mut mxfp4_column_factored = QuantScheme::mxfp4_row_factored();
        mxfp4_column_factored.swap_dims(3, 1, 2);
        let nvfp4 = |store, block: &[u8]| {
            QuantScheme::default()
                .with_value(QuantValue::E2M1)
                .with_store(store)
                .with_levels([
                    BlockScale::per_block(block, ScaleDtype::UE4M3),
                    BlockScale::per_tensor(ScaleDtype::F32),
                ])
        };
        let schemes = [
            nvfp4(QuantStore::PackedU32(0), &[16]),
            nvfp4(QuantStore::PackedU32(1), &[16, 1]),
            nvfp4(QuantStore::PackedU32(2), &[16, 1, 1]),
            nvfp4(QuantStore::PackedNative(0), &[16]),
            QuantScheme::default()
                .with_value(QuantValue::Q8S)
                .with_store(QuantStore::Native)
                .with_levels([BlockScale::per_block([2], ScaleDtype::F32)]),
            QuantScheme::fp8_per_row(),
            QuantScheme::default()
                .with_value(QuantValue::Q4S)
                .with_store(QuantStore::PackedU32(1)),
            QuantScheme::mxfp4_row_factored(),
            mxfp4_column_factored,
        ];
        let shape = [32, 32, 32];
        let elements = shape.iter().product::<usize>();
        for scheme in schemes {
            let codes: Vec<i8> = (0..elements)
                .map(|index| match scheme.value {
                    QuantValue::Q8S => ((index % 251) as i16 - 125) as i8,
                    QuantValue::Q4S => (index % 16) as i8 - 8,
                    _ => (index % 16) as i8,
                })
                .collect();
            let blocks = params_shape(&Shape::from(shape), &scheme).num_elements();
            let scales: Vec<f32> = (0..blocks)
                .map(|block| (1 + block % 7) as f32 * 0.25)
                .collect();
            // Each coarser scale its own, so a grid cut along the wrong dim reads another's.
            let coarser = coarser_shape(&Shape::from(shape), &scheme).map(|grid| {
                (0..grid.num_elements())
                    .map(|i| 1.0 + i as f32)
                    .collect::<Vec<_>>()
            });
            let data = TensorData::quantized(codes, shape, scheme, &scales, coarser.as_deref());
            for (dim, members) in [(0, 2), (0, 3), (1, 2), (1, 4), (2, 2), (2, 4)] {
                let split = DimSplit {
                    dim,
                    len: shape[dim],
                    members,
                };
                if !split.cuts_whole_quantized_units(&scheme, shape.len()) {
                    continue;
                }

                let chunks: Vec<_> = split.data_chunks(&data).collect();

                assert_eq!(
                    chunks,
                    decoded_chunks(split, &data),
                    "{scheme:?} cut along dim {dim} into {members}"
                );
                assert_eq!(split.whole_data(&chunks), Ok(data.clone()));
            }
        }
    }

    #[test]
    fn quantized_chunks_ending_inside_a_packed_word_join_repacked() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_store(QuantStore::PackedU32(0));
        let quantized = |codes: Vec<i8>| {
            let len = codes.len();
            TensorData::quantized(codes, [len], scheme, &[1.0], None)
        };
        let split = DimSplit {
            dim: 0,
            len: 10,
            members: 2,
        };

        let whole = split.whole_data(&[
            quantized(vec![1, 2, 3, 4, 5]),
            quantized(vec![6, 7, 1, 2, 3]),
        ]);

        assert_eq!(whole, Ok(quantized(vec![1, 2, 3, 4, 5, 6, 7, 1, 2, 3])));
    }

    #[test]
    fn per_tensor_quantized_chunks_share_the_scale() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);
        let data = TensorData::quantized((0..6).collect::<Vec<i8>>(), [3, 2], scheme, &[0.5], None);
        let split = DimSplit {
            dim: 0,
            len: 3,
            members: 2,
        };

        let chunks: Vec<_> = split.data_chunks(&data).collect();

        assert_eq!(
            chunks,
            [
                TensorData::quantized(vec![0i8, 1, 2, 3], [2, 2], scheme, &[0.5], None),
                TensorData::quantized(vec![4i8, 5], [1, 2], scheme, &[0.5], None),
            ]
        );
        assert_eq!(split.whole_data(&chunks), Ok(data));
    }

    #[test]
    fn quantized_chunks_with_another_per_tensor_or_global_scale_do_not_join() {
        let per_tensor = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);
        let two_level = per_tensor.with_levels([
            BlockScale::per_block([2], ScaleDtype::F32),
            BlockScale::per_tensor(ScaleDtype::F32),
        ]);
        let codes = || vec![0i8, 1, 2, 3];
        let scaled = |scale| TensorData::quantized(codes(), [2, 2], per_tensor, &[scale], None);
        let global = |global| {
            TensorData::quantized(codes(), [2, 2], two_level, &[0.5, 0.5], Some(&[global]))
        };
        let split = DimSplit {
            dim: 0,
            len: 4,
            members: 2,
        };

        assert_eq!(
            split.whole_data(&[scaled(0.5), scaled(0.25)]),
            Err(ShardingError::QuantizedScales { shard: 1 })
        );
        assert_eq!(
            split.whole_data(&[global(2.0), global(3.0)]),
            Err(ShardingError::QuantizedScales { shard: 1 })
        );
    }

    #[test]
    fn only_an_even_split_into_multiples_of_the_block_cuts_whole_units() {
        // Natively stored, so only the blocks of two along the last dim bound a chunk.
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native)
            .with_levels([BlockScale::per_block([2], ScaleDtype::F32)]);
        let split = |len, members| DimSplit {
            dim: 1,
            len,
            members,
        };

        assert!(split(8, 4).cuts_whole_quantized_units(&scheme, 2));
        assert!(!split(4, 4).cuts_whole_quantized_units(&scheme, 2));
        // Chunks of 3, 3, 2 and 2: two of them end inside a block.
        assert!(!split(10, 4).cuts_whole_quantized_units(&scheme, 2));
        assert!(
            DimSplit {
                dim: 0,
                len: 3,
                members: 2
            }
            .cuts_whole_quantized_units(&scheme, 2),
            "no block spans dim 0"
        );
    }

    #[test]
    fn a_chunk_along_the_packed_axis_holds_whole_words() {
        // Eight 4-bit codes to a u32, blocks of two.
        for packed_dim in [0, 1] {
            let scheme = packed_two_level(packed_dim);
            let packed = DimSplit {
                dim: 1 - packed_dim,
                len: 16,
                members: 2,
            };

            assert!(packed.cuts_whole_quantized_units(&scheme, 2));
            assert!(
                !DimSplit {
                    members: 4,
                    ..packed
                }
                .cuts_whole_quantized_units(&scheme, 2),
                "chunks of 4 codes are half a word"
            );
        }
    }
}
