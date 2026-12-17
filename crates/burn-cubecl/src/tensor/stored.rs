//! A tensor as cubek's tile-DSL routines read it: its values bound as they are, or, quantized,
//! under its scales.

use super::CubeTensor;
use burn_backend::DType;
use burn_backend::cubecl::dtype_to_tile_storage_type;
use cubecl::tile::{Dimension, launch::Decline};
use cubek::matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek::std::Hardware;

impl CubeTensor {
    /// This tensor bound as its values, at the element they are stored in (`f32` for `Flex32`).
    pub fn plain(self) -> PlainTensor {
        let elem = dtype_to_tile_storage_type(self.dtype);
        PlainTensor::new(self.stored_binding(), elem)
    }

    /// This tensor, one matrix over `dimensions` in the order its shape states them, as it is
    /// stored: plain, or, quantized, under its scales ([`StoredTensor::of_quantized`]).
    ///
    /// # Errors
    ///
    /// For a quantized tensor, what [`StoredTensor::of_quantized`] declines.
    pub fn stored(self, dimensions: [Dimension; 2]) -> Result<StoredTensor, Decline> {
        let DType::QFloat(scheme) = self.dtype else {
            return Ok(StoredTensor::plain(self.plain()));
        };
        let block_scales = self
            .scales()
            .expect("a quantized tensor holds its scales")
            .plain();
        let coarser = self.coarser().map(CubeTensor::plain);
        let client = self.client.clone();
        StoredTensor::of_quantized(
            &client,
            &Hardware::from_client(&client),
            self.stored_binding(),
            scheme,
            block_scales,
            coarser,
            dimensions,
        )
    }
}

// Quantizes on a device: the Linux runners have no GPU for the test runtime's wgpu.
#[cfg(all(test, any(feature = "cuda", feature = "vulkan", feature = "metal")))]
mod tests {
    use burn_backend::{
        DType, TensorData,
        cubecl::dtype_to_storage_type,
        ops::QTensorOps,
        quantization::{BlockScale, QuantScheme, QuantValue, ScaleDtype},
    };
    use burn_std::FloatDType;
    use cubecl::quant::scheme::QuantStore;
    use cubek::matmul::kernels::tensor::{PlainTensor, StoredRead};
    use cubek::std::matmul_dimensions::{K, N};

    use crate::{
        CubeBackend, CubeDevice,
        ops::{from_data, swap_dims},
        tensor::CubeTensor,
    };

    /// A tied embedding read as the vocabulary head: `[n, k]` packed along `k`, transposed to
    /// `[k, n]`, its words now running along the view's first axis. The matmul reads it as stored,
    /// as it reads the projections; refused, it would dequantize the whole head on every call.
    #[test]
    fn a_transposed_packed_matrix_is_read_as_stored() {
        let device = CubeDevice::default();
        let (n, k) = (96, 64);
        let values: Vec<f32> = (0..n * k).map(|i| (i % 29) as f32 / 29. - 0.5).collect();
        let embedding: CubeTensor = from_data(TensorData::new(values, [n, k]), &device);
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([
                BlockScale::per_block([16], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ])
            .with_store(QuantStore::PackedU32(0));
        let head = swap_dims(CubeBackend::quantize_dynamic(embedding, &scheme), 0, 1);

        let stored = head.stored([K, N]);
        assert!(
            matches!(
                stored.as_ref().map(|stored| stored.read()),
                Ok(StoredRead::Blocks(_))
            ),
            "a transposed packed matrix is read packed, got {stored:?}"
        );
    }

    // A runtime may offer bf16 matrix instructions without bf16 arithmetic and storage.
    fn activation_dtype(device: &CubeDevice) -> FloatDType {
        let client = device.client();
        [FloatDType::BF16, FloatDType::F16]
            .into_iter()
            .find(|&dtype| PlainTensor::elem_runs_on(&client, dtype_to_storage_type(dtype.into())))
            .unwrap_or(FloatDType::F32)
    }

    /// An NVFP4 projection laid in tile order is read packed as it is stored, and multiplies as
    /// the same weight in rows does. Runs where the device stores a tile for the weight.
    #[test]
    fn a_packed_matrix_in_tile_order_is_read_as_stored() {
        use burn_backend::{TensorPrimitive, ops::FloatTensorOps};
        use cubek::matmul::tiled::storage::{StoredValues, stored_tile};
        use cubek::microkernel::matmul::MatmulOperand;
        use cubek::std::Hardware;

        let device = CubeDevice::default();
        // Whole tiles of every tile a device stores NVFP4 in: 128 × 8 on a Blackwell.
        let (m, n, k) = (24, 64, 256);
        let values: Vec<f32> = (0..n * k).map(|i| (i % 29) as f32 / 29. - 0.5).collect();
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([
                BlockScale::per_block([16], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ])
            .with_store(QuantStore::PackedU32(0));
        // As a checkpoint holds a projection, `[n, k]` packed along `k`, served as `[k, n]`.
        let weight = from_data(TensorData::new(values, [n, k]), &device);
        let rows = swap_dims(CubeBackend::quantize_dynamic(weight, &scheme), 0, 1);
        let hw = Hardware::from_client(&rows.client);
        let DType::QFloat(served) = rows.dtype else {
            unreachable!("a quantized weight")
        };
        let dtype = activation_dtype(&device);
        let activation = dtype_to_storage_type(dtype.into());
        let Some(tile) = stored_tile(
            &hw,
            MatmulOperand::Rhs,
            StoredValues::Packed(served),
            activation,
        ) else {
            return;
        };
        let [tile_k, tile_n] = MatmulOperand::Rhs
            .dimensions()
            .map(|dimension| tile.extent(dimension));
        let tiled = tile_order::laid(rows.clone(), (tile_k, tile_n));

        let stored = tiled.clone().stored([K, N]);
        assert!(
            matches!(
                stored.as_ref().map(|stored| stored.read()),
                Ok(StoredRead::Blocks(_))
            ),
            "a packed matrix in tile order is read packed, got {stored:?}"
        );

        let input: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 / 13. - 0.5).collect();
        let input =
            CubeBackend::float_cast(from_data(TensorData::new(input, [m, k]), &device), dtype);
        let product = |weight: CubeTensor| {
            let out = CubeBackend::q_matmul(
                TensorPrimitive::Float(input.clone()),
                TensorPrimitive::QFloat(weight),
                dtype.into(),
            );
            let TensorPrimitive::Float(out) = out else {
                unreachable!("a product against a float input is float")
            };
            burn_std::future::block_on(CubeBackend::float_into_data(out))
                .expect("the product reads back")
                .convert::<f32>()
        };
        product(tiled).assert_approx_eq::<f32>(
            &product(rows),
            burn_std::Tolerance::relative(1e-2).set_absolute(1e-2),
        );
    }

    /// A packed key describes the problem its tensors state, so a packed candidate is placed by
    /// the launch it would run: the same NVFP4 weight in rows and in tile order, its strips
    /// staggered, against a supported float activation.
    #[test]
    fn a_packed_key_states_the_problem_its_tensors_do() {
        use burn_backend::ops::FloatTensorOps;
        use cubek::matmul::kernels::{
            MatmulKey, MatmulReading, MatmulTensors, OperandLayout, OperandMetadata,
        };
        use cubek::matmul::tiled::storage::{StoredValues, stored_tile};
        use cubek::microkernel::matmul::{MatmulDestination, MatmulOperand};
        use cubek::std::Hardware;
        use cubek::std::matmul_dimensions::M;

        let device = CubeDevice::default();
        // A power of two of rows, which a key keys as they are.
        let (m, n, k) = (32, 64, 256);
        let values: Vec<f32> = (0..n * k).map(|i| (i % 29) as f32 / 29. - 0.5).collect();
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([
                BlockScale::per_block([16], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ])
            .with_store(QuantStore::PackedU32(0));
        let weight = from_data(TensorData::new(values, [n, k]), &device);
        let rows = swap_dims(CubeBackend::quantize_dynamic(weight, &scheme), 0, 1);
        let hw = Hardware::from_client(&rows.client);
        let DType::QFloat(served) = rows.dtype else {
            unreachable!("a quantized weight")
        };
        let dtype = activation_dtype(&device);
        let activation = dtype_to_storage_type(dtype.into());
        let input: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 / 13. - 0.5).collect();
        let input =
            CubeBackend::float_cast(from_data(TensorData::new(input, [m, k]), &device), dtype);
        let mut weights = vec![rows.clone()];
        let tile = stored_tile(
            &hw,
            MatmulOperand::Rhs,
            StoredValues::Packed(served),
            activation,
        );
        // The device's own tile where it stores one, and one whole words of block scales deep,
        // whose strips the writer staggers: the order's tile, words and strips all reach the key.
        if let Some(tile) = tile {
            let [tile_k, tile_n] = MatmulOperand::Rhs
                .dimensions()
                .map(|dimension| tile.extent(dimension));
            weights.push(tile_order::laid(rows.clone(), (tile_k, tile_n)));
        }
        weights.push(tile_order::laid(rows, (64, 8)));

        for weight in weights {
            let lhs = input.clone().stored([M, K]).expect("a float activation");
            let rhs = weight
                .clone()
                .stored([K, N])
                .expect("the weight is read packed");
            let key = MatmulKey::from_metadata(
                activation,
                OperandMetadata {
                    meta: &input.meta,
                    kind: lhs.kind(),
                    elem: lhs.logical_elem(),
                    start_bytes: lhs.values().start_bytes(),
                },
                OperandMetadata {
                    meta: &weight.meta,
                    kind: rhs.kind(),
                    elem: rhs.logical_elem(),
                    start_bytes: rhs.values().start_bytes(),
                },
                OperandLayout::Along(N),
                None,
                0,
                MatmulDestination::Buffer,
                MatmulReading::AsStored,
                false,
                None,
            );
            let stated = MatmulTensors::written_in(&input.client, lhs, rhs, activation)
                .expect("a product of a float and a packed input")
                .problem();
            assert_eq!(key.to_problem(&hw), Some(stated), "{key:?}");
        }
    }

    /// The tile-order writer a load runs for a kernel that reads tile order, as a test lays a
    /// weight out: Burn writes no tile order of its own.
    mod tile_order {
        use burn_backend::cubecl::dtype_to_storage_type;
        use burn_backend::{DType, quantization::QParamTensor};
        use burn_std::{
            Metadata, Shape,
            quantization::{QParams, inner_level},
        };
        use cubecl::server::Handle;
        use cubecl::tile::kind::Field;
        use cubek::matmul::tiled::storage;
        use cubek::std::Hardware;
        use cubek::std::layout::tile_order::{self, TileOrder};
        use cubek::std::matmul_dimensions::N;

        use crate::{kernel::into_contiguous, tensor::CubeTensor};

        /// `weight`, a `[k, n]` matrix packed down `k` of an `[n, k]` buffer, in tile order in
        /// `tile`, `(k, n)`: its values relaid out in the order the device's readers take, its
        /// scales in tiles of their own where that order keeps them so, gathered with its
        /// per-tensor scale into one allocation, its metadata stating the values over `[k, n]`.
        pub fn laid(weight: CubeTensor, tile: (usize, usize)) -> CubeTensor {
            let DType::QFloat(scheme) = weight.dtype else {
                panic!("tile order stores a packed weight")
            };
            let hw = Hardware::from_client(&weight.client);
            let [k, n] = [weight.meta.shape()[0], weight.meta.shape()[1]];
            let order = storage::tile_order_on(&hw, &scheme, tile, (k, n))
                .expect("tile order stores the weight");
            let word = dtype_to_storage_type(DType::U32);
            let words_per_load = hw.load_values(word);
            let per_word = scheme.num_quants();
            let row_step = weight.meta.strides()[1];
            let (client, device) = (weight.client.clone(), weight.device.clone());
            let relayout = |source: CubeTensor, axes: &[_], field, storage| {
                storage::tile(
                    &client,
                    source.stored_binding(),
                    axes,
                    word,
                    Some(field),
                    storage,
                )
                .expect("the weight closes whole tiles")
            };

            let blocks = k / order.block();
            let values = CubeTensor::new(
                client.clone(),
                weight.handle.clone(),
                Metadata::new(
                    Shape::new([n, blocks, order.block()]),
                    vec![row_step * per_word, order.block(), 1],
                ),
                device.clone(),
                DType::U32,
            );
            let values = relayout(
                values,
                &tile_order::values_dimensions(N),
                Field::from(scheme.value),
                order.values_storage(N, words_per_load),
            );
            let scales = weight.scales().expect("a packed weight has block scales");
            let [scale_rows, scale_columns] = [scales.meta.shape()[0], scales.meta.shape()[1]];
            let [row_step, column_step] = [scales.meta.strides()[0], scales.meta.strides()[1]];
            let scales = into_contiguous(CubeTensor {
                meta: Box::new(Metadata::new(
                    [scale_columns, scale_rows],
                    [column_step, row_step],
                )),
                ..scales
            });
            let rows_a_read = order.rows_a_load(N, words_per_load);
            let word_bytes = DType::U32.size();
            let (scales, scales_metadata, scales_bytes) = match order.scales_storage(N, rows_a_read)
            {
                Some(storage) => {
                    let tiled = relayout(
                        CubeTensor::new(
                            client.clone(),
                            scales.handle,
                            Metadata::new(Shape::new([n, blocks]), vec![blocks, 1]),
                            device.clone(),
                            DType::U32,
                        ),
                        &tile_order::scales_dimensions(N),
                        Field::of_scale(inner_level(&scheme).dtype),
                        storage,
                    );
                    let bytes =
                        words_spanned(&tiled.metadata, TileOrder::SCALES_PER_WORD) * word_bytes;
                    (
                        tiled.handle,
                        tile_order::matrix_scales(&tiled.metadata),
                        bytes,
                    )
                }
                None => (
                    scales.handle,
                    Metadata::new(Shape::new([blocks, n]), vec![1, blocks]),
                    blocks * n,
                ),
            };
            let global = weight.coarser();

            let align = |bytes: usize| {
                bytes.next_multiple_of(client.properties().memory.alignment as usize)
            };
            let values_bytes = words_spanned(&values.metadata, per_word) * word_bytes;
            let scales_at = align(values_bytes);
            let global_at = align(scales_at + scales_bytes);
            let total = match global {
                Some(_) => global_at + DType::F32.size(),
                None => scales_at + scales_bytes,
            };
            let buffer = client.empty(total);
            let place = |from: Handle, at: usize, bytes: usize| {
                let words = |handle| {
                    let shape = Shape::new([bytes / word_bytes]);
                    CubeTensor::new_contiguous(
                        client.clone(),
                        device.clone(),
                        shape,
                        handle,
                        DType::U32,
                    )
                    .stored_binding()
                };
                let mut to = buffer.clone();
                to.offset_start = Some(at as u64);
                to.offset_end = Some((total - at - bytes) as u64);
                cubecl::std::tensor::copy_into(&client, words(from), words(to), word);
            };
            place(values.handle, 0, values_bytes);
            place(scales, scales_at, scales_bytes);
            if let Some(global) = &global {
                place(global.handle.clone(), global_at, DType::F32.size());
            }

            let mut stored = CubeTensor::new(
                client,
                buffer,
                tile_order::matrix_values(&values.metadata),
                device,
                weight.dtype,
            );
            stored.qparams = Some(QParams {
                scales: QParamTensor {
                    offset_start: scales_at,
                    offset_end: total - scales_at - scales_bytes,
                    metadata: scales_metadata,
                    dtype: DType::U8,
                },
                coarser: global.map(|_| QParamTensor {
                    offset_start: global_at,
                    offset_end: 0,
                    metadata: Metadata::new(Shape::new([1]), vec![1]),
                    dtype: DType::F32,
                }),
            });
            stored
        }

        /// The `u32` words a buffer stated as `metadata` spans, `per_word` of its elements to a
        /// word, the padding between its strips included.
        fn words_spanned(metadata: &Metadata, per_word: usize) -> usize {
            let dims: Vec<(usize, usize)> = metadata
                .shape()
                .iter()
                .zip(metadata.strides().iter())
                .map(|(&extent, &stride)| (extent, stride))
                .collect();
            match cubecl::tile::Geometry::new(&dims).span() {
                0 => 0,
                elements => (elements - 1) / per_word + 1,
            }
        }
    }
}
