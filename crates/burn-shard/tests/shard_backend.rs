use burn_backend::{
    Backend, BoolDType, DType, FloatDType, IntDType, Scalar, Shape, Slice, TensorData,
    TensorMetadata,
    ops::{
        ActivationOps, AttentionModuleOptions, ConvOptions, ConvTransposeOptions,
        CoordinateTransformMode, DimSplit, FloatTensorOps, GridSampleOptions, IntTensorOps,
        InterpolateMode, InterpolateOptions, ModuleOps, UnfoldOptions,
    },
    tensor::{FloatTensor, IntTensor},
};
use burn_flex::{Flex, FlexDevice};
use burn_ir::HandleKind;
use burn_shard::{
    ShardBackend, ShardedComputeDevice,
    Sharding::{self, PartialSum, Replicated, ReplicatedSplit, Split},
    Shards,
};
use burn_std::{IndexingUpdateOp, PadMode, future::block_on};

type Shard = ShardBackend;

macro_rules! check_unary {
    ($num_members:expr, $input:expr, |$backend:ident, $a:ident| $body:expr) => {
        check_unary!($num_members, $input, [] |$backend, $a| $body)
    };
    ($num_members:expr, $input:expr, [$($env:ident: $ty:ty),*] |$backend:ident, $a:ident| $body:expr) => {{
        fn op<$backend: Backend>($a: FloatTensor<$backend>, $($env: $ty),*) -> FloatTensor<$backend> {
            $body
        }
        assert_unary_matches(
            $num_members,
            $input,
            |a| op::<Shard>(a, $($env.clone()),*),
            |a| op::<Flex>(a, $($env.clone()),*),
        )
    }};
}

macro_rules! check_binary {
    ($num_members:expr, $lhs:expr, $rhs:expr, |$backend:ident, $a:ident, $b:ident| $body:expr) => {
        check_binary!($num_members, $lhs, $rhs, [] |$backend, $a, $b| $body)
    };
    ($num_members:expr, $lhs:expr, $rhs:expr, [$($env:ident: $ty:ty),*] |$backend:ident, $a:ident, $b:ident| $body:expr) => {{
        fn op<$backend: Backend>(
            $a: FloatTensor<$backend>,
            $b: FloatTensor<$backend>,
            $($env: $ty),*
        ) -> FloatTensor<$backend> {
            $body
        }
        assert_binary_matches(
            $num_members,
            $lhs,
            $rhs,
            |a, b| op::<Shard>(a, b, $($env.clone()),*),
            |a, b| op::<Flex>(a, b, $($env.clone()),*),
        )
    }};
}

#[test]
fn a_sharded_compute_device_lists_its_members_in_order() {
    let device = sharded_compute(3);

    assert_eq!(device.members::<Flex>(), Some(vec![FlexDevice; 3]));
    assert_eq!(device.num_members(), 3);
}

#[test]
fn elementwise_ops_match_one_device_for_every_sharding() {
    for num_members in 1..=4 {
        for rhs in [[4, 6], [1, 6], [4, 1]] {
            let (lhs, rhs) = (data([4, 6], 1), data(rhs, 2));
            check_binary!(num_members, &lhs, &rhs, |B, a, b| B::float_add(a, b));
            check_binary!(num_members, &lhs, &rhs, |B, a, b| B::float_sub(a, b));
            check_binary!(num_members, &lhs, &rhs, |B, a, b| B::float_mul(a, b));
            check_binary!(num_members, &lhs, &rhs, |B, a, b| B::relu_backward(a, b));
            check_binary!(num_members, &lhs, &positive(rhs), |B, a, b| B::float_div(
                a, b
            ));
        }
        let (lhs, rhs) = (data([4, 6], 1), data([4, 6], 2));
        check_binary!(num_members, &lhs, &rhs, |B, a, b| {
            let mask = B::float_greater_elem(b.clone(), Scalar::Float(0.0), BoolDType::Native);
            B::float_mask_where(a, mask, b)
        });
        let input = data([4, 6], 3);
        check_unary!(num_members, &input, |B, a| B::float_neg(a));
        check_unary!(num_members, &input, |B, a| B::float_mul_scalar(
            a,
            Scalar::Float(3.0)
        ));
        check_unary!(num_members, &input, |B, a| B::float_div_scalar(
            a,
            Scalar::Float(3.0)
        ));
        check_unary!(num_members, &input, |B, a| B::float_add_scalar(
            a,
            Scalar::Float(3.0)
        ));
        check_unary!(num_members, &input, |B, a| B::float_clamp(
            a,
            Scalar::Float(-0.5),
            Scalar::Float(0.5)
        ));
        check_unary!(num_members, &input, |B, a| B::float_exp(a));
        check_unary!(num_members, &input, |B, a| B::relu(a));
        check_unary!(num_members, &input, |B, a| B::gelu(a));
        check_unary!(num_members, &input, |B, a| B::sigmoid(a));
        check_unary!(num_members, &input, |B, a| {
            let ones = B::float_ones(a.shape(), &a.device(), FloatDType::F32);
            B::float_add(a, ones)
        });
    }
}

#[test]
fn matmuls_match_one_device_for_every_sharding() {
    for num_members in 1..=4 {
        for (lhs, rhs) in [
            (vec![4, 6], vec![6, 5]),
            (vec![3, 4, 6], vec![3, 6, 5]),
            (vec![3, 4, 6], vec![1, 6, 5]),
        ] {
            let (lhs, rhs) = (data(lhs, 1), data(rhs, 2));
            check_binary!(num_members, &lhs, &rhs, |B, a, b| B::float_matmul(a, b));
        }
    }
}

#[test]
fn reductions_match_one_device_for_every_sharding() {
    for num_members in 1..=4 {
        let input = data([4, 3, 5], 1);
        for dim in 0..3 {
            check_unary!(num_members, &input, [dim: usize] |B, a| B::float_sum_dim(a, dim));
            check_unary!(num_members, &input, [dim: usize] |B, a| B::float_mean_dim(a, dim));
            check_unary!(num_members, &input, [dim: usize] |B, a| B::float_max_dim(a, dim));
        }
        check_unary!(num_members, &input, |B, a| B::float_sum(a));
        check_unary!(num_members, &input, |B, a| B::float_mean(a));
        check_unary!(num_members, &input, |B, a| B::float_max(a));
    }
}

/// Each member's summand is `[[1, 1], [1, 1], [0, 0]]` and the whole `[[2, 2], [2, 2], [0, 0]]`,
/// so dividing or averaging each summand truncates to zero where the whole does not.
#[test]
fn integer_division_and_mean_sum_a_partial_sum_first() {
    let device = sharded_compute(2);
    let int = |values: Vec<i64>, shape: [usize; 2], sharding| {
        made_on_members(&TensorData::new(values, shape), &device, sharding, |data| {
            HandleKind::Int(Flex::int_from_data(data, &FlexDevice))
        })
    };
    let partial = || {
        Shard::int_matmul(
            int(vec![1, 1, 1, 1, 0, 0], [3, 2], Split { dim: 1 }),
            int(vec![1; 4], [2, 2], Split { dim: 0 }),
        )
    };
    assert_eq!(sharding_of(&partial()), PartialSum);

    let divided = Shard::int_div(partial(), int(vec![2; 6], [3, 2], Replicated));
    let divided_by_scalar = Shard::int_div_scalar(partial(), Scalar::Int(2));
    let mean = Shard::int_mean_dim(partial(), 0);

    assert_eq!(read_ints(divided), [1, 1, 1, 1, 0, 0]);
    assert_eq!(read_ints(divided_by_scalar), [1, 1, 1, 1, 0, 0]);
    assert_eq!(read_ints(mean), [1, 1]);
}

#[test]
fn ops_along_a_dim_match_one_device_for_every_sharding() {
    for num_members in 1..=4 {
        let input = data([4, 3, 5], 1);
        for dim in 0..3 {
            check_unary!(num_members, &input, [dim: usize] |B, a| B::softmax(a, dim));
            check_unary!(num_members, &input, [dim: usize] |B, a| B::float_cumsum(a, dim));
            check_unary!(num_members, &input, [dim: usize] |B, a| B::float_topk(a, dim, 2));
            check_unary!(num_members, &input, [dim: usize] |B, a| B::float_repeat_dim(a, dim, 2));
            check_unary!(num_members, &input, [dim: usize] |B, a| {
                let indices = B::int_from_data(TensorData::from([2i64, 0, 2]), &a.device());
                B::float_select(a, dim, indices)
            });
            check_unary!(num_members, &input, [dim: usize] |B, a| {
                let indices = B::int_from_data(TensorData::from([2i64, 0]), &a.device());
                let value = B::float_select(a.clone(), dim, indices.clone());
                B::float_select_assign(a, dim, indices, value, IndexingUpdateOp::Add)
            });
            check_unary!(num_members, &input, [dim: usize] |B, a| {
                let indices = B::int_from_data(indices_along(&a.shape(), dim), &a.device());
                B::float_gather(dim, a, indices)
            });
            check_unary!(num_members, &input, [dim: usize] |B, a| {
                let indices = B::int_from_data(indices_along(&a.shape(), dim), &a.device());
                B::float_scatter(dim, a.clone(), indices, a, IndexingUpdateOp::Add)
            });
            check_unary!(num_members, &input, [dim: usize] |B, a| B::float_unfold(a, dim, 2, 1));
            check_unary!(num_members, &input, [dim: usize] |B, a| {
                let mut padding = [(0, 0); 3];
                padding[dim] = (1, 2);
                B::float_pad(a, &padding, PadMode::Constant(0.5))
            });
            check_unary!(num_members, &input, [dim: usize] |B, a| {
                let (values, indices) = B::float_sort_with_indices(a, dim, true, IntDType::I64);
                B::float_add(values, B::int_into_float(indices, FloatDType::F32))
            });
            check_unary!(num_members, &input, [dim: usize] |B, a| {
                let (values, indices) = B::float_topk_with_indices(a, dim, 2, IntDType::I64);
                B::float_add(values, B::int_into_float(indices, FloatDType::F32))
            });
            check_unary!(num_members, &input, [dim: usize] |B, a| {
                let (values, indices) = B::float_max_dim_with_indices(a, dim, IntDType::I64);
                B::float_add(values, B::int_into_float(indices, FloatDType::F32))
            });
        }
        check_unary!(num_members, &input, |B, a| {
            let indices = B::int_from_data(TensorData::new(vec![3i64, 0], [1, 2, 1]), &a.device());
            B::float_gather_nd(a, indices)
        });
        check_unary!(num_members, &input, |B, a| {
            let indices = B::int_from_data(TensorData::new(vec![3i64, 0], [1, 2, 1]), &a.device());
            let values = B::float_gather_nd(a.clone(), indices.clone());
            B::float_scatter_nd(a, indices, values, IndexingUpdateOp::Add)
        });
        check_binary!(num_members, &input, &data([4, 3, 5], 2), |B, a, b| {
            B::float_cross(a, b, 1)
        });
        let (image, grid) = (data([2, 4, 3, 5], 3), data([2, 3, 4, 2], 4));
        check_binary!(num_members, &image, &grid, |B, a, b| {
            B::float_grid_sample_2d(a, b, GridSampleOptions::default())
        });
    }
}

/// Pools, interpolation and norms read batch and channels independently; gradients take their
/// output's gradient from the forward op on the same input.
#[test]
fn module_ops_match_one_device_for_every_sharding() {
    for num_members in 1..=4 {
        let image = data([4, 4, 5, 6], 1);
        check_unary!(num_members, &image, |B, a| B::avg_pool2d(
            a,
            [2, 2],
            [1, 1],
            [0, 0],
            [1, 1],
            true,
            false
        ));
        check_unary!(num_members, &image, |B, a| {
            let grad = B::avg_pool2d(a.clone(), [2, 2], [1, 1], [0, 0], [1, 1], true, false);
            B::avg_pool2d_backward(a, grad, [2, 2], [1, 1], [0, 0], [1, 1], true, false)
        });
        check_unary!(num_members, &image, |B, a| B::adaptive_avg_pool2d(
            a,
            [2, 3]
        ));
        check_unary!(num_members, &image, |B, a| {
            let grad = B::adaptive_avg_pool2d(a.clone(), [2, 3]);
            B::adaptive_avg_pool2d_backward(a, grad)
        });
        check_unary!(num_members, &image, |B, a| B::max_pool2d(
            a,
            [2, 2],
            [1, 1],
            [0, 0],
            [1, 1],
            false
        ));
        check_unary!(num_members, &image, |B, a| {
            let pooled =
                B::max_pool2d_with_indices(a, [2, 2], [1, 1], [0, 0], [1, 1], false, IntDType::I64);
            B::float_add(
                pooled.output,
                B::int_into_float(pooled.indices, FloatDType::F32),
            )
        });
        check_unary!(num_members, &image, |B, a| {
            let pooled = B::max_pool2d_with_indices(
                a.clone(),
                [2, 2],
                [1, 1],
                [0, 0],
                [1, 1],
                false,
                IntDType::I64,
            );
            B::max_pool2d_with_indices_backward(
                a,
                [2, 2],
                [1, 1],
                [0, 0],
                [1, 1],
                false,
                pooled.output,
                pooled.indices,
            )
            .x_grad
        });
        check_unary!(num_members, &image, |B, a| B::interpolate(
            a,
            [3, 8],
            InterpolateOptions::new(InterpolateMode::Bilinear {
                coordinate_transform: CoordinateTransformMode::HalfPixel,
            })
        ));
        check_unary!(num_members, &image, |B, a| {
            let options = InterpolateOptions::new(InterpolateMode::Bilinear {
                coordinate_transform: CoordinateTransformMode::HalfPixel,
            });
            let grad = B::interpolate(a.clone(), [3, 8], options.clone());
            B::interpolate_backward(a, grad, [3, 8], options)
        });
        check_unary!(num_members, &image, |B, a| B::unfold4d(
            a,
            [2, 2],
            UnfoldOptions::new([1, 1], [0, 0], [1, 1])
        ));
        check_unary!(num_members, &image, |B, a| {
            let device = a.device();
            let gamma = B::float_from_data(data([6], 5), &device);
            let beta = B::float_from_data(data([6], 6), &device);
            B::layer_norm(a, gamma, Some(beta), 1e-5)
        });
        check_unary!(num_members, &image, |B, a| {
            let device = a.device();
            let channel = |seed| B::float_from_data(data([4], seed), &device);
            let variance = B::float_from_data(positive(data([4], 9)), &device);
            B::batch_norm(a, channel(6), channel(7), channel(8), variance, 1e-5)
        });
        check_unary!(num_members, &data([7, 6], 1), |B, a| {
            let indices = TensorData::new(vec![3i64, 0, 6, 3, 1, 2], [2, 3]);
            let indices = B::int_from_data(indices, &a.device());
            B::embedding(a, indices)
        });
        check_unary!(num_members, &data([2, 4, 6], 1), |B, a| {
            let device = a.device();
            let indices = TensorData::new(vec![3i64, 0, 6, 3, 1, 2, 3, 5], [2, 4]);
            let table = B::float_from_data(data([7, 6], 2), &device);
            B::embedding_backward(table, a, B::int_from_data(indices, &device))
        });
    }
}

/// Every sharding of the input and the weight, which also gives the bias, the output's gradient
/// and their shardings.
#[test]
fn convolutions_match_one_device_for_every_sharding() {
    let options = ConvOptions::new([1, 1], [1, 1], [1, 1], 1);
    let transposed = ConvTransposeOptions::new([1, 1], [1, 1], [0, 0], [1, 1], 1);
    for num_members in 1..=4 {
        let (image, weight) = (data([4, 4, 5, 6], 1), data([6, 4, 3, 3], 2));
        check_binary!(num_members, &image, &weight, [options: ConvOptions<2>] |B, x, w| {
            B::conv2d(x, w, None, options)
        });
        check_binary!(num_members, &image, &weight, [options: ConvOptions<2>] |B, x, w| {
            let bias = bias_of::<B>(w.clone());
            B::conv2d(x, w, Some(bias), options)
        });
        check_binary!(num_members, &image, &weight, [options: ConvOptions<2>] |B, x, w| {
            let grad = B::conv2d(x.clone(), w.clone(), None, options.clone());
            B::conv2d_x_backward(x, w, grad, options)
        });
        check_binary!(num_members, &image, &weight, [options: ConvOptions<2>] |B, x, w| {
            let grad = B::conv2d(x.clone(), w.clone(), None, options.clone());
            B::conv2d_weight_backward(x, w, grad, options)
        });
        check_binary!(num_members, &image, &weight, [options: ConvOptions<2>] |B, x, w| {
            let grad = B::conv2d(x.clone(), w.clone(), None, options);
            B::conv2d_bias_backward(x, bias_of::<B>(w), grad)
        });
        check_binary!(num_members, &image, &data([6, 2, 3, 3], 3), |B, x, w| {
            B::conv2d(x, w, None, ConvOptions::new([1, 1], [1, 1], [1, 1], 2))
        });
        check_binary!(
            num_members,
            &data([4, 4, 6], 4),
            &data([6, 4, 3], 5),
            |B, x, w| B::conv1d(x, w, None, ConvOptions::new([1], [1], [1], 1))
        );
        let weight = data([4, 6, 3, 3], 6);
        check_binary!(num_members, &image, &weight, [transposed: ConvTransposeOptions<2>] |B, x, w| {
            B::conv_transpose2d(x, w, None, transposed)
        });
        check_binary!(num_members, &image, &weight, [transposed: ConvTransposeOptions<2>] |B, x, w| {
            let grad = B::conv_transpose2d(x.clone(), w.clone(), None, transposed.clone());
            B::conv_transpose2d_weight_backward(x, w, grad, transposed)
        });
    }
}

#[test]
fn low_precision_convolution_keeps_the_full_channel_sum() {
    let device = sharded_compute(2);
    let options = ConvOptions::new([1; 2], [0; 2], [1; 2], 1);
    for (dtype, channels, weight) in [
        (DType::BF16, vec![256., 1., -256., 0.], 1.0f32),
        (
            DType::F16,
            vec![100., 100., 100., 100., -100., -100., -100., -100.],
            200.,
        ),
    ] {
        let len = channels.len();
        let values = channels.into_iter().flat_map(|v: f32| [v, v]).collect();
        let x = TensorData::new(values, [1, len, 1, 2]).convert_dtype(dtype);
        let w = TensorData::new(vec![weight; len * 2], [2, len, 1, 1]).convert_dtype(dtype);
        let actual = Shard::conv2d(
            float_on_members(&x, &device, Split { dim: 1 }),
            float_on_members(&w, &device, Replicated),
            None,
            options.clone(),
        );
        let expected = Flex::conv2d(
            Flex::float_from_data(x, &FlexDevice),
            Flex::float_from_data(w, &FlexDevice),
            None,
            options.clone(),
        );
        assert_eq!(read::<Shard>(actual), read::<Flex>(expected), "{dtype:?}");
    }
}

#[test]
fn low_precision_embedding_gradient_keeps_the_full_row_sum() {
    let device = sharded_compute(2);
    let indices = TensorData::new(vec![0i64; 4], [2, 2]);
    for (dtype, rows) in [
        (DType::BF16, vec![256., -256., 1., 0.]),
        (DType::F16, vec![40000., -40000., 40000., -40000.]),
    ] {
        let rows = TensorData::new(rows, [2, 2, 1]).convert_dtype(dtype);
        let table = TensorData::new(vec![0f32], [1, 1]).convert_dtype(dtype);
        let actual = Shard::embedding_backward(
            float_on_members(&table, &device, Replicated),
            float_on_members(&rows, &device, Split { dim: 1 }),
            made_on_members(&indices, &device, Split { dim: 1 }, |data| {
                HandleKind::Int(Flex::int_from_data(data, &FlexDevice))
            }),
        );
        let expected = Flex::embedding_backward(
            Flex::float_from_data(table, &FlexDevice),
            Flex::float_from_data(rows, &FlexDevice),
            Flex::int_from_data(indices.clone(), &FlexDevice),
        );
        assert_eq!(read::<Shard>(actual), read::<Flex>(expected), "{dtype:?}");
    }
}

/// Each slice takes dim 0 whole and cuts dim 1, so a split on dim 0 stays and one on dim 1
/// gathers.
#[test]
fn layout_ops_match_one_device_for_every_sharding() {
    let ranges = [0..4, 1..3, 0..5].map(Slice::from);
    for num_members in 1..=4 {
        let input = data([4, 3, 5], 1);
        check_unary!(num_members, &input, |B, a| B::float_swap_dims(a, 0, 2));
        check_unary!(num_members, &input, |B, a| B::float_permute(a, &[2, 0, 1]));
        check_unary!(num_members, &input, |B, a| B::float_flip(a, &[0, 2]));
        check_unary!(num_members, &data([4, 1, 5], 2), |B, a| B::float_expand(
            a,
            Shape::new([2, 4, 3, 5])
        ));
        check_unary!(num_members, &input, [ranges: [Slice; 3]] |B, a| B::float_slice(a, &ranges));
        check_binary!(num_members, &input, &data([4, 2, 5], 3), [ranges: [Slice; 3]] |B, a, b| {
            B::float_slice_assign(a, &ranges, b)
        });
        check_binary!(num_members, &input, &data([4, 2, 5], 4), |B, a, b| {
            B::float_cat(vec![a, b], 1)
        });
    }
}

/// Heads that split unevenly, grouped query heads, and one key and value head shared by all.
#[test]
fn attention_matches_one_device_for_every_sharding() {
    for num_members in 1..=4 {
        for (q_heads, kv_heads) in [(3, 3), (4, 2), (4, 1)] {
            let inputs = AttentionInputs {
                query: data([2, q_heads, 3, 4], 1),
                key: data([2, kv_heads, 5, 4], 2),
                value: data([2, kv_heads, 5, 4], 3),
                mask_and_bias: None,
            };
            inputs.assert_matches(num_members, AttentionModuleOptions::default());
        }
    }
}

/// The mask is split along the heads with the query, and the bias, broadcast over them, is not.
#[test]
fn masked_causal_attention_matches_one_device_for_every_sharding() {
    let mask = (0..2 * 4 * 3 * 5).map(|i| i % 7 == 3).collect::<Vec<_>>();
    let inputs = AttentionInputs {
        query: data([2, 4, 3, 4], 1),
        key: data([2, 2, 5, 4], 2),
        value: data([2, 2, 5, 4], 3),
        mask_and_bias: Some((TensorData::new(mask, [2, 4, 3, 5]), data([2, 1, 3, 5], 4))),
    };
    let options = AttentionModuleOptions {
        is_causal: true,
        ..Default::default()
    };
    for num_members in 1..=4 {
        inputs.assert_matches(num_members, options);
    }
}

#[test]
fn split_tensors_stay_split_where_megatron_keeps_them() {
    let device = sharded_compute(2);
    let x = float_on_members(&data([4, 6], 1), &device, Split { dim: 1 });
    let w = float_on_members(&data([6, 6], 2), &device, Split { dim: 0 });
    let summand = Shard::float_matmul(x.clone(), w);

    assert_eq!(sharding_of(&summand), PartialSum);
    assert_eq!(
        sharding_of(&Shard::float_add(summand.clone(), summand)),
        PartialSum
    );
    assert_eq!(sharding_of(&Shard::float_sum_dim(x.clone(), 1)), PartialSum);
    assert_eq!(sharding_of(&Shard::relu(x.clone())), Split { dim: 1 });
    assert_eq!(sharding_of(&Shard::float_exp(x.clone())), Split { dim: 1 });
    assert_eq!(
        sharding_of(&Shard::float_repeat_dim(x.clone(), 0, 3)),
        Split { dim: 1 }
    );
    // Split indices too: each member must select with all of them.
    let rows = made_on_members(
        &TensorData::new(vec![3i64, 0], [2]),
        &device,
        Split { dim: 0 },
        |data| HandleKind::Int(Flex::int_from_data(data, &FlexDevice)),
    );
    let picked = Shard::float_select(x.clone(), 0, rows);
    assert_eq!(sharding_of(&picked), Split { dim: 1 });
    let whole = Flex::float_from_data(data([4, 6], 1), &FlexDevice);
    let expected = Flex::float_select(
        whole,
        0,
        Flex::int_from_data(TensorData::from([3i64, 0]), &FlexDevice),
    );
    assert_close(read::<Shard>(picked), read::<Flex>(expected), "select");
    assert_eq!(sharding_of(&Shard::softmax(x.clone(), 0)), Split { dim: 1 });
    assert_eq!(
        sharding_of(&Shard::float_flip(x.clone(), &[0])),
        Split { dim: 1 }
    );
    let (values, indices) = Shard::float_sort_with_indices(x.clone(), 0, false, IntDType::I64);
    assert_eq!(
        [sharding_of(&values), sharding_of(&indices)],
        [Split { dim: 1 }; 2]
    );
    // Split indices over a whole input: each member gathers its own columns.
    let columns = made_on_members(
        &indices_along(&Shape::new([4, 6]), 0),
        &device,
        Split { dim: 1 },
        |data| HandleKind::Int(Flex::int_from_data(data, &FlexDevice)),
    );
    let whole = float_on_members(&data([4, 6], 1), &device, Replicated);
    let gathered = Shard::float_gather(0, whole, columns);
    assert_eq!(sharding_of(&gathered), Split { dim: 1 });
    let expected = Flex::float_gather(
        0,
        Flex::float_from_data(data([4, 6], 1), &FlexDevice),
        Flex::int_from_data(indices_along(&Shape::new([4, 6]), 0), &FlexDevice),
    );
    assert_close(read::<Shard>(gathered), read::<Flex>(expected), "gather");
    let tuples = Shard::int_from_data(TensorData::new(vec![3i64, 0], [1, 2, 1]), &device);
    assert_eq!(
        sharding_of(&Shard::float_gather_nd(x, tuples)),
        Split { dim: 2 }
    );
}

#[test]
fn split_tensors_stay_split_through_module_ops() {
    let device = sharded_compute(2);
    let image = float_on_members(&data([4, 4, 5, 6], 1), &device, Split { dim: 1 });
    let pooled = Shard::max_pool2d(image.clone(), [2, 2], [1, 1], [0, 0], [1, 1], false);
    assert_eq!(sharding_of(&pooled), Split { dim: 1 });
    let channel = |seed| float_on_members(&data([4], seed), &device, Replicated);
    let variance = float_on_members(&positive(data([4], 9)), &device, Replicated);
    let normed = Shard::batch_norm(image, channel(6), channel(7), channel(8), variance, 1e-5);
    assert_eq!(sharding_of(&normed), Split { dim: 1 });
    let batch = float_on_members(&data([4, 4, 5, 6], 1), &device, Split { dim: 0 });
    let options = UnfoldOptions::new([1, 1], [0, 0], [1, 1]);
    let unfolded = Shard::unfold4d(batch.clone(), [2, 2], options);
    assert_eq!(sharding_of(&unfolded), Split { dim: 0 });
    let last = |seed| float_on_members(&data([6], seed), &device, Replicated);
    let normed = Shard::layer_norm(batch, last(5), Some(last(6)), 1e-5);
    assert_eq!(sharding_of(&normed), Split { dim: 0 });

    let x = float_on_members(&data([4, 4, 5, 6], 1), &device, Replicated);
    let weight = float_on_members(&data([6, 4, 3, 3], 2), &device, Split { dim: 0 });
    let options = ConvOptions::new([1, 1], [1, 1], [1, 1], 1);
    let columns = Shard::conv2d(x, weight, None, options.clone());
    assert_eq!(sharding_of(&columns), Split { dim: 1 });
    let x = float_on_members(&data([4, 4, 5, 6], 1), &device, Split { dim: 1 });
    let weight = float_on_members(&data([6, 4, 3, 3], 2), &device, Split { dim: 1 });
    assert_eq!(
        sharding_of(&Shard::conv2d(x, weight, None, options)),
        PartialSum
    );

    let indices = TensorData::new(vec![3i64, 0, 6, 3, 1, 2, 3, 5], [2, 4]);
    let split_indices = made_on_members(&indices, &device, Split { dim: 1 }, |data| {
        HandleKind::Int(Flex::int_from_data(data, &FlexDevice))
    });
    let table = float_on_members(&data([7, 6], 2), &device, Replicated);
    let rows = Shard::embedding(table, split_indices);
    assert_eq!(sharding_of(&rows), Split { dim: 1 });
    let expected = Flex::embedding(
        Flex::float_from_data(data([7, 6], 2), &FlexDevice),
        Flex::int_from_data(indices.clone(), &FlexDevice),
    );
    assert_close(read::<Shard>(rows), read::<Flex>(expected), "embedding");
    let split_indices = made_on_members(&indices, &device, Split { dim: 1 }, |data| {
        HandleKind::Int(Flex::int_from_data(data, &FlexDevice))
    });
    let table = float_on_members(&data([7, 6], 2), &device, Replicated);
    let rows = float_on_members(&data([2, 4, 6], 3), &device, Split { dim: 1 });
    assert_eq!(
        sharding_of(&Shard::embedding_backward(table, rows, split_indices)),
        PartialSum
    );
    let columns = float_on_members(&data([7, 6], 2), &device, Split { dim: 1 });
    let whole_indices = Shard::int_from_data(indices, &device);
    assert_eq!(
        sharding_of(&Shard::embedding(columns, whole_indices)),
        Split { dim: 2 }
    );
}

/// A conv weight's per-channel sums, split alike when the weight's output channels are.
fn bias_of<B: Backend>(weight: FloatTensor<B>) -> FloatTensor<B> {
    let num_channels = weight.shape()[0];
    let summed = (1..weight.shape().num_dims()).fold(weight, |sum, dim| B::float_sum_dim(sum, dim));
    B::float_reshape(summed, Shape::new([num_channels]))
}

fn assert_unary_matches(
    num_members: usize,
    input: &TensorData,
    on_shards: impl Fn(FloatTensor<Shard>) -> FloatTensor<Shard>,
    on_flex: impl Fn(FloatTensor<Flex>) -> FloatTensor<Flex>,
) {
    let device = sharded_compute(num_members);
    for sharding in shardings(input.shape(), num_members) {
        let (tensor, value) = sharded(input, &device, sharding);
        let expected = read::<Flex>(on_flex(Flex::float_from_data(value, &FlexDevice)));
        let actual = read::<Shard>(on_shards(tensor));
        assert_close(
            actual,
            expected,
            &format!("{num_members} members, {sharding:?}"),
        );
    }
}

fn assert_binary_matches(
    num_members: usize,
    lhs: &TensorData,
    rhs: &TensorData,
    on_shards: impl Fn(FloatTensor<Shard>, FloatTensor<Shard>) -> FloatTensor<Shard>,
    on_flex: impl Fn(FloatTensor<Flex>, FloatTensor<Flex>) -> FloatTensor<Flex>,
) {
    let device = sharded_compute(num_members);
    for lhs_sharding in shardings(lhs.shape(), num_members) {
        for rhs_sharding in shardings(rhs.shape(), num_members) {
            let (lhs_tensor, lhs_value) = sharded(lhs, &device, lhs_sharding);
            let (rhs_tensor, rhs_value) = sharded(rhs, &device, rhs_sharding);
            let expected = read::<Flex>(on_flex(
                Flex::float_from_data(lhs_value, &FlexDevice),
                Flex::float_from_data(rhs_value, &FlexDevice),
            ));
            let actual = read::<Shard>(on_shards(lhs_tensor, rhs_tensor));
            let case = format!("{num_members} members, {lhs_sharding:?} with {rhs_sharding:?}");
            assert_close(actual, expected, &case);
        }
    }
}

struct AttentionInputs {
    query: TensorData,
    key: TensorData,
    value: TensorData,
    mask_and_bias: Option<(TensorData, TensorData)>,
}

impl AttentionInputs {
    /// For every sharding of the query, and of the key and value together, the mask and bias
    /// replicated.
    fn assert_matches(&self, num_members: usize, options: AttentionModuleOptions) {
        let device = sharded_compute(num_members);
        let expected = read::<Flex>(
            self.attention::<Flex>(
                [&self.query, &self.key, &self.value]
                    .map(|data| Flex::float_from_data(data.clone(), &FlexDevice)),
                &FlexDevice,
                options,
            ),
        );
        for query_sharding in shardings(self.query.shape(), num_members) {
            for kv_sharding in shardings(self.key.shape(), num_members) {
                let (query, query_value) = sharded(&self.query, &device, query_sharding);
                let (key, key_value) = sharded(&self.key, &device, kv_sharding);
                let (value, value_value) = sharded(&self.value, &device, kv_sharding);
                let case = format!(
                    "{num_members} members, query {query_sharding:?}, key and value {kv_sharding:?}"
                );
                // A partial sum stands for a contraction's product, which changes the expected
                // value: those cases are checked against one device run on that product.
                let expected = match (query_sharding, kv_sharding) {
                    (PartialSum, _) | (_, PartialSum) => read::<Flex>(
                        self.attention::<Flex>(
                            [query_value, key_value, value_value]
                                .map(|data| Flex::float_from_data(data, &FlexDevice)),
                            &FlexDevice,
                            options,
                        ),
                    ),
                    _ => expected.clone(),
                };
                let actual =
                    read::<Shard>(self.attention::<Shard>([query, key, value], &device, options));
                assert_close(actual, expected, &case);
            }
        }
    }

    fn attention<B: Backend>(
        &self,
        [query, key, value]: [FloatTensor<B>; 3],
        device: &B::Device,
        options: AttentionModuleOptions,
    ) -> FloatTensor<B> {
        let (mask, bias) = match &self.mask_and_bias {
            Some((mask, bias)) => (
                Some(B::bool_from_data(mask.clone(), device)),
                Some(B::float_from_data(bias.clone(), device)),
            ),
            None => (None, None),
        };
        B::attention(query, key, value, mask, bias, None, options)
    }
}

/// `data` with the sharding, and the value one device gives it: a partial sum is built as the
/// contraction `data @ weights` with both split, so it holds the product instead.
fn sharded(
    data: &TensorData,
    device: &ShardedComputeDevice,
    sharding: Sharding,
) -> (FloatTensor<Shard>, TensorData) {
    if sharding != PartialSum {
        return (float_on_members(data, device, sharding), data.clone());
    }
    let num_dims = data.shape().num_dims();
    let weights = contraction_weights(data.shape());
    let partial = Shard::float_matmul(
        float_on_members(data, device, Split { dim: num_dims - 1 }),
        float_on_members(&weights, device, Split { dim: num_dims - 2 }),
    );
    assert_eq!(sharding_of(&partial), PartialSum);
    (partial, product_on_one_device(data, &weights))
}

/// Dense, so every member holds a summand of every element and a rule that wrongly keeps a value
/// partial, or a slice standing in for a reduce-scatter, comes out wrong. Positive, so a partial
/// sum of positive values stays away from zero and a division by one is bounded.
fn contraction_weights(shape: &Shape) -> TensorData {
    let num_dims = shape.num_dims();
    let len = shape[num_dims - 1];
    let mut weights_shape = vec![1; num_dims - 2];
    weights_shape.extend([len, len]);
    positive(data(weights_shape, 4))
}

fn product_on_one_device(data: &TensorData, weights: &TensorData) -> TensorData {
    read::<Flex>(Flex::float_matmul(
        Flex::float_from_data(data.clone(), &FlexDevice),
        Flex::float_from_data(weights.clone(), &FlexDevice),
    ))
}

/// A partial sum needs a last dim to contract, at least as long as the sharded compute device.
fn shardings(shape: &Shape, num_members: usize) -> Vec<Sharding> {
    let num_dims = shape.num_dims();
    let mut shardings = vec![Replicated];
    if num_dims >= 2 && shape[num_dims - 1] >= num_members {
        shardings.push(PartialSum);
    }
    shardings.extend(
        (0..num_dims)
            .filter(|dim| shape[*dim] >= num_members)
            .map(|dim| Split { dim }),
    );
    shardings
}

fn sharded_compute(num_members: usize) -> ShardedComputeDevice {
    ShardedComputeDevice::new::<Flex>(&vec![FlexDevice; num_members])
        .expect("Flex devices form a sharded compute device")
}

/// `data` replicated or split over `device`, each member's shard made on it.
fn float_on_members(
    data: &TensorData,
    device: &ShardedComputeDevice,
    sharding: Sharding,
) -> FloatTensor<Shard> {
    made_on_members(data, device, sharding, |data| {
        HandleKind::Float(Flex::float_from_data(data, &FlexDevice))
    })
}

/// `data` replicated or split over `device`, each member's shard uploaded by `upload`. A float
/// and an int tensor of the sharded compute device are one type.
fn made_on_members(
    data: &TensorData,
    device: &ShardedComputeDevice,
    sharding: Sharding,
    upload: impl Fn(TensorData) -> HandleKind<Flex>,
) -> FloatTensor<Shard> {
    let num_members = device.num_members();
    let chunks: Vec<TensorData> = match sharding {
        Split { dim } => DimSplit {
            dim,
            len: data.shape()[dim],
            members: num_members,
        }
        .data_chunks(data)
        .collect(),
        Replicated => vec![data.clone(); num_members],
        ReplicatedSplit { .. } => unreachable!("The tests make a replicated split as a tensor"),
        PartialSum => unreachable!("The tests make a partial sum with a contraction"),
    };
    device
        .join_shards::<Flex>(Shards {
            shards: chunks.into_iter().map(upload).collect(),
            sharding,
        })
        .expect("The test's shards make up one tensor")
}

fn sharding_of(tensor: &FloatTensor<Shard>) -> Sharding {
    tensor.client.sharding(tensor)
}

fn data<S: Into<Shape>>(shape: S, seed: usize) -> TensorData {
    let shape = shape.into();
    let values: Vec<f32> = (0..shape.num_elements())
        .map(|i| ((i * 7 + seed * 13) as f32 * 0.37).sin())
        .collect();
    TensorData::new(values, shape)
}

/// Indices of the shape that point along `dim` in another order than its own.
fn indices_along(shape: &Shape, dim: usize) -> TensorData {
    let len = shape[dim];
    let indices: Vec<i64> = (0..shape.num_elements())
        .map(|i| ((i * 7 + 1) % len) as i64)
        .collect();
    TensorData::new(indices, shape.clone())
}

fn positive(data: TensorData) -> TensorData {
    let values: Vec<f32> = data.iter::<f32>().map(|value| value.abs() + 1.0).collect();
    TensorData::new(values, data.shape().clone())
}

fn read_ints(tensor: IntTensor<Shard>) -> Vec<i64> {
    block_on(Shard::int_into_data(tensor))
        .expect("The tensor can be read")
        .iter::<i64>()
        .collect()
}

fn read<B: Backend>(tensor: FloatTensor<B>) -> TensorData {
    block_on(B::float_into_data(tensor)).expect("The tensor can be read")
}

fn assert_close(actual: TensorData, expected: TensorData, case: &str) {
    assert_eq!(actual.shape(), expected.shape(), "{case}");
    for (actual, expected) in actual.iter::<f32>().zip(expected.iter::<f32>()) {
        let bound = 1e-5 + 1e-4 * expected.abs();
        assert!(
            (actual - expected).abs() <= bound,
            "{case}: {actual} against {expected}"
        );
    }
}
