use burn_tensor::{
    Bool, Device, Distribution, FloatDType, Int, Sharding,
    Sharding::{PartialSum, Replicated, ReplicatedSplit, Split},
    Shards, ShardsError, Tensor, TensorData, Tolerance, Transaction, activation,
    kind::Autodiff,
    module,
    quantization::{BlockScale, BlockSize, QuantScheme, QuantValue, ScaleDtype},
    s,
    shard::{DimSplit, ShardError},
};

use std::sync::{Mutex, PoisonError};

// All random tests share the backend RNG, including those that do not seed it.
static RNG: Mutex<()> = Mutex::new(());

#[test]
fn transaction_reads_mixed_sharded_tensors_in_registration_order() {
    let device = sharded_compute(2);
    let members = device.shard_members().unwrap();
    let split_data = values([4, 6], 1);
    let split_float = sharded::<2>(split_data.clone(), &device, Split { dim: 1 });
    let int_data = TensorData::from([[3i32, 7]]);
    let replicated_int = Tensor::<2, Int>::from_data(int_data, &device);
    let bool_data = TensorData::from([true, false, true]);
    let replicated_bool = Tensor::<1, Bool>::from_data(bool_data, &device);
    let partial = Tensor::<1>::from_shards(
        Shards {
            shards: vec![
                Tensor::from_data([-3.0f32, 4.0], &members[0]),
                Tensor::from_data([1.0f32, 2.5], &members[1]),
            ],
            sharding: PartialSum,
        },
        &device,
    )
    .unwrap();

    let results = burn_std::future::block_on(
        Transaction::default()
            .register(split_float)
            .register(replicated_int)
            .register(replicated_bool)
            .register(partial)
            .execute_async(),
    )
    .unwrap();

    assert_eq!(results.len(), 4);
    results[0].assert_approx_eq::<f32>(&split_data, tolerance());
    assert_eq!(results[1].iter::<i32>().collect::<Vec<_>>(), [3, 7]);
    assert_eq!(
        results[2].iter::<bool>().collect::<Vec<_>>(),
        [true, false, true]
    );
    results[3].assert_approx_eq::<f32>(&TensorData::from([-2.0f32, 6.5]), tolerance());
}

#[test]
fn megatron_mlp_on_a_sharded_compute_device_matches_one_device() {
    check_megatron_mlp([4, 6]);
}

#[test]
fn batched_megatron_mlp_keeps_its_hidden_split_through_the_reshapes_of_linear() {
    check_megatron_mlp([2, 4, 6]);
}

#[test]
fn silu_keeps_a_split() {
    let data = values([4, 6], 1);
    let expected =
        activation::silu(Tensor::<2>::from_data(data.clone(), &Device::flex())).into_data();

    let split = activation::silu(sharded::<2>(data, &sharded_compute(2), Split { dim: 1 }));

    assert_eq!(split.sharding(), Some(Split { dim: 1 }));
    split
        .into_data()
        .assert_approx_eq::<f32>(&expected, tolerance());
}

#[test]
fn strict_gathers_report_the_refused_cumsum_on_read() {
    let device = Device::shard_options(&[Device::flex(), Device::flex()])
        .with_strict_gathers()
        .init()
        .unwrap();
    let x = sharded::<2>(values([4, 6], 1), &device, Split { dim: 0 });

    let error = x.cumsum(0).try_into_data().unwrap_err().to_string();
    assert!(error.contains("NumericFloat::CumSum"), "{error}");
    assert!(error.contains("strict gathers"), "{error}");
}

#[test]
fn strict_gathers_still_reduce_a_partial_sum() {
    let members = [Device::flex(), Device::flex()];
    let device = Device::shard_options(&members)
        .with_strict_gathers()
        .init()
        .unwrap();
    let partial = Tensor::<1>::from_shards(
        Shards {
            shards: vec![
                Tensor::from_data([-3.0f32], &members[0]),
                Tensor::from_data([1.0f32], &members[1]),
            ],
            sharding: PartialSum,
        },
        &device,
    )
    .unwrap();

    partial
        .abs()
        .into_data()
        .assert_eq(&TensorData::from([2.0f32]), true);
}

#[test]
fn one_member_has_no_inter_member_reshardings() {
    let device = sharded_compute(1);
    let x = sharded::<2>(values([4, 6], 1), &device, Split { dim: 0 });
    let _ = x.cumsum(0).into_data();

    let tallies = device.as_dispatch().shard_reshardings().unwrap();
    assert!(tallies.is_empty(), "{tallies:?}");
}

#[test]
fn a_cumsum_along_the_split_dim_is_tallied_as_a_gather() {
    let device = sharded_compute(2);
    let x = sharded::<2>(values([4, 6], 1), &device, Split { dim: 0 });

    let _ = x.cumsum(0).into_data();

    let tallies = device
        .as_dispatch()
        .shard_reshardings()
        .expect("A sharded compute device");
    let gathers: Vec<_> = tallies
        .iter()
        .map(|tally| (tally.operation.as_str(), tally.from, tally.to, tally.count))
        .collect();
    assert_eq!(
        gathers,
        [("NumericFloat::CumSum", Split { dim: 0 }, Replicated, 1)]
    );
}

#[test]
fn heads_split_out_of_a_split_hidden_dim_stay_split() {
    let data = values([2, 3, 12], 1);
    let expected = Tensor::<3>::from_data(data.clone(), &Device::flex())
        .reshape([2, 3, 4, 3])
        .into_data();
    for num_members in [2, 4] {
        let heads = sharded::<3>(
            data.clone(),
            &sharded_compute(num_members),
            Split { dim: 2 },
        )
        .reshape([2, 3, 4, 3]);

        assert_eq!(
            heads.sharding(),
            Some(Split { dim: 2 }),
            "{num_members} members"
        );
        heads
            .into_data()
            .assert_approx_eq::<f32>(&expected, tolerance());
    }
}

#[test]
fn rotated_heads_stay_split() {
    let (x, angles) = (values([2, 3, 4, 8], 1), values([3, 8], 2));
    let expected = rotate(
        Tensor::from_data(x.clone(), &Device::flex()),
        angles.clone(),
    )
    .into_data();
    for num_members in [2, 4] {
        let rotated = rotate(
            sharded(x.clone(), &sharded_compute(num_members), Split { dim: 2 }),
            angles.clone(),
        );

        assert_eq!(
            rotated.sharding(),
            Some(Split { dim: 1 }),
            "{num_members} members"
        );
        rotated
            .into_data()
            .assert_approx_eq::<f32>(&expected, tolerance());
    }
}

/// Rotary position embedding as a tensor-op formulation writes it: heads moved outward, then each
/// head's halves rotated into a zero buffer.
fn rotate(x: Tensor<4>, angles: TensorData) -> Tensor<4> {
    let heads = x.swap_dims(1, 2);
    let half = heads.dims()[3] / 2;
    let (lower, upper) = (
        heads.clone().narrow(3, 0, half),
        heads.clone().narrow(3, half, half),
    );
    let rotated = heads
        .zeros_like()
        .slice_assign(s![.., .., .., 0..half], upper.neg())
        .slice_assign(s![.., .., .., half..2 * half], lower);
    let angles = Tensor::<2>::from_data(angles, &heads.device()).unsqueeze::<4>();
    heads * angles.clone().cos() + rotated * angles.sin()
}

#[test]
fn attention_split_on_the_heads_stays_split() {
    let (query, key, value) = (
        values([2, 4, 3, 4], 1),
        values([2, 2, 5, 4], 2),
        values([2, 2, 5, 4], 3),
    );
    let flex = Device::flex();
    let expected = module::attention(
        Tensor::from_data(query.clone(), &flex),
        Tensor::from_data(key.clone(), &flex),
        Tensor::from_data(value.clone(), &flex),
        None,
        None,
        None,
        Default::default(),
    )
    .into_data();

    let device = sharded_compute(2);
    let heads = Split { dim: 1 };
    let context = module::attention(
        sharded::<4>(query, &device, heads),
        sharded(key, &device, heads),
        sharded(value, &device, heads),
        None,
        None,
        None,
        Default::default(),
    );

    assert_eq!(context.sharding(), Some(heads));
    context
        .into_data()
        .assert_approx_eq::<f32>(&expected, tolerance());
}

/// Qwen-Next's layout over four members: a quarter of the query heads on each, and each of the
/// two key and value heads shared by a pair.
#[test]
fn query_heads_split_over_four_attend_the_key_head_their_pair_shares() {
    let (query, key, value) = (
        values([1, 8, 3, 4], 1),
        values([1, 2, 5, 4], 2),
        values([1, 2, 5, 4], 3),
    );
    let flex = Device::flex();
    let expected = module::attention(
        Tensor::from_data(query.clone(), &flex),
        Tensor::from_data(key.clone(), &flex),
        Tensor::from_data(value.clone(), &flex),
        None,
        None,
        None,
        Default::default(),
    )
    .into_data();

    let device = sharded_compute(4);
    let (heads, pairs) = (Split { dim: 1 }, ReplicatedSplit { dim: 1, groups: 2 });
    let key = sharded::<4>(key, &device, pairs);
    let value = sharded::<4>(value, &device, pairs);
    let context = module::attention(
        sharded::<4>(query, &device, heads),
        key.clone(),
        value,
        None,
        None,
        None,
        Default::default(),
    );

    assert_eq!(context.sharding(), Some(heads));
    assert_eq!(key.sharding(), Some(pairs));
    context
        .into_data()
        .assert_approx_eq::<f32>(&expected, tolerance());
}

/// A key projection shared by pairs keeps its split through the projection and the reshape to
/// heads, and reads back whole.
#[test]
fn a_key_projection_shared_by_pairs_reaches_its_heads_without_gathering() {
    let (x, weight) = (values([3, 8], 4), values([8, 16], 5));
    let expected = Tensor::<2>::from_data(x.clone(), &Device::flex())
        .matmul(Tensor::from_data(weight.clone(), &Device::flex()))
        .reshape([3, 2, 8])
        .into_data();

    let device = sharded_compute(4);
    let pairs = ReplicatedSplit { dim: 1, groups: 2 };
    let heads = sharded::<2>(x, &device, Replicated)
        .matmul(sharded(weight, &device, pairs))
        .reshape([3, 2, 8]);

    assert_eq!(heads.sharding(), Some(pairs));
    heads
        .into_data()
        .assert_approx_eq::<f32>(&expected, tolerance());
}

#[test]
fn attention_over_a_cache_split_on_the_heads_stays_split() {
    // Each sequence attends a different prefix of the cache, which is filled past the shortest.
    let lengths = TensorData::new(vec![5i64, 3], [2]);
    check_cached_attention_on_the_heads(
        values([2, 2, 6, 4], 2),
        values([2, 2, 6, 4], 3),
        lengths,
        None,
    );
}

#[test]
fn attention_over_a_paged_cache_split_on_the_heads_stays_split() {
    // Interleaved pages, so a member that reads another sequence's page is caught.
    let lengths = TensorData::new(vec![5i64, 3], [2]);
    let pages = TensorData::new(vec![0i64, 2, 4, 1, 3, 5], [2, 3]);
    check_cached_attention_on_the_heads(
        values([6, 2, 2, 4], 2),
        values([6, 2, 2, 4], 3),
        lengths,
        Some(pages),
    );
}

/// A decode step of four query heads over two key/value heads, on one device and with the query,
/// key and value split on the heads over two members: the context stays split and matches.
fn check_cached_attention_on_the_heads(
    key: TensorData,
    value: TensorData,
    lengths: TensorData,
    pages: Option<TensorData>,
) {
    let query = values([2, 4, 1, 4], 1);
    let depth = lengths.iter::<i64>().max().unwrap_or(0) as usize;
    let cache = |device: &Device| {
        let lengths = Tensor::<1, Int>::from_data(lengths.clone(), device);
        match &pages {
            Some(pages) => module::AttentionCache::paged(
                lengths,
                Tensor::<2, Int>::from_data(pages.clone(), device),
                depth,
            ),
            None => module::AttentionCache::new(lengths, depth),
        }
    };
    let flex = Device::flex();
    let expected = module::attention(
        Tensor::from_data(query.clone(), &flex),
        Tensor::from_data(key.clone(), &flex),
        Tensor::from_data(value.clone(), &flex),
        None,
        None,
        Some(cache(&flex)),
        Default::default(),
    )
    .into_data();

    let device = sharded_compute(2);
    let heads = Split { dim: 1 };
    let context = module::attention(
        sharded::<4>(query, &device, heads),
        sharded(key, &device, heads),
        sharded(value, &device, heads),
        None,
        None,
        Some(cache(&device)),
        Default::default(),
    );

    assert_eq!(context.sharding(), Some(heads));
    context
        .into_data()
        .assert_approx_eq::<f32>(&expected, tolerance());
}

#[test]
fn a_split_reshaped_onto_an_empty_dim_adds_a_replicated_tensor() {
    let device = sharded_compute(2);
    let split = sharded::<2>(
        TensorData::new(Vec::<f32>::new(), [4, 0]),
        &device,
        Split { dim: 0 },
    );

    let sum = split.reshape([-1, 4]) + Tensor::zeros([0, 4], &device);

    sum.into_data()
        .assert_approx_eq::<f32>(&TensorData::new(Vec::<f32>::new(), [0, 4]), tolerance());
}

#[test]
fn int_and_bool_tensors_split_and_move_back_whole() {
    let ints = TensorData::from([[1i64, 2, 3, 4], [5, 6, 7, 8]]);
    let bools = TensorData::from([[true, false, true, true], [false, false, true, false]]);

    let split_ints = on_members::<2, Int>(ints.clone(), &sharded_compute(2), Split { dim: 1 });
    let split_bools = on_members::<2, Bool>(bools.clone(), &sharded_compute(2), Split { dim: 0 });

    assert_eq!(split_ints.sharding(), Some(Split { dim: 1 }));
    assert_eq!(split_bools.sharding(), Some(Split { dim: 0 }));
    split_ints.into_data().assert_eq(&ints, false);
    split_bools.into_data().assert_eq(&bools, false);
}

#[test]
fn int_and_bool_tensors_gather_each_groups_chunk() {
    let ints = TensorData::from([[1i64, 2, 3, 4], [5, 6, 7, 8]]);
    let bools = TensorData::from([[true, false, true, true], [false, false, true, false]]);
    let device = sharded_compute(4);
    let pairs = ReplicatedSplit { dim: 1, groups: 2 };

    let ints = on_members::<2, Int>(ints, &device, pairs).slice(s![.., 1..3]);
    let bools = on_members::<2, Bool>(bools, &device, pairs).slice(s![.., 1..3]);

    assert_eq!(ints.sharding(), Some(Replicated));
    assert_eq!(bools.sharding(), Some(Replicated));
    ints.into_data()
        .assert_eq(&TensorData::from([[2i64, 3], [6, 7]]), false);
    bools
        .into_data()
        .assert_eq(&TensorData::from([[false, true], [false, true]]), false);
}

#[test]
fn a_replicated_split_is_sliced_and_assigned_along_another_dim() {
    let (data, update) = (values([3, 4, 5], 1), values([2, 4, 5], 2));
    let ranges = s![1..3, 0..4, ..];
    let flex = Device::flex();
    let whole = Tensor::<3>::from_data(data.clone(), &flex);
    let expected_slice = whole.clone().slice(ranges).into_data();
    let expected_assign = whole
        .slice_assign(ranges, Tensor::from_data(update.clone(), &flex))
        .into_data();

    let device = sharded_compute(4);
    let pairs = ReplicatedSplit { dim: 1, groups: 2 };
    let tensor = sharded::<3>(data, &device, pairs);
    let sliced = tensor.clone().slice(ranges);
    let assigned = tensor.slice_assign(ranges, sharded(update, &device, pairs));

    assert_eq!(sliced.sharding(), Some(pairs));
    assert_eq!(assigned.sharding(), Some(pairs));
    sliced
        .into_data()
        .assert_approx_eq::<f32>(&expected_slice, tolerance());
    assigned
        .into_data()
        .assert_approx_eq::<f32>(&expected_assign, tolerance());
}

#[test]
fn a_quantized_weight_split_by_columns_keeps_every_value() {
    let device = sharded_compute(2);
    let weight = block_quantized(values([4, 8], 2));
    let x = values([3, 4], 1);
    let expected = Tensor::<2>::from_data(x.clone(), &Device::flex())
        .matmul(Tensor::from_data(weight.clone(), &Device::flex()))
        .into_data();

    let split = sharded::<2>(weight.clone(), &device, Split { dim: 1 });
    let product = Tensor::<2>::from_data(x, &device).matmul(split.clone());

    assert_eq!(split.into_data(), weight);
    assert_eq!(product.sharding(), Some(Split { dim: 1 }));
    product
        .into_data()
        .assert_approx_eq::<f32>(&expected, tolerance());
}

#[test]
fn a_quantized_weight_split_by_rows_gives_a_partial_sum() {
    let device = sharded_compute(2);
    let weight = block_quantized(values([8, 8], 2));
    let x = values([3, 8], 1);
    let expected = Tensor::<2>::from_data(x.clone(), &Device::flex())
        .matmul(Tensor::from_data(weight.clone(), &Device::flex()))
        .into_data();

    let split = sharded::<2>(weight, &device, Split { dim: 0 });
    let product = sharded::<2>(x, &device, Split { dim: 1 }).matmul(split);

    assert_eq!(product.sharding(), Some(PartialSum));
    product
        .into_data()
        .assert_approx_eq::<f32>(&expected, tolerance());
}

#[test]
fn a_split_quantized_weight_dequantizes_on_each_member() {
    let weight = block_quantized(values([4, 8], 2));
    let expected = Tensor::<2>::from_data(weight.clone(), &Device::flex())
        .dequantize()
        .into_data();

    let dequantized = sharded::<2>(weight, &sharded_compute(2), Split { dim: 1 }).dequantize();

    assert_eq!(dequantized.sharding(), Some(Split { dim: 1 }));
    dequantized
        .into_data()
        .assert_approx_eq::<f32>(&expected, tolerance());
}

#[test]
fn shards_join_into_one_tensor_and_come_back_as_they_were() {
    let device = sharded_compute(2);
    let members = device
        .shard_members()
        .expect("A sharded compute device has members");
    // Five rows over two members: the first holds three.
    let shards: Vec<Tensor<2>> = [values([3, 2], 1), values([2, 2], 2)]
        .into_iter()
        .zip(&members)
        .map(|(data, member)| Tensor::from_data(data, member))
        .collect();
    let expected: Vec<TensorData> = shards.iter().map(|shard| shard.to_data()).collect();

    let sharding = Split { dim: 0 };
    let joined = Tensor::from_shards(Shards { shards, sharding }, &device).unwrap();
    assert_eq!(joined.dims(), [5, 2]);
    let Shards { shards, sharding } = joined.into_shards();

    assert_eq!(sharding, Split { dim: 0 });
    for ((shard, expected), member) in shards.into_iter().zip(expected).zip(&members) {
        assert_eq!(shard.device(), *member);
        shard.into_data().assert_eq(&expected, true);
    }
}

#[cfg(any(feature = "test-cuda", feature = "test-mixed-runtimes"))]
#[test]
fn a_sharded_compute_device_names_the_hardware_of_every_member() {
    let device = sharded_compute(2);

    let of_members: Vec<String> = device
        .shard_members()
        .unwrap()
        .iter()
        .flat_map(Device::hardware_identities)
        .collect();

    assert_eq!(of_members.len(), 2);
    assert_eq!(device.hardware_identities(), of_members);
}

#[test]
fn shards_that_are_not_the_balanced_split_are_refused() {
    let device = sharded_compute(2);
    let members = device.shard_members().unwrap();
    let shards = [values([2, 2], 1), values([3, 2], 2)]
        .into_iter()
        .zip(&members)
        .map(|(data, member)| Tensor::<2>::from_data(data, member))
        .collect();

    assert_eq!(
        Tensor::from_shards(
            Shards {
                shards,
                sharding: Split { dim: 0 },
            },
            &device
        )
        .err(),
        Some(ShardsError::Shape {
            shard: 0,
            expected: [3, 2].into(),
            found: [2, 2].into(),
        })
    );
}

#[test]
fn a_quantized_tensor_split_either_way_reads_back_unchanged() {
    let scheme = QuantScheme::default().with_levels([BlockScale::per_block([4], ScaleDtype::F32)]);
    let whole = Tensor::<2>::from_data(values([4, 8], 1), &Device::flex())
        .quantize_dynamic(&scheme)
        .into_data();

    for sharding in [Split { dim: 0 }, Split { dim: 1 }] {
        let tensor = sharded::<2>(whole.clone(), &sharded_compute(2), sharding);

        assert_eq!(tensor.sharding(), Some(sharding));
        assert_eq!(tensor.into_data(), whole, "{sharding:?}");
    }
}

#[test]
fn a_quantized_tensor_on_a_sharded_compute_device_reports_its_sharding() {
    let quantized = Tensor::<2>::from_data(values([4, 8], 1), &sharded_compute(2))
        .quantize_dynamic(&QuantScheme::default());

    assert_eq!(quantized.sharding(), Some(Replicated));
}

#[test]
fn split_tensors_quantize_with_local_or_shared_block_scales() {
    for size in [BlockSize::from([4]), BlockSize::ROW] {
        let scheme =
            QuantScheme::default().with_levels([BlockScale::per_block(size, ScaleDtype::F32)]);
        let data = values([4, 8], 1);
        let expected = Tensor::<2>::from_data(data.clone(), &one_member())
            .quantize_dynamic(&scheme)
            .into_data();

        for sharding in [Split { dim: 0 }, Split { dim: 1 }] {
            let quantized =
                sharded::<2>(data.clone(), &sharded_compute(2), sharding).quantize_dynamic(&scheme);

            assert_eq!(quantized.sharding(), Some(sharding));
            assert_eq!(quantized.into_data(), expected, "{sharding:?}, {size:?}");
        }
    }
}

#[test]
fn f16_row_calibration_preserves_large_peaks_and_small_scales_across_splits() {
    let scheme = QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)]);
    // Both peaks are exactly representable in F16. Twice the first and the second
    // divided by 127 are outside its range.
    let data = TensorData::from([[40_000.0f32; 8], [2.0f32.powi(-20); 8]]);
    let expected = Tensor::<2>::from_data(data.clone(), &one_member())
        .quantize_dynamic(&scheme)
        .into_data();
    let device = sharded_compute(2);
    for dim in [0, 1] {
        let actual = sharded::<2>(data.clone(), &device, Split { dim })
            .cast(FloatDType::F16)
            .quantize_dynamic(&scheme);
        assert_eq!(actual.into_data(), expected, "split along dimension {dim}");
    }
}

#[test]
fn a_split_tensor_quantizes_on_each_member_by_one_shared_scale() {
    let data = values([4, 8], 1);
    let expected = Tensor::<2>::from_data(data.clone(), &one_member())
        .quantize_dynamic(&QuantScheme::default())
        .into_data();

    let quantized = sharded::<2>(data, &sharded_compute(2), Split { dim: 0 })
        .quantize_dynamic(&QuantScheme::default());

    assert_eq!(quantized.sharding(), Some(Split { dim: 0 }));
    assert_eq!(quantized.into_data(), expected);
}

/// Scales calibrated on a `[1, 16]` tensor have the shape `[1, 4]`, not the `[2, 2]` grid of the
/// tensor they quantize, which reads them in block order: a split of the columns cannot follow.
/// CubeK reads scales by the grid's strides, so only Flex takes scales of another shape.
#[cfg(not(any(feature = "test-cuda", feature = "test-mixed-runtimes")))]
#[test]
fn a_tensor_quantized_by_scales_of_another_grid_matches_one_device() {
    use burn_tensor::quantization::{Calibration, compute_q_params, compute_range};

    let scheme = QuantScheme::default().with_levels([BlockScale::per_block([4], ScaleDtype::F32)]);
    let data = values([2, 8], 1);
    let quantize = |device: &Device, tensor: Tensor<2>| {
        let calibrated = Tensor::<2>::from_data(values([1, 16], 3), device);
        let range = compute_range(&scheme, &calibrated, &Calibration::MinMax);
        tensor
            .quantize(&scheme, compute_q_params(&scheme, range))
            .into_data()
    };
    let member = one_member();
    let expected = quantize(&member, Tensor::from_data(data.clone(), &member));
    let device = sharded_compute(2);

    let quantized = quantize(&device, sharded::<2>(data, &device, Split { dim: 1 }));

    assert_eq!(quantized, expected);
}

/// A member's select requantizes, and the global scale it would draw from its own columns is
/// a quarter of the other's.
#[test]
fn a_select_of_a_split_tensor_with_a_global_scale_lands_whole() {
    let scheme = QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .with_levels([
            BlockScale::per_block([4], ScaleDtype::F16),
            BlockScale::per_tensor(ScaleDtype::F32),
        ]);
    let values: Vec<f32> = (0..32)
        .map(|i| ((i * 7) as f32 * 0.37).sin() * if i % 8 < 4 { 1.0 } else { 4.0 })
        .collect();
    let member = one_member();
    let quantized = Tensor::<2>::from_data(TensorData::new(values, [4, 8]), &member)
        .quantize_dynamic(&scheme)
        .into_data();
    let rows = TensorData::from([3i64, 0]);
    let expected = Tensor::<2>::from_data(quantized.clone(), &member)
        .select(0, Tensor::<1, Int>::from_data(rows.clone(), &member))
        .into_data();
    let device = sharded_compute(2);

    let picked = sharded::<2>(quantized, &device, Split { dim: 1 })
        .select(0, Tensor::<1, Int>::from_data(rows, &device));

    assert_eq!(picked.sharding(), Some(Replicated));
    assert_eq!(picked.into_data(), expected);
}

#[test]
fn a_split_quantized_tensor_stays_split_through_a_select_of_another_dim() {
    let weight = block_quantized(values([4, 8], 2));
    let rows = TensorData::from([3i64, 0]);
    let member = one_member();
    let expected = Tensor::<2>::from_data(weight.clone(), &member)
        .select(0, Tensor::<1, Int>::from_data(rows.clone(), &member))
        .into_data();
    let device = sharded_compute(2);

    let picked = sharded::<2>(weight, &device, Split { dim: 1 })
        .select(0, Tensor::<1, Int>::from_data(rows, &device));

    assert_eq!(picked.sharding(), Some(Split { dim: 1 }));
    assert_eq!(picked.into_data(), expected);
}

#[test]
fn a_quantized_replicated_rhs_matmuls_with_a_split_lhs() {
    let device = sharded_compute(2);
    let x = values([4, 6], 1);
    let weight = Tensor::<2>::from_data(values([6, 8], 2), &device)
        .quantize_dynamic(&QuantScheme::default());
    let expected = Tensor::<2>::from_data(x.clone(), &Device::flex())
        .matmul(Tensor::<2>::from_data(
            weight.clone().into_data(),
            &Device::flex(),
        ))
        .into_data();

    let product = sharded::<2>(x, &device, Split { dim: 1 }).matmul(weight);

    // Splitting the weight here would cut it on the host on every call, so the lhs gathers.
    assert_eq!(product.sharding(), Some(Replicated));
    product
        .into_data()
        .assert_approx_eq::<f32>(&expected, tolerance());
}

#[test]
fn a_tensor_moves_onto_a_sharded_compute_device_replicated_and_back_whole() {
    let data = values([4, 6], 1);
    let tensor =
        Tensor::<2>::from_data(data.clone(), &Device::flex()).to_device(&sharded_compute(2));
    assert_eq!(tensor.sharding(), Some(Replicated));

    let back = tensor.to_device(&Device::flex());
    assert_eq!(back.sharding(), None);
    back.into_data().assert_approx_eq::<f32>(&data, tolerance());
}

#[test]
fn a_split_tensor_moves_back_whole() {
    let data = values([4, 6], 1);

    let back = sharded::<2>(data.clone(), &sharded_compute(2), Split { dim: 1 })
        .to_device(&Device::flex());

    assert_eq!(back.sharding(), None);
    back.into_data().assert_approx_eq::<f32>(&data, tolerance());
}

#[test]
fn shards_taken_from_a_clone_leave_the_tensor_whole() {
    let data = values([4, 6], 1);
    let tensor = sharded::<2>(data.clone(), &sharded_compute(2), Split { dim: 1 });

    let Shards { shards, sharding } = tensor.clone().into_shards();

    assert_eq!(sharding, Split { dim: 1 });
    assert_eq!(shards.len(), 2);
    assert_eq!(tensor.sharding(), Some(Split { dim: 1 }));
    tensor
        .into_data()
        .assert_approx_eq::<f32>(&data, tolerance());
}

#[test]
fn a_split_leaf_made_of_shards_takes_its_gradient() {
    let device = sharded_compute(2).autodiff();
    let x = sharded::<1>(values([4], 1), &device, Split { dim: 0 }).require_grad();
    let y = x.clone().mul_scalar(2.0) + x.clone();
    let grads = y.sum().backward();

    let grad = x.grad(&grads).expect("x has a gradient");
    grad.into_data()
        .assert_approx_eq::<f32>(&TensorData::from([3.0f32; 4]), tolerance());
}

#[test]
fn a_random_tensor_is_one_draw_replicated_on_every_member() {
    let _rng = RNG.lock().unwrap_or_else(PoisonError::into_inner);
    let random = Tensor::<2>::random([4, 6], Distribution::Default, &sharded_compute(2));

    let Shards { shards, sharding } = random.into_shards();

    assert_eq!(sharding, Replicated);
    let first = shards[0].to_data();
    for shard in shards {
        shard.into_data().assert_eq(&first, true);
    }
}

#[test]
fn an_empty_sharded_compute_device_is_refused() {
    let refused = Device::shard_options(&[]).init();

    assert!(matches!(refused, Err(ShardError::NoDevices)));
}

#[test]
fn an_autodiff_member_after_the_first_is_refused_as_one() {
    let refused = Device::shard_options(&[Device::flex(), Device::flex().autodiff()]).init();

    assert!(matches!(refused, Err(ShardError::AutodiffMember)));
}

#[test]
fn ops_that_do_not_distribute_over_a_sum_reduce_a_partial_sum_first() {
    let (lhs, rhs) = (values([4, 6], 1), values([6, 3], 2));
    let flex = Device::flex();
    let whole =
        Tensor::<2>::from_data(lhs.clone(), &flex).matmul(Tensor::from_data(rhs.clone(), &flex));
    let expected_exp = whole.clone().exp().into_data();
    let expected_shifted = whole.add_scalar(1.0).into_data();

    let device = sharded_compute(2);
    let partial = sharded::<2>(lhs, &device, Split { dim: 1 }).matmul(sharded(
        rhs,
        &device,
        Split { dim: 0 },
    ));
    assert_eq!(partial.sharding(), Some(PartialSum));

    partial
        .clone()
        .exp()
        .into_data()
        .assert_approx_eq::<f32>(&expected_exp, tolerance());
    partial
        .add_scalar(1.0)
        .into_data()
        .assert_approx_eq::<f32>(&expected_shifted, tolerance());
}

#[test]
fn sharded_compute_devices_of_the_same_devices_are_apart() {
    let (first, second) = (sharded_compute(2), sharded_compute(2));
    assert_ne!(first, second);

    let data = values([4], 1);
    let tensor = sharded::<1>(data.clone(), &first, Split { dim: 0 });
    let moved = tensor.clone().to_device(&second);
    assert_eq!(tensor.sharding(), Some(Split { dim: 0 }));
    assert_eq!(moved.sharding(), Some(Replicated));
    moved
        .into_data()
        .assert_approx_eq::<f32>(&data, tolerance());
}

#[test]
fn a_split_quantized_tensor_moves_to_another_sharded_compute_device_unchanged() {
    let (first, second) = (sharded_compute(2), sharded_compute(2));
    let weight = block_quantized(values([4, 8], 2));

    let moved = sharded::<2>(weight.clone(), &first, Split { dim: 1 }).to_device(&second);

    assert_eq!(moved.sharding(), Some(Replicated));
    assert_eq!(moved.into_data(), weight);
}

fn check_megatron_mlp<const D: usize>(x_shape: [usize; D]) {
    let expected = mlp(&Device::flex(), x_shape, [Replicated; 5])
        .output
        .into_data();
    for num_members in 1..=4 {
        let split = mlp(
            &sharded_compute(num_members),
            x_shape,
            [
                Replicated,
                Split { dim: 1 },
                Split { dim: 0 },
                Split { dim: 0 },
                Replicated,
            ],
        );

        assert_eq!(
            split.hidden.sharding(),
            Some(Split { dim: D - 1 }),
            "{num_members} members"
        );
        split
            .output
            .into_data()
            .assert_approx_eq::<f32>(&expected, tolerance());
    }
}

struct Mlp<const D: usize> {
    hidden: Tensor<D>,
    output: Tensor<D>,
}

/// Shardings of x, w1, b1, w2 and b2.
fn mlp<const D: usize>(
    device: &Device,
    x_shape: [usize; D],
    [sx, sw1, sb1, sw2, sb2]: [Sharding; 5],
) -> Mlp<D> {
    let x = sharded::<D>(values(x_shape, 1), device, sx);
    let w1 = sharded::<2>(values([6, 12], 2), device, sw1);
    let b1 = sharded::<1>(values([12], 3), device, sb1);
    let w2 = sharded::<2>(values([12, 5], 4), device, sw2);
    let b2 = sharded::<1>(values([5], 5), device, sb2);

    let hidden = activation::relu(module::linear(x, w1, Some(b1)));
    let output = module::linear(hidden.clone(), w2, Some(b2));
    Mlp { hidden, output }
}

fn sharded_compute(num_members: usize) -> Device {
    let members: Vec<Device> = member_devices()
        .into_iter()
        .cycle()
        .take(num_members)
        .collect();
    Device::shard_options(&members)
        .init()
        .expect("The test's devices form a sharded compute device")
}

/// One member per runtime, so no collective between them has a native path.
#[cfg(feature = "test-mixed-runtimes")]
fn member_devices() -> Vec<Device> {
    let cuda = Device::enumerate(burn_tensor::DeviceType::Cuda).into_vec();
    let vulkan = Device::enumerate(burn_tensor::DeviceType::Vulkan).into_vec();
    let members: Vec<Device> = cuda
        .into_iter()
        .take(1)
        .chain(vulkan.into_iter().take(1))
        .collect();
    // Without both, the sharded compute device spans one runtime and the suite proves nothing it was run for.
    assert_eq!(members.len(), 2, "A CUDA and a Vulkan device are needed");
    assert_ne!(members[0], members[1], "The members are two devices");
    members
}

#[cfg(all(feature = "test-cuda", not(feature = "test-mixed-runtimes")))]
fn member_devices() -> Vec<Device> {
    Device::enumerate(burn_tensor::DeviceType::Cuda).into_vec()
}

#[cfg(not(any(feature = "test-cuda", feature = "test-mixed-runtimes")))]
fn member_devices() -> Vec<Device> {
    vec![Device::flex()]
}

/// The first member's device, which computes a reference on the backend under test.
fn one_member() -> Device {
    member_devices().remove(0)
}

fn sharded<const D: usize>(data: TensorData, device: &Device, sharding: Sharding) -> Tensor<D> {
    on_members(data, device, sharding)
}

/// `data` as `sharding` lays it over `device`, each member's shard made on it, or whole on a
/// device that is not a sharded compute device.
fn on_members<const D: usize, K: Autodiff>(
    data: TensorData,
    device: &Device,
    sharding: Sharding,
) -> Tensor<D, K> {
    let Some(members) = device.shard_members() else {
        return Tensor::from_data(data, device);
    };
    let chunks: Vec<TensorData> = match sharding {
        Split { dim } => DimSplit {
            dim,
            len: data.shape()[dim],
            members: members.len(),
        }
        .data_chunks(&data)
        .collect(),
        ReplicatedSplit { dim, groups } => {
            let chunks: Vec<_> = DimSplit {
                dim,
                len: data.shape()[dim],
                members: groups,
            }
            .data_chunks(&data)
            .collect();
            let members_per_group = members.len() / groups;
            (0..members.len())
                .map(|member| chunks[member / members_per_group].clone())
                .collect()
        }
        Replicated => vec![data; members.len()],
        PartialSum => unreachable!("The tests make a partial sum with an op"),
    };
    let shards = chunks
        .into_iter()
        .zip(&members)
        .map(|(chunk, member)| Tensor::from_data(chunk, member))
        .collect();
    Tensor::from_shards(Shards { shards, sharding }, device)
        .expect("The test's shards make up one tensor")
}

/// `data` quantized on the host with a scale per block of four along its last dim.
fn block_quantized(data: TensorData) -> TensorData {
    let scheme = QuantScheme::default().with_levels([BlockScale::per_block([4], ScaleDtype::F32)]);
    Tensor::<2>::from_data(data, &Device::flex())
        .quantize_dynamic(&scheme)
        .into_data()
}

fn values<const D: usize>(shape: [usize; D], seed: usize) -> TensorData {
    let count = shape.iter().product::<usize>();
    let values: Vec<f32> = (0..count)
        .map(|i| ((i * 7 + seed * 13) as f32 * 0.37).sin())
        .collect();
    TensorData::new(values, shape)
}

#[cfg(not(any(feature = "test-cuda", feature = "test-mixed-runtimes")))]
fn tolerance() -> Tolerance<f32> {
    Tolerance::rel_abs(1e-4, 1e-5)
}

/// CUDA rounds f32 matmuls through TF32 on cards that have it, about 1% off Flex; a lost or
/// doubled summand is off by far more.
#[cfg(any(feature = "test-cuda", feature = "test-mixed-runtimes"))]
fn tolerance() -> Tolerance<f32> {
    Tolerance::rel_abs(3e-2, 1e-2)
}
