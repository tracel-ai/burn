use super::*;
use burn_fusion::inspect::FusionInspector;
use burn_tensor::{ElementConversion, TensorData, Tolerance};

#[test]
fn test_reduce_broadcasted_1() {
    let device = Default::default();
    let tensor = TestTensorInt::<1>::arange(0..32, &device)
        .reshape([4, 8])
        .float();
    let fused_on_read = TestTensorInt::<1>::arange(0..32, &device)
        .reshape([4, 8])
        .float();
    let fused_on_write = TestTensorInt::<1>::arange(0..4, &device)
        .reshape([4, 1])
        .float();

    // Forces previous tensors to be materialized.
    device.sync().unwrap();

    let x = tensor + fused_on_read.clone();
    let x = x.sum_dim(1);

    let x = x + fused_on_write;

    // Broadcast
    let end = x + fused_on_read;
    let actual = end.into_data();
    let expected = TensorData::from([
        [56.0, 57.0, 58.0, 59.0, 60.0, 61.0, 62.0, 63.0],
        [193.0, 194.0, 195.0, 196.0, 197.0, 198.0, 199.0, 200.0],
        [330.0, 331.0, 332.0, 333.0, 334.0, 335.0, 336.0, 337.0],
        [467.0, 468.0, 469.0, 470.0, 471.0, 472.0, 473.0, 474.0],
    ]);
    actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn test_reduce_broadcasted_2() {
    let device = Default::default();
    let tensor = TestTensorInt::<1>::arange(0..32, &device)
        .reshape([4, 8])
        .float();
    let fused_on_read = TestTensorInt::<1>::arange(0..32, &device)
        .reshape([4, 8])
        .float();
    let fused_on_write = TestTensorInt::<1>::arange(16..48, &device)
        .reshape([4, 8])
        .float();
    // Second fuse on read
    let y = TestTensorInt::<1>::arange(32..64, &device)
        .reshape([4, 8])
        .float();

    // Forces previous tensors to be materialized.
    device.sync().unwrap();

    let x = tensor + fused_on_read.clone();
    let x = x.sum_dim(1);
    let x = x + fused_on_write;
    let x = x.mean_dim(1);

    let end = x + y;
    device.sync().unwrap();

    let actual = end.into_data();
    let expected = TensorData::from([
        [107.5, 108.5, 109.5, 110.5, 111.5, 112.5, 113.5, 114.5],
        [251.5, 252.5, 253.5, 254.5, 255.5, 256.5, 257.5, 258.5],
        [395.5, 396.5, 397.5, 398.5, 399.5, 400.5, 401.5, 402.5],
        [539.5, 540.5, 541.5, 542.5, 543.5, 544.5, 545.5, 546.5],
    ]);
    actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn test_reduce_broadcasted_empty_axis() {
    let device = Default::default();
    let tensor = TestTensor::<2>::zeros([4, 0], &device);
    let fused_on_read = TestTensor::<2>::zeros([4, 0], &device);
    let fused_on_write =
        TestTensor::<2>::from_data(TensorData::from([[1.0], [2.0], [3.0], [4.0]]), &device);

    device.sync().unwrap();

    let x = tensor + fused_on_read.clone();
    let x = x.sum_dim(1);
    let end = x + fused_on_write;

    let actual = end.into_data();
    actual.assert_eq(&TensorData::from([[1.0], [2.0], [3.0], [4.0]]), false);
}

#[test]
fn test_reduce_broadcasted_3() {
    let device = Default::default();
    let tensor = TestTensorInt::<1>::arange(0..32, &device)
        .reshape([4, 8])
        .float();
    let fused_on_read = TestTensorInt::<1>::arange(0..32, &device)
        .reshape([4, 8])
        .float();
    let fused_on_write = TestTensorInt::<1>::arange(0..4, &device)
        .reshape([4, 1])
        .float();
    // Second fuse on read
    let y = TestTensorInt::<1>::arange(32..64, &device)
        .reshape([4, 8])
        .float();

    // Forces previous tensors to be materialized.
    device.sync().unwrap();

    let x = tensor + fused_on_read.clone();
    let x = x.sum_dim(1);

    let x = x + fused_on_write;

    // Broadcast
    let x = x + fused_on_read;
    // Second reduce
    let x = x.mean_dim(1);

    let end = x + y;
    let actual = end.into_data();
    let expected = TensorData::from([
        [91.5, 92.5, 93.5, 94.5, 95.5, 96.5, 97.5, 98.5],
        [236.5, 237.5, 238.5, 239.5, 240.5, 241.5, 242.5, 243.5],
        [381.5, 382.5, 383.5, 384.5, 385.5, 386.5, 387.5, 388.5],
        [526.5, 527.5, 528.5, 529.5, 530.5, 531.5, 532.5, 533.5],
    ]);
    actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn test_reduce_broadcasted_4_reused_partial() {
    let device = Default::default();
    let tensor = TestTensorInt::<1>::arange(0..32, &device)
        .reshape([4, 8])
        .float();
    let fused_on_read = TestTensorInt::<1>::arange(0..32, &device)
        .reshape([4, 8])
        .float();
    let fused_on_write = TestTensorInt::<1>::arange(0..4, &device)
        .reshape([4, 1])
        .float();
    let y = TestTensorInt::<1>::arange(32..64, &device)
        .reshape([4, 8])
        .float();

    // Forces previous tensors to be materialized.
    device.sync().unwrap();

    // In fusion we have to create a global buffer to keep the intermediate data for now.
    let x_previous = tensor + fused_on_read;
    let x = x_previous.clone().sum_dim(1);

    let x = x * fused_on_write;

    // Broadcast
    let x = x + x_previous;
    // Second reduce
    let x = x.mean_dim(1);

    // Second fuse on read
    let end = x + y;
    let actual = end.into_data();
    let expected = TensorData::from([
        [39.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0],
        [247.0, 248.0, 249.0, 250.0, 251.0, 252.0, 253.0, 254.0],
        [711.0, 712.0, 713.0, 714.0, 715.0, 716.0, 717.0, 718.0],
        [
            1431.0, 1432.0, 1433.0, 1434.0, 1435.0, 1436.0, 1437.0, 1438.0,
        ],
    ]);
    actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

// ---------------------------------------------------------------------------
// Regression test [#5201](https://github.com/tracel-ai/burn/issues/5202):
// A masked softmax fused by `ReduceBroadcastedFuser` was producing wrong values on wgpu.
// Identical wrong value every run (e.g. row 0 = 59874.13 instead of 1),
#[test]
fn test_reduce_broadcasted_masked_softmax() {
    let device = Default::default();
    let [d0, q, k] = [6usize, 96, 96];
    let n = (d0 * q * k) as i64;

    let x = TestTensorInt::<1>::arange(0..n, &device)
        .reshape([d0, q, k])
        .float();
    let x = (x / (n as f32) - 0.5) * 20.0;

    let q_idx = TestTensorInt::<1>::arange(0..q as i64, &device).reshape([q, 1]);
    let k_idx = TestTensorInt::<1>::arange(0..k as i64, &device).reshape([1, k]);
    let mask = k_idx.greater(q_idx).reshape([1, q, k]);
    device.sync().unwrap();

    // Softmax over the last dim of the masked scores.
    let scores = x.clone().mask_fill(mask, -10000.0);
    let max = scores.clone().max_dim(2);
    let e = (scores - max).exp();
    let sum = e.clone().sum_dim(2);
    let actual = (e / sum).into_data();

    // Host reference: the same causal-masked softmax, row by row.
    let xs = x.into_data();
    let xs = xs.as_slice::<FloatElem>().unwrap();
    let mut expected = vec![0f32; d0 * q * k];
    for o in 0..(d0 * q) {
        let qi = o % q;
        let row: Vec<f32> = (0..k)
            .map(|c| {
                if c > qi {
                    -10000.0
                } else {
                    xs[o * k + c].elem()
                }
            })
            .collect();
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|v| (v - m).exp()).collect();
        let s: f32 = exps.iter().sum();
        for c in 0..k {
            expected[o * k + c] = exps[c] / s;
        }
    }

    assert!(
        actual
            .as_slice::<FloatElem>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()),
        "fused masked softmax produced non-finite output at [6, 96, 96]",
    );
    actual.assert_approx_eq::<FloatElem>(
        &TensorData::new(expected, [d0, q, k]),
        Tolerance::permissive(),
    );
}

#[test]
fn test_reduce_broadcasted_max_nan() {
    let stream = test_stream();
    stream.executes(|| {
        let device = Default::default();
        let tensor = TestTensor::<2>::zeros([2, 4], &device);
        let fused_on_read = TestTensor::<2>::from_data(
            TensorData::from([[1.0, f32::NAN, 3.0, 2.0], [1.0, 4.0, 3.0, 2.0]]),
            &device,
        );
        let fused_on_write = TestTensor::<2>::zeros([2, 1], &device);

        // Materialize the inputs before recording the fused graph.
        device.sync().unwrap();
        let inspector = FusionInspector::install(stream);

        let output = tensor + fused_on_read.clone();
        let output = output.max_dim(1);
        let output = output + fused_on_write;
        let output = output + fused_on_read;
        let output = output + 1.0;
        let actual = output.into_data();
        device.sync().unwrap();

        let expected = TensorData::from([
            [f32::NAN, f32::NAN, f32::NAN, f32::NAN],
            [6.0, 9.0, 8.0, 7.0],
        ]);
        actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::default());

        let reports = inspector.drain();
        assert!(
            reports
                .iter()
                .flat_map(|report| report.fused_blocks())
                .any(|block| block.fuser_name() == Some("ReduceBroadcasted")),
            "expected ReduceBroadcasted fusion, got {reports:#?}"
        );
    });
}

#[test]
fn test_reduce_broadcasted_channels_last_unit_axes() {
    let device = Default::default();
    // `4 * n + c` in `[2, 4, 1, 1]` with strides `[4, 1, 4, 4]`: channels-last memory
    // pooled to one pixel, the same memory as the contiguous layout.
    let tensor = TestTensorInt::<1>::arange(0..8, &device)
        .reshape([2, 1, 1, 4])
        .float()
        .permute([0, 3, 1, 2]);

    // Forces previous tensors to be materialized.
    device.sync().unwrap();

    let x = tensor * 2.0;
    let x = x.clone().sum_dim(3) + x;

    let actual = x.into_data();
    let expected = TensorData::from([
        [[[0.0]], [[4.0]], [[8.0]], [[12.0]]],
        [[[16.0]], [[20.0]], [[24.0]], [[28.0]]],
    ]);
    actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

/// Elementwise ops around a reduction, so fusion builds a `Reduce` block.
fn fused_reduce_graph(rows: usize) -> TestTensor<2> {
    let device = Default::default();
    let tensor = TestTensor::<2>::ones([rows, 8], &device);

    // Materialize the inputs so they are not fused into the graph.
    device.sync().unwrap();

    (tensor * 2.0).sum_dim(1) + 1.0
}

/// The reduce input is read again after the reduction, so fusion builds a `ReduceBroadcasted`
/// block.
fn fused_reduce_broadcasted_graph(rows: usize) -> TestTensor<2> {
    let device = Default::default();
    let tensor = TestTensor::<2>::ones([rows, 8], &device);
    let fused_on_read = TestTensor::<2>::ones([rows, 8], &device);
    let fused_on_write = TestTensor::<2>::ones([rows, 1], &device);

    device.sync().unwrap();

    let output = tensor + fused_on_read.clone();
    let output = output.sum_dim(1);
    let output = output + fused_on_write;
    let output = output + fused_on_read;
    output + 1.0
}

/// Runs `graph` non-empty so fusion caches it, then replays it with a zero-length axis that is
/// not the reduced one, checking both runs go through the `fuser` block.
fn assert_fused_graph_handles_empty_output(
    graph: fn(usize) -> TestTensor<2>,
    fuser: &str,
    expected: TensorData,
    empty_dims: [usize; 2],
) {
    let stream = test_stream();
    stream.executes(|| {
        let device: burn_tensor::Device = Default::default();

        for rows in [4, 0] {
            let inspector = FusionInspector::install(stream);
            let actual = graph(rows).into_data();
            device.sync().unwrap();

            if rows == 0 {
                assert_eq!(actual.shape().as_slice(), empty_dims);
                assert_eq!(actual.num_elements(), 0);
            } else {
                actual.assert_eq(&expected, false);
            }

            let reports = inspector.drain();
            assert!(
                reports
                    .iter()
                    .flat_map(|report| report.fused_blocks())
                    .any(|block| block.fuser_name() == Some(fuser)),
                "expected {fuser} fusion for {rows} rows, got {reports:#?}"
            );
        }
    });
}

#[test]
fn test_fused_reduce_empty_output() {
    assert_fused_graph_handles_empty_output(
        fused_reduce_graph,
        "Reduce",
        TensorData::from([[17.0], [17.0], [17.0], [17.0]]),
        [0, 1],
    );
}

#[test]
fn test_reduce_broadcasted_empty_output() {
    assert_fused_graph_handles_empty_output(
        fused_reduce_broadcasted_graph,
        "ReduceBroadcasted",
        TensorData::from([[19.0; 8]; 4]),
        [0, 8],
    );
}

#[test]
fn test_fused_reduce_bidirectional_last_axis() {
    let device = Default::default();
    for [rows, cols] in [[7usize, 19], [8, 16]] {
        let input_vals: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i % 13) as f32) * 0.25 + 0.5)
            .collect();
        let bias_vals: Vec<f32> = (0..rows).map(|r| (r as f32) * 0.5 - 1.0).collect();

        // `mean_dim` never elects an atomic reduction, so every backend runs both blocks in a
        // single bidirectional tile kernel launch.
        let expected_mean: Vec<f32> = (0..rows)
            .map(|r| {
                let sum: f32 = (0..cols)
                    .map(|c| input_vals[r * cols + c] * 2.0 + 1.0)
                    .sum();
                (sum / cols as f32).sqrt() + bias_vals[r]
            })
            .collect();
        let expected_mean = TensorData::new(expected_mean, [rows, 1]);

        #[cfg(feature = "cube")]
        let before = burn_cubecl_fusion::inspect::bidirectional_reduce_launch_count();

        // Run twice: first settles the backend's reduce election, second exercises the fused path.
        for _ in 0..2 {
            let x = TestTensor::<2>::from_data(
                TensorData::new(input_vals.clone(), [rows, cols]),
                &device,
            );
            let bias =
                TestTensor::<2>::from_data(TensorData::new(bias_vals.clone(), [rows, 1]), &device);
            device.sync().unwrap();

            let actual = ((x * 2.0 + 1.0).mean_dim(1).sqrt() + bias).into_data();
            actual.assert_approx_eq::<FloatElem>(&expected_mean, Tolerance::rel_abs(1e-3, 1e-3));
        }

        #[cfg(feature = "cube")]
        assert!(
            burn_cubecl_fusion::inspect::bidirectional_reduce_launch_count() > before,
            "expected single-launch bidirectional reduce for shape [{rows}, {cols}]"
        );

        // `sum_dim` may elect an atomic reduction that declines a write-once sink; either path
        // must produce identical values.
        let expected_sum: Vec<f32> = (0..rows)
            .map(|r| {
                let sum: f32 = (0..cols)
                    .map(|c| input_vals[r * cols + c] * 2.0 + 1.0)
                    .sum();
                sum.sqrt() + bias_vals[r]
            })
            .collect();
        let expected_sum = TensorData::new(expected_sum, [rows, 1]);
        for _ in 0..2 {
            let x = TestTensor::<2>::from_data(
                TensorData::new(input_vals.clone(), [rows, cols]),
                &device,
            );
            let bias =
                TestTensor::<2>::from_data(TensorData::new(bias_vals.clone(), [rows, 1]), &device);
            device.sync().unwrap();

            let actual = ((x * 2.0 + 1.0).sum_dim(1).sqrt() + bias).into_data();
            actual.assert_approx_eq::<FloatElem>(&expected_sum, Tolerance::rel_abs(1e-3, 1e-3));
        }
    }
}

#[test]
fn test_fused_reduce_bidirectional_perpendicular_axis() {
    let device = Default::default();
    for [batches, reduced, cols] in [[3usize, 7, 19], [3, 7, 16]] {
        let input_vals: Vec<f32> = (0..(batches * reduced * cols))
            .map(|i| ((i % 11) as f32) * 0.25 + 0.5)
            .collect();
        let bias_vals: Vec<f32> = (0..(batches * cols))
            .map(|i| (i as f32) * 0.125 - 0.5)
            .collect();
        let expected_vals: Vec<f32> = (0..batches)
            .flat_map(|b| {
                let input_vals = &input_vals;
                let bias_vals = &bias_vals;
                (0..cols).map(move |c| {
                    let sum: f32 = (0..reduced)
                        .map(|r| input_vals[(b * reduced + r) * cols + c] * 2.0 + 1.0)
                        .sum();
                    sum.sqrt() + bias_vals[b * cols + c]
                })
            })
            .collect();
        let expected = TensorData::new(expected_vals, [batches, 1, cols]);

        #[cfg(feature = "cube")]
        let before = burn_cubecl_fusion::inspect::bidirectional_reduce_launch_count();

        // Run twice: first settles the backend's reduce election, second exercises the fused path.
        for _ in 0..2 {
            let x = TestTensor::<3>::from_data(
                TensorData::new(input_vals.clone(), [batches, reduced, cols]),
                &device,
            );
            let bias = TestTensor::<3>::from_data(
                TensorData::new(bias_vals.clone(), [batches, 1, cols]),
                &device,
            );
            device.sync().unwrap();

            let actual = ((x * 2.0 + 1.0).sum_dim(1).sqrt() + bias).into_data();
            actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::rel_abs(1e-3, 1e-3));
        }

        #[cfg(feature = "cube")]
        assert!(
            burn_cubecl_fusion::inspect::bidirectional_reduce_launch_count() > before,
            "expected single-launch bidirectional reduce for shape [{batches}, {reduced}, {cols}]"
        );
    }
}

#[test]
fn test_fused_softmax_single_kernel_row_pipeline() {
    let device = Default::default();

    // Innermost non-pow2 [3, 7, 19] along the last axis.
    let ([d0, d1, d2], axis) = ([3usize, 7, 19], 2usize);
    {
        let len = d0 * d1 * d2;
        let input_vals: Vec<f32> = (0..len).map(|i| ((i % 23) as f32) * 0.25 - 2.5).collect();

        // Exact host reference along `axis`.
        let mut expected = vec![0f32; len];
        let outer = if axis == 2 { d0 * d1 } else { d0 };
        let reduced = if axis == 2 { d2 } else { d1 };
        let inner = if axis == 2 { 1 } else { d2 };
        for o in 0..outer {
            for inn in 0..inner {
                let mut m = f32::NEG_INFINITY;
                for r in 0..reduced {
                    let idx = (o * reduced + r) * inner + inn;
                    m = m.max(input_vals[idx]);
                }
                let mut s = 0f32;
                for r in 0..reduced {
                    let idx = (o * reduced + r) * inner + inn;
                    s += (input_vals[idx] - m).exp();
                }
                for r in 0..reduced {
                    let idx = (o * reduced + r) * inner + inn;
                    expected[idx] = (input_vals[idx] - m).exp() / s;
                }
            }
        }
        let expected = TensorData::new(expected, [d0, d1, d2]);

        #[cfg(feature = "cube")]
        let before = burn_cubecl_fusion::inspect::row_pipeline_launch_count();

        let x = TestTensor::<3>::from_data(TensorData::new(input_vals, [d0, d1, d2]), &device);
        device.sync().unwrap();

        let actual = burn_tensor::activation::softmax(x, axis).into_data();
        actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::rel_abs(1e-3, 1e-3));

        #[cfg(feature = "cube")]
        assert!(
            burn_cubecl_fusion::inspect::row_pipeline_launch_count() > before,
            "expected single-launch RowPipeline for softmax shape [{d0}, {d1}, {d2}] axis {axis}"
        );
    }

    // Wide row [4, 137].
    let [rows, cols] = [4usize, 137];
    let input_vals: Vec<f32> = (0..(rows * cols))
        .map(|i| ((i % 29) as f32) * 0.2 - 2.8)
        .collect();
    let mut expected = vec![0f32; rows * cols];
    for r in 0..rows {
        let row = &input_vals[r * cols..(r + 1) * cols];
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let s: f32 = row.iter().map(|v| (v - m).exp()).sum();
        for c in 0..cols {
            expected[r * cols + c] = (row[c] - m).exp() / s;
        }
    }
    let expected = TensorData::new(expected, [rows, cols]);

    #[cfg(feature = "cube")]
    let before = burn_cubecl_fusion::inspect::row_pipeline_launch_count();

    let x = TestTensor::<2>::from_data(TensorData::new(input_vals, [rows, cols]), &device);
    device.sync().unwrap();

    let actual = burn_tensor::activation::softmax(x, 1).into_data();
    actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::rel_abs(1e-3, 1e-3));

    #[cfg(feature = "cube")]
    assert!(
        burn_cubecl_fusion::inspect::row_pipeline_launch_count() > before,
        "expected single-launch RowPipeline for wide softmax [{rows}, {cols}]"
    );
}

#[test]
fn test_fused_layernorm_and_rmsnorm_single_kernel_row_pipeline() {
    let device = Default::default();
    let eps = 1e-5f32;

    for [rows, cols] in [[11usize, 19], [4, 137]] {
        let input_vals: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i % 19) as f32) * 0.3 - 2.4)
            .collect();

        // LayerNorm: (x - mean) / sqrt(mean((x - mean)^2) + eps)
        let mut expected_ln = vec![0f32; rows * cols];
        for r in 0..rows {
            let row = &input_vals[r * cols..(r + 1) * cols];
            let mean: f32 = row.iter().sum::<f32>() / (cols as f32);
            let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (cols as f32);
            let inv_std = 1.0 / (var + eps).sqrt();
            for c in 0..cols {
                expected_ln[r * cols + c] = (row[c] - mean) * inv_std;
            }
        }
        let expected_ln = TensorData::new(expected_ln, [rows, cols]);

        #[cfg(feature = "cube")]
        let before = burn_cubecl_fusion::inspect::row_pipeline_launch_count();

        let x =
            TestTensor::<2>::from_data(TensorData::new(input_vals.clone(), [rows, cols]), &device);
        device.sync().unwrap();

        let mean = x.clone().mean_dim(1);
        let centered = x - mean;
        let var = (centered.clone() * centered.clone()).mean_dim(1);
        let actual_ln = (centered / (var + eps).sqrt()).into_data();
        actual_ln.assert_approx_eq::<FloatElem>(&expected_ln, Tolerance::rel_abs(1e-3, 1e-3));

        #[cfg(feature = "cube")]
        assert!(
            burn_cubecl_fusion::inspect::row_pipeline_launch_count() > before,
            "expected single-launch RowPipeline for LayerNorm [{rows}, {cols}]"
        );

        // RMSNorm: x / sqrt(mean(x^2) + eps)
        let mut expected_rms = vec![0f32; rows * cols];
        for r in 0..rows {
            let row = &input_vals[r * cols..(r + 1) * cols];
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / (cols as f32);
            let inv_rms = 1.0 / (ms + eps).sqrt();
            for c in 0..cols {
                expected_rms[r * cols + c] = row[c] * inv_rms;
            }
        }
        let expected_rms = TensorData::new(expected_rms, [rows, cols]);

        #[cfg(feature = "cube")]
        let before = burn_cubecl_fusion::inspect::row_pipeline_launch_count();

        let x =
            TestTensor::<2>::from_data(TensorData::new(input_vals.clone(), [rows, cols]), &device);
        device.sync().unwrap();

        let ms = (x.clone() * x.clone()).mean_dim(1);
        let actual_rms = (x / (ms + eps).sqrt()).into_data();
        actual_rms.assert_approx_eq::<FloatElem>(&expected_rms, Tolerance::rel_abs(1e-3, 1e-3));

        #[cfg(feature = "cube")]
        assert!(
            burn_cubecl_fusion::inspect::row_pipeline_launch_count() > before,
            "expected single-launch RowPipeline for RMSNorm [{rows}, {cols}]"
        );

        // Affine LayerNorm with broadcast 1D gamma & beta: (x - mean) / sqrt(var + eps) * gamma + beta
        let gamma_vals: Vec<f32> = (0..cols).map(|c| 0.75 + (c % 7) as f32 * 0.1).collect();
        let beta_vals: Vec<f32> = (0..cols).map(|c| -0.3 + (c % 5) as f32 * 0.15).collect();
        let mut expected_affine_ln = vec![0f32; rows * cols];
        let mut expected_affine_rms = vec![0f32; rows * cols];
        for r in 0..rows {
            let row = &input_vals[r * cols..(r + 1) * cols];
            let mean: f32 = row.iter().sum::<f32>() / (cols as f32);
            let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (cols as f32);
            let inv_std = 1.0 / (var + eps).sqrt();
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / (cols as f32);
            let inv_rms = 1.0 / (ms + eps).sqrt();
            for c in 0..cols {
                expected_affine_ln[r * cols + c] =
                    (row[c] - mean) * inv_std * gamma_vals[c] + beta_vals[c];
                expected_affine_rms[r * cols + c] = row[c] * inv_rms * gamma_vals[c];
            }
        }
        let expected_affine_ln = TensorData::new(expected_affine_ln, [rows, cols]);
        let expected_affine_rms = TensorData::new(expected_affine_rms, [rows, cols]);

        #[cfg(feature = "cube")]
        let before = burn_cubecl_fusion::inspect::row_pipeline_launch_count();

        let x =
            TestTensor::<2>::from_data(TensorData::new(input_vals.clone(), [rows, cols]), &device);
        let gamma =
            TestTensor::<2>::from_data(TensorData::new(gamma_vals.clone(), [1, cols]), &device);
        let beta = TestTensor::<2>::from_data(TensorData::new(beta_vals, [1, cols]), &device);
        device.sync().unwrap();

        let mean = x.clone().mean_dim(1);
        let centered = x - mean;
        let var = (centered.clone() * centered.clone()).mean_dim(1);
        let actual_affine_ln = (centered / (var + eps).sqrt() * gamma.clone() + beta).into_data();
        actual_affine_ln
            .assert_approx_eq::<FloatElem>(&expected_affine_ln, Tolerance::rel_abs(1e-3, 1e-3));

        #[cfg(feature = "cube")]
        assert!(
            burn_cubecl_fusion::inspect::row_pipeline_launch_count() > before,
            "expected single-launch RowPipeline for affine LayerNorm [{rows}, {cols}]"
        );

        #[cfg(feature = "cube")]
        let before = burn_cubecl_fusion::inspect::row_pipeline_launch_count();

        let x =
            TestTensor::<2>::from_data(TensorData::new(input_vals.clone(), [rows, cols]), &device);
        device.sync().unwrap();

        let ms = (x.clone() * x.clone()).mean_dim(1);
        let actual_affine_rms = (x / (ms + eps).sqrt() * gamma).into_data();
        actual_affine_rms
            .assert_approx_eq::<FloatElem>(&expected_affine_rms, Tolerance::rel_abs(1e-3, 1e-3));

        #[cfg(feature = "cube")]
        assert!(
            burn_cubecl_fusion::inspect::row_pipeline_launch_count() > before,
            "expected single-launch RowPipeline for affine RMSNorm [{rows}, {cols}]"
        );
    }
}
