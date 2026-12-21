use super::candidate::Kernel;
use crate::kernel::conv::{ConvKernel, ConvRaceKey, GemmKind, dense_key, tile::staged_key};
use burn_backend::DType;
use cubek::convolution::components::ConvolutionOperation;
use cubek::convolution::{AcceleratedTileKind, UnitStrategy, UnitTiling};
use cubek::std::devices;

fn key(groups: usize, channels: usize, kernel: usize) -> ConvRaceKey {
    dense_key(groups, channels, kernel)
}

fn strided(mut key: ConvRaceKey, stride: usize) -> ConvRaceKey {
    key.stride = vec![stride; 2];
    key
}

#[test]
fn a_pointwise_key_is_served_by_the_pointwise_matmul_and_not_the_gather() {
    let hw = devices::h100();
    let mut pointwise = key(1, 64, 1);
    pointwise.padding = vec![(0, 0); 2];
    assert!(Kernel::Im2col1x1.serves(&pointwise, &hw));
    assert!(!Kernel::Im2col.serves(&pointwise, &hw));
    assert!(Kernel::Im2col.serves(&key(1, 64, 3), &hw));
    assert!(!Kernel::Im2col1x1.serves(&key(1, 64, 3), &hw));
}

#[test]
fn a_strided_pointwise_key_is_left_to_the_gather() {
    let hw = devices::h100();
    let mut pointwise = key(1, 64, 1);
    pointwise.padding = vec![(0, 0); 2];
    let pointwise = strided(pointwise, 2);
    assert!(!Kernel::Im2col1x1.serves(&pointwise, &hw));
    assert!(Kernel::Im2col.serves(&pointwise, &hw));
}

#[test]
fn only_a_strided_undilated_dense_key_is_served_by_the_stride_phases() {
    let hw = devices::h100();
    assert!(Kernel::StridePhases.serves(&strided(key(1, 64, 3), 2), &hw));
    assert!(!Kernel::StridePhases.serves(&key(1, 64, 3), &hw));
    assert!(!Kernel::StridePhases.serves(&strided(key(1, 64, 3), 5), &hw));
    assert!(!Kernel::StridePhases.serves(&strided(key(2, 64, 3), 2), &hw));
    let mut dilated = strided(key(1, 64, 3), 2);
    dilated.dilation = vec![2; 2];
    assert!(!Kernel::StridePhases.serves(&dilated, &hw));
    let mut integer = strided(key(1, 64, 3), 2);
    integer.dtype = DType::I32;
    assert!(!Kernel::StridePhases.serves(&integer, &hw));
}

#[test]
fn a_grouped_key_is_served_by_no_dense_kernel() {
    let hw = devices::h100();
    for grouped in [key(2, 64, 3), key(64, 64, 3)] {
        let grouped = strided(grouped, 2);
        let unit = Kernel::Unit(UnitStrategy::Fixed(UnitTiling::NARROW));
        assert!(!unit.serves(&grouped, &hw));
        assert!(!Kernel::Im2col.serves(&grouped, &hw));
        assert!(!Kernel::StridePhases.serves(&grouped, &hw));
        assert!(!Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Cmma).serves(&grouped, &hw));
    }
}

#[test]
fn a_strided_key_is_served_by_no_implicit_gemm() {
    let hw = devices::h100();
    let gemm = Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Mma);
    assert_eq!(
        gemm.serves(&key(1, 64, 3), &hw),
        GemmKind::offers_tile(&hw, AcceleratedTileKind::Mma)
    );
    assert!(!gemm.serves(&strided(key(1, 64, 3), 2), &hw));
}

#[test]
fn an_integer_key_is_served_by_no_matrix_kernel() {
    let hw = devices::h100();
    let mut integer = key(1, 64, 3);
    integer.dtype = DType::I32;
    assert!(!Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Cmma).serves(&integer, &hw));
}

#[test]
fn a_device_without_matrix_instructions_refuses_the_matrix_kernels_from_the_key() {
    let mut hw = devices::h100();
    devices::features(&mut hw).matmul.mma.clear();
    devices::features(&mut hw).matmul.cmma.clear();
    let dense = key(1, 64, 3);
    assert!(!Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Mma).serves(&dense, &hw));
    assert!(Kernel::Im2col.serves(&dense, &hw));
}

#[test]
fn a_filter_of_many_taps_is_refused_by_the_unit_lowerings() {
    let hw = devices::h100();
    let unit = Kernel::Unit(UnitStrategy::Fixed(UnitTiling::NARROW));
    assert!(unit.serves(&key(1, 64, 3), &hw));
    assert!(!unit.serves(&key(1, 64, 8), &hw));
}

#[test]
fn a_data_gradient_key_states_the_tile_problem_gathering_the_output_gradient() {
    let staged = staged_key(
        &strided(key(1, 64, 3), 2),
        ConvolutionOperation::BackwardData,
    )
    .expect("a dense convolution is staged");
    assert_eq!(staged.operation, ConvolutionOperation::BackwardData);
    assert_eq!(staged.in_channel_count, 64);
    assert_eq!(staged.spatial[0].gathered_cells, 9);
    assert_eq!(staged.spatial[0].out_cells, 17);
}

#[test]
fn the_tile_path_declines_a_depthwise_or_a_strided_and_dilated_data_gradient_from_the_key() {
    let operation = ConvolutionOperation::BackwardData;
    assert!(staged_key(&key(64, 64, 3), operation).is_none());
    let mut both = strided(key(1, 64, 3), 2);
    both.dilation = vec![2; 2];
    assert!(staged_key(&both, operation).is_none());
    assert!(staged_key(&both, ConvolutionOperation::Forward).is_some());
}

#[cfg(all(test, any(feature = "cuda", feature = "hip")))]
mod device {
    use super::super::{base::ConvDataCall, key::create_key};
    use crate::{CubeDevice, ops::from_data};
    use burn_backend::{TensorData, ops::ConvOptions};
    use cubecl::{MemoryScope, client::Client};

    fn tensor(shape: [usize; 4]) -> crate::tensor::CubeTensor {
        let len = shape.iter().product();
        from_data(
            TensorData::new(vec![0.0_f32; len], shape),
            &CubeDevice::default(),
        )
    }

    fn call_at_batch(batch: usize) -> ConvDataCall<2> {
        ConvDataCall::new(
            tensor([batch, 4, 4, 8]),
            tensor([8, 3, 3, 8]),
            tensor([batch, 4, 4, 8]),
            ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        )
    }

    #[test]
    fn two_batch_sizes_in_one_bucket_share_a_key() {
        assert_eq!(
            create_key(&call_at_batch(33)),
            create_key(&call_at_batch(40))
        );
        assert_ne!(
            create_key(&call_at_batch(33)),
            create_key(&call_at_batch(100))
        );
    }

    /// The largest single allocation any pool of `client` ever served.
    fn largest_allocation(client: &Client) -> u64 {
        client
            .memory_report(MemoryScope::Device)
            .streams
            .iter()
            .flat_map(|stream| {
                let pools = &stream.pools;
                pools
                    .dynamic
                    .iter()
                    .chain([&pools.persistent, &pools.dedicated])
            })
            .map(|pool| pool.largest_alloc_bytes)
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn a_kernel_refused_for_its_workspace_allocates_none() {
        use crate::kernel::conv::im2col::dgrad_im2col;
        // 4096 positions of 7x7 taps over 512 channels: columns of 4096 * 25088 f32, past the budget.
        let out_grad = tensor([1, 64, 64, 8]);
        let weights = tensor([8, 7, 7, 512]);
        let in_grad = tensor([1, 64, 64, 512]);
        let refused_bytes = 4096 * 25088 * 4;
        let client = out_grad.client.clone();

        let result = dgrad_im2col::<2>(
            out_grad,
            weights,
            in_grad,
            ConvOptions::new([1; 2], [3; 2], [1; 2], 1),
        );

        assert!(result.is_err());
        assert!(largest_allocation(&client) < refused_bytes);
    }
}

#[test]
fn the_direct_kernel_is_raced_in_one_and_two_dims_and_not_in_three() {
    let hw = devices::h100();
    assert!(Kernel::Direct.serves(&key(64, 64, 3), &hw));
    assert!(Kernel::Direct.serves(&strided(key(1, 64, 3), 2), &hw));
    let mut volume = key(1, 64, 3);
    volume.kernel_size = vec![3; 3];
    assert!(!Kernel::Direct.serves(&volume, &hw));
}
