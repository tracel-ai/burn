use super::candidate::Kernel;
use crate::kernel::conv::{ConvKernel, ConvRaceKey, dense_key};
use cubek::convolution::kernels::tiled::CubeUnitsConvSettings;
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
fn a_grouped_key_is_served_by_no_dense_kernel() {
    let hw = devices::h100();
    for grouped in [key(2, 64, 3), key(64, 64, 3)] {
        let grouped = strided(grouped, 2);
        let unit = Kernel::Units(CubeUnitsConvSettings::list(&hw)[0]);
        assert!(!unit.serves(&grouped, &hw));
        assert!(!Kernel::Im2col.serves(&grouped, &hw));
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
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
        ConvDataCall {
            out_grad: tensor([batch, 4, 4, 8]),
            weights: tensor([8, 3, 3, 8]),
            in_grad: tensor([batch, 4, 4, 8]),
            options: ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        }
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
