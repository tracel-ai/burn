//! Throwaway timing of the old kernels against the tiled ones, graph captured. Never merged.

use super::{ConvKernel, ConvRaceKey, KernelCandidate, TileCandidate};
use crate::{
    CubeDevice,
    ops::from_data,
    ops::numeric::empty_device_contiguous_dtype,
    tensor::CubeTensor,
    tune::{CheckedOutput, HasDestination, Predictor, TuneCandidate},
};
use burn_backend::{
    DType, TensorData,
    ops::{ConvOptions, conv::calculate_conv_output_sizes},
};
use cubek::convolution::components::ConvolutionOperation;
use std::{sync::Arc, time::Instant};

const ROUNDS: usize = 3;
const ROUND_S: f64 = 0.04;
const WARM_S: f64 = 0.25;
/// How many tiled settings are timed, those the race would try first: `PROBE_TILED`, or 8.
fn tiled_count() -> usize {
    std::env::var("PROBE_TILED").map_or(8, |count| count.parse().unwrap())
}

pub struct Case {
    pub name: &'static str,
    pub batch: usize,
    pub filter: usize,
    pub stride: usize,
    pub padding: usize,
    pub cin: usize,
    pub cout: usize,
    pub size: usize,
}

const fn case(
    name: &'static str,
    [filter, stride, padding]: [usize; 3],
    [cin, cout, size]: [usize; 3],
) -> Case {
    Case {
        name,
        batch: 16,
        filter,
        stride,
        padding,
        cin,
        cout,
        size,
    }
}

pub const UNIT_STRIDE: [Case; 3] = [
    case("3x3_64", [3, 1, 1], [64, 64, 56]),
    case("3x3_256", [3, 1, 1], [256, 256, 14]),
    case("1x1_256to64", [1, 1, 0], [256, 64, 56]),
];
pub const STRIDED: Case = case("3x3s2_128", [3, 2, 1], [128, 128, 56]);
pub const STEM: Case = case("7x7s2_3to64", [7, 2, 3], [3, 64, 224]);

pub struct Operands {
    pub input: CubeTensor,
    pub weight: CubeTensor,
    pub out: CubeTensor,
    pub options: ConvOptions<2>,
}

fn data(shape: [usize; 4], dtype: DType) -> CubeTensor {
    let values: Vec<f32> = (0..shape.iter().product())
        .map(|i: usize| (i % 7) as f32 / 8.0 - 0.375)
        .collect();
    from_data(
        TensorData::new(values, shape).convert_dtype(dtype),
        &CubeDevice::default(),
    )
}

pub fn blank(like: &CubeTensor) -> CubeTensor {
    empty_device_contiguous_dtype(
        like.client.clone(),
        like.device.clone(),
        like.meta.shape().clone(),
        like.dtype,
    )
}

impl Case {
    pub fn operands(&self, dtype: DType) -> Operands {
        let options = ConvOptions::new([self.stride; 2], [self.padding; 2], [1; 2], 1);
        let out = calculate_conv_output_sizes(
            &[self.filter; 2],
            &options.stride,
            &options.padding,
            &options.dilation,
            &[self.size; 2],
        );
        Operands {
            input: data([self.batch, self.size, self.size, self.cin], dtype),
            weight: data([self.cout, self.filter, self.filter, self.cin], dtype),
            out: data([self.batch, out[0], out[1], self.cout], dtype),
            options,
        }
    }
}

type Launch<'a> = Box<dyn Fn() -> Result<(), String> + 'a>;

/// Times every old kernel, every other kernel that serves `key` and the first tiled settings.
#[allow(clippy::too_many_arguments)]
pub fn time_all<I: HasDestination + Clone, K: ConvKernel>(
    pass: ConvolutionOperation,
    case: &Case,
    dtype: DType,
    key: ConvRaceKey,
    kernels: fn(&Arc<cubek::std::Hardware>) -> Vec<KernelCandidate<K>>,
    launch_tile: &[(
        &str,
        &dyn Fn(&TileCandidate, I) -> Result<CheckedOutput, String>,
    )],
    launch_kernel: fn(&KernelCandidate<K>, I) -> Result<CheckedOutput, String>,
    call: I,
) {
    let client = call.client();
    let predictor = Predictor::on_device(&client);
    let hw = Arc::new(predictor.hardware().clone());
    let row = format!("ROW|{pass:?}|{}|{dtype:?}", case.name);

    let time = |class: &str, name: String, launch: Launch<'_>| -> bool {
        if let Err(why) = launch() {
            let why: String = why.chars().take(110).collect();
            println!("{row}|{class}|{name}|declined {}", why.replace('\n', " "));
            return false;
        }
        cubecl::future::block_on(client.sync()).unwrap();
        let (graph, result) = match client.capture(&*launch) {
            Ok(captured) => captured,
            Err(why) => {
                println!("{row}|{class}|{name}|NOT CAPTURED {why:?}");
                return false;
            }
        };
        result.unwrap();
        let run = |count: usize| {
            let start = Instant::now();
            for _ in 0..count {
                // SAFETY: the operands outlive the replays and nothing else uses them.
                unsafe { graph.replay() }.unwrap();
            }
            cubecl::future::block_on(client.sync()).unwrap();
            start.elapsed().as_secs_f64()
        };
        run(4);
        let guess = run(8) / 8.0;
        let warm = ((WARM_S / guess) as usize).clamp(8, 4000);
        let once = run(warm) / warm as f64;
        let count = ((ROUND_S / once) as usize).clamp(8, 2000);
        let mut rounds: Vec<f64> = (0..ROUNDS)
            .map(|_| run(count) * 1e6 / count as f64)
            .collect();
        rounds.sort_by(f64::total_cmp);
        println!(
            "{row}|{class}|{name}|{:.0}|{:.0}|{:.0}",
            rounds[ROUNDS / 2],
            rounds[0],
            rounds[ROUNDS - 1]
        );
        true
    };

    let is_old = |name: &str| name.starts_with("simple_") || name == "dgrad_stride_phases";
    let (old, kept): (Vec<_>, Vec<_>) = kernels(&hw)
        .into_iter()
        .filter(|kernel| kernel.kernel().serves(&key, &hw) && *kernel.strategy() != "dgrad_direct")
        .partition(|kernel| is_old(kernel.strategy()));
    let mut ran = false;
    for kernel in &old {
        let launch = || launch_kernel(kernel, call.clone()).map(|_| ());
        ran |= time("old", kernel.strategy().to_string(), Box::new(launch));
    }
    let mut tiles = TileCandidate::list(&predictor, pass);
    tiles.sort_by_key(|tile| core::cmp::Reverse(tile.priority(&key)));
    println!("{row}|note|{} tiled settings", tiles.len());
    let splits = case.stride > 1;
    for (label, launch_tile) in launch_tile {
        let count = match *label {
            "tiled split" if splits => tiles.len(),
            "tiled split" => 0,
            _ => tiled_count(),
        };
        for tile in tiles.iter().take(count) {
            let launch = || launch_tile(tile, call.clone()).map(|_| ());
            ran |= time(label, tile.strategy().to_string(), Box::new(launch));
        }
    }
    if !ran {
        println!("{row}|none|neither old nor tiled serves");
        return;
    }
    for kernel in &kept {
        let launch = || launch_kernel(kernel, call.clone()).map(|_| ());
        time("kept", kernel.strategy().to_string(), Box::new(launch));
    }
    if let Some(kernel) = old.first() {
        let launch = || launch_kernel(kernel, call.clone()).map(|_| ());
        time("old again", kernel.strategy().to_string(), Box::new(launch));
    }
}
