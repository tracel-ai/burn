use super::Store;
use crate::{CubeDevice, ops::empty_qtensor, tensor::CubeTensor};
use burn_backend::{
    DType, Shape,
    quantization::{QuantScheme, QuantStore},
};
use burn_cubecl_fusion::engine::{
    codegen::{
        ir::{FuseArg, FuseBlockConfig, GlobalArgs, GlobalArgsLaunch, multi_block_variables_init},
        kernel::{fuse_on_read, init_locals},
    },
    launch::runner::{TraceRunner, Vectorization},
};

use cubecl::{
    calculate_cube_count_elemwise, client::Client, features::TypeUsage, prelude::*,
    server::MemoryLayoutStrategy,
};

pub(super) struct Runner<'a> {
    stores: &'a [Store],
    pub(super) outputs: Vec<CubeTensor>,
    units: usize,
    words: usize,
    blocks: usize,
    min: f32,
}

impl<'a> Runner<'a> {
    pub(super) fn new(
        device: &CubeDevice,
        shape: &Shape,
        width: usize,
        scheme: QuantScheme,
        stores: &'a [Store],
    ) -> Option<Self> {
        let client = device.client();
        if scheme.store == QuantStore::Native
            && (cfg!(target_endian = "big")
                || !i8::supported_uses(&client).contains(TypeUsage::Conversion))
        {
            return None;
        }
        let hw = &client.properties().hardware;
        let words = width / 4;
        let units = words.next_power_of_two().min(256);
        let blocks = shape.num_elements() / width;
        // Bound the private array per unit, including both moments of an Adam update.
        if units > hw.max_units_per_cube.min(hw.max_cube_dim.0) as usize
            || units * size_of::<f32>() > hw.max_shared_memory_size
            || words.div_ceil(units) * stores.len() > 32
            || shape.num_elements() > u32::MAX as usize
        {
            return None;
        }
        Some(Self {
            stores,
            outputs: stores
                .iter()
                .map(|_| {
                    empty_qtensor(
                        shape.clone(),
                        scheme,
                        device,
                        MemoryLayoutStrategy::Contiguous,
                    )
                })
                .collect(),
            units,
            words,
            blocks,
            min: scheme.value.range().0,
        })
    }
}

impl Vectorization for Runner<'_> {
    fn max_width(&self) -> usize {
        4
    }
}

impl TraceRunner for Runner<'_> {
    type Error = ();

    fn has_external_writes(&self) -> bool {
        true
    }

    fn run(
        &self,
        client: &Client,
        inputs: GlobalArgsLaunch,
        outputs: GlobalArgsLaunch,
        configs: &[FuseBlockConfig],
    ) -> Result<(), ()> {
        let config = &configs[0];
        if !matches!(config.width, 1 | 2 | 4) {
            return Err(());
        }
        let mut packed = SequenceArg::new();
        let mut scales = SequenceArg::new();
        for tensor in &self.outputs {
            // A contiguous native I8 block has the same byte order as PackedU32(0)
            // on little-endian devices. Both allocations contain exactly four bytes per word.
            let codes = CubeTensor::new_contiguous(
                client.clone(),
                tensor.device.clone(),
                Shape::new([self.blocks * self.words]),
                tensor.handle.clone(),
                DType::U32,
            );
            packed.push(codes.into_tensor_arg());
            scales.push(tensor.scales().unwrap().into_tensor_arg());
        }
        let cube_dim = CubeDim::new_1d(self.units as u32);
        let cube_count = calculate_cube_count_elemwise(client, self.blocks * self.units, cube_dim);
        let address = inputs
            .required_address_type()
            .max(outputs.required_address_type());
        // One cube owns every word and the unique scale of its block. Extra cubes in
        // a multidimensional grid return uniformly before the first barrier.
        unsafe {
            quantize::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                address,
                inputs,
                outputs,
                packed,
                scales,
                self.min,
                self.blocks,
                self.words,
                self.units,
                self.stores.iter().map(|s| s.local.clone()).collect(),
                config.clone(),
            );
        }
        Ok(())
    }
}

#[cube]
fn peak(a: f32, b: f32) -> f32 {
    select(f32::is_nan(a), a, select(f32::is_nan(b), b, f32::max(a, b)))
}

/// # Safety
///
/// Launch at least `blocks` cubes of exactly `units` threads, a power of two.
/// Each source has a matching packed buffer of `blocks * words` u32s and a
/// scale buffer of `blocks` f32s, in source order. The trace must cover
/// `blocks * words * 4` contiguous values at vector width 1, 2 or 4.
#[cube(launch_unchecked, address_type = "dynamic")]
fn quantize(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    packed: &mut Sequence<OwnedTensor<u32>>,
    scales: &mut Sequence<OwnedTensor<f32>>,
    min: f32,
    blocks: usize,
    #[comptime] words: usize,
    #[comptime] units: usize,
    #[comptime] sources: Vec<FuseArg>,
    #[comptime] config: FuseBlockConfig,
) {
    if CUBE_POS >= blocks {
        terminate!();
    }
    let unit = UNIT_POS as usize;
    let base = CUBE_POS * words;
    let rounds = comptime![words.div_ceil(units)];
    let mut values = Array::<f32>::new(comptime![sources.len() * rounds * 4]);
    let mut scratch = Shared::new_slice(units);
    multi_block_variables_init(&config, &mut outputs.variables);
    let mut locals = init_locals(inputs, outputs, &config);
    let size!(N) = config.width;
    let args = comptime! {
        let mut args = Sequence::new();
        for source in &sources { args.push(source.clone()); }
        args
    };

    // Each unit keeps its unrounded words while the cube agrees on the scales.
    #[unroll]
    for r in 0..rounds {
        let word = r * units + unit;
        if word < words {
            #[unroll]
            for v in 0..comptime![4 / config.width] {
                let pos = (base + word) * comptime![4 / config.width] + v;
                let read = fuse_on_read::<f32, N>(
                    inputs,
                    outputs,
                    &mut locals,
                    pos,
                    args.clone(),
                    &config,
                );
                #[unroll]
                for i in 0..sources.len() {
                    #[unroll]
                    for lane in 0..config.width {
                        values[(i * rounds + r) * 4 + v * config.width + lane] =
                            read[i].extract(lane);
                    }
                }
            }
        }
    }

    #[unroll]
    for i in 0..sources.len() {
        let mut maximum = 0.0f32;
        #[unroll]
        for r in 0..rounds {
            if r * units + unit < words {
                #[unroll]
                for lane in 0..4usize {
                    maximum = peak(maximum, f32::abs(values[(i * rounds + r) * 4 + lane]));
                }
            }
        }
        scratch[unit] = maximum;
        sync_cube();
        let mut half = CUBE_DIM_X as usize / 2;
        while half > 0 {
            if unit < half {
                scratch[unit] = peak(scratch[unit], scratch[unit + half]);
            }
            sync_cube();
            half /= 2;
        }
        let scale = (scratch[0] * 2.0) / (127.0 - min);
        sync_cube();
        if unit == 0 {
            scales.index_mut(i)[CUBE_POS] = scale;
        }
        #[unroll]
        for r in 0..rounds {
            let word = r * units + unit;
            if word < words {
                let mut code = 0u32;
                #[unroll]
                for lane in 0..4usize {
                    let value = values[(i * rounds + r) * 4 + lane];
                    let scaled = value / scale;
                    let byte = i32::cast_from(clamp(f32::round(scaled), min, 127.0));
                    code |= u32::cast_from(byte & 255) << u32::cast_from(lane * 8);
                }
                packed.index_mut(i)[base + word] = code;
            }
        }
    }
}
