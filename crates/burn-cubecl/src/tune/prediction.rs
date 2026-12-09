//! A candidate's time predicted from its routine's estimate ([`Peaks::time_of`]), against the
//! problem's own roofline ([`Peaks::floor_of`]): what a family places a candidate in its round by.
//!
//! Every part of a [`KernelEstimate`] enters the prediction:
//!
//! - the cubes and their units, registers and shared memory decide how many cubes are resident
//!   at once ([`WorkerLimits`]), and so how many waves the grid's arithmetic takes and how full
//!   the last is — its traffic takes none, since the cubes of a short last wave share the whole
//!   bandwidth between them;
//! - the resident cubes' reads in flight — a stage's bytes times the stages a cube holds — decide
//!   how much of the memory latency is hidden, and so what fraction of the bandwidth is reached;
//! - every stream is moved in whole transactions, a run shorter than one paying for it, and no
//!   more of what the cubes request comes from memory than the problem's own bytes: the rest is
//!   what one cube reads again after another, served by the cache;
//! - what the cubes stage moves through shared memory at its bandwidth, as far as the resident
//!   cubes fill the device;
//! - the operations, and the plane-wide drain atomics, run at the rate of the instruction the
//!   work names, as far as the resident units fill the device's lanes;
//! - traffic and arithmetic overlap where a worker holds more than one cube or a cube more than
//!   one stage, and add up where neither does.
//!
//! Each peak is the one cubecl measures for the key the estimate names: memory at its
//! direction's plateau, re-reads at the cache level that serves them, a matrix instruction at
//! the tile its type is measured at.

use super::{CandidatePriority, WorkerLimits};
use core::time::Duration;
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::throughput::{
    compute_bound, measure_cache_read, measure_launch_overhead, measure_shared_read, memory_bound,
};
use cubecl::throughput::{CmmaDims, MemoryAccess, ResourceBound, ThroughputKey};
use cubecl::tile::stage::Pipelining;
use cubecl::tune::Work;
use cubek::std::microkernel::{
    ArithmeticInstruction, CubeStaging, GlobalStream, KernelEstimate, UnitWork,
};
use cubek::std::{Hardware, Instructions, manual_mma};

/// The instructions a family's kernels compute on: what their arithmetic is measured against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arithmetic {
    /// Plain arithmetic, one unit at a time.
    pub vector: ThroughputKey,
    /// The matrix instruction a plane issues together, where the family has one.
    pub matrix: Option<ThroughputKey>,
}

impl Arithmetic {
    /// Plain arithmetic in `element`, with no matrix instruction.
    pub fn plain(element: ElemType) -> Self {
        Self {
            vector: ThroughputKey::compute(None, element, element),
            matrix: None,
        }
    }

    /// The arithmetic of a product of `element`s accumulated in `f32` on `hw`: plain arithmetic
    /// in `f32`, and the largest matrix instruction the device offers for it, where it offers
    /// one — a cooperative one or one a plane issues by hand ([`manual_mma`]), both of which a
    /// routine states as matrix work.
    ///
    /// The instruction says whether the family has a matrix rate; cubecl reads that rate at the
    /// instruction it measures the element's matrix unit at, whatever tile this one names.
    pub fn product(hw: &Hardware, element: ElemType) -> Self {
        let accumulate = ElemType::Float(FloatKind::F32);
        let matrix = hw
            .properties
            .features
            .matmul
            .cmma
            .iter()
            .copied()
            .chain(manual_mma(hw))
            .for_triple(element, element, accumulate)
            .largest()
            .map(|instruction| CmmaDims {
                m: instruction.m as usize,
                n: instruction.n as usize,
                k: instruction.k as usize,
            });
        Self {
            vector: ThroughputKey::compute(None, element, accumulate),
            matrix: matrix.map(|dims| ThroughputKey::compute(Some(dims), element, accumulate)),
        }
    }
}

/// What a device sustains, as its probes measured it: what a prediction divides a kernel's
/// traffic and arithmetic by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Peaks {
    /// Bytes a second a copy of the problem's footprint sustains.
    pub memory_bytes_per_s: f64,
    /// Bytes a second the device reads what its last-level cache holds at, every unit reading
    /// again what others read: the rate of a kernel's re-reads. `NaN` where not measured.
    pub cache_bytes_per_s: f64,
    /// Bytes a second the device reads its shared memory at. `NaN` where not measured.
    pub shared_bytes_per_s: f64,
    /// Operations a second plain arithmetic sustains.
    pub vector_ops_per_s: f64,
    /// Operations a second the family's matrix instruction sustains, where it has one.
    pub matrix_ops_per_s: Option<f64>,
    /// What one launch costs on top of its kernel.
    pub launch_overhead: Duration,
}

impl Peaks {
    /// The peaks `client`'s device, `hw`, sustains for the kernel `estimate` describes on a
    /// problem of `demand`, computing on `arithmetic`: its re-reads' at the footprint a wave of
    /// its resident cubes reads ([`reread_footprint`](Self::reread_footprint)).
    ///
    /// The first call for a footprint or an instruction runs cubecl's probe of it, unless
    /// [`measure_device_peaks`](burn_backend::cubecl::measure_device_peaks) measured it before;
    /// later calls read its cache. A peak the device cannot measure is zero, which predicts
    /// nothing.
    pub fn measured(
        client: &Client,
        hw: &Hardware,
        estimate: &KernelEstimate,
        demand: Work,
        arithmetic: Arithmetic,
    ) -> Self {
        let demand = estimate.demand.unwrap_or(demand);
        // A threshold of one is the peak itself: only the rate is read.
        let rate = |key| compute_bound(client, key, demand, 1.0).resource.peak_per_s;
        Self {
            memory_bytes_per_s: memory_bound(client, MemoryAccess::Copy, demand, 1.0)
                .resource
                .peak_per_s,
            cache_bytes_per_s: measure_cache_read(
                client,
                Self::reread_footprint(estimate, demand, hw),
            ),
            shared_bytes_per_s: measure_shared_read(client),
            vector_ops_per_s: rate(arithmetic.vector),
            matrix_ops_per_s: arithmetic.matrix.map(rate),
            launch_overhead: measure_launch_overhead(client),
        }
    }

    /// The bytes the cubes of `estimate` resident on `hw` at once read over their walk — or,
    /// where streams declare cross-cube sharing, the concurrent working set of one stage across
    /// the active wave — no more than the problem of `demand` holds: the working set what one
    /// cube reads again is found in, which decides the level of the cache that serves it.
    pub fn reread_footprint(estimate: &KernelEstimate, demand: Work, hw: &Hardware) -> u64 {
        let Some(staging) = estimate.staging.as_ref() else {
            return 0;
        };
        let resident = Residency::of(estimate, hw, WorkerLimits::of(hw))
            .map_or(1, |residency| residency.device_cubes);
        let active = estimate.cubes.unwrap_or(1).min(resident) as f64;
        let transaction = hw.transaction_bytes();
        let working_set = match has_shared_reads(&staging.reads) {
            true => concurrent_stage_working_set(staging, active, resident, transaction),
            false => active * transacted_bytes(&staging.reads, transaction),
        };
        (working_set as u64).min(demand.bytes as u64)
    }

    /// The time no kernel of a problem of `demand` beats: its bytes moved once and its
    /// operations done once at the fastest instruction, whichever takes longer, and a launch.
    ///
    /// `None` where neither peak was measured.
    pub fn floor_of(&self, demand: Work) -> Option<Duration> {
        let fastest = self
            .matrix_ops_per_s
            .unwrap_or(0.0)
            .max(self.vector_ops_per_s);
        let memory = time_at(demand.bytes as f64, self.memory_bytes_per_s);
        let compute = time_at(demand.compute_ops as f64, fastest);
        Some(memory.max(compute)? + self.launch_overhead)
    }

    /// The time the kernel `estimate` describes takes on `hw` at these peaks, for a problem of
    /// `demand` — the estimate's own, where it states one.
    ///
    /// `None` where the estimate leaves its cubes or its staging unstated, where its work runs
    /// on a matrix instruction these peaks hold no rate for, or where a peak it is timed at was
    /// not measured.
    pub fn time_of(
        &self,
        estimate: &KernelEstimate,
        demand: Work,
        hw: &Hardware,
    ) -> Option<Duration> {
        self.predict(estimate, demand, hw, WorkerLimits::of(hw))
            .map(|prediction| prediction.time())
    }

    /// The parts [`time_of`](Self::time_of) adds up for the kernel `estimate` describes, each
    /// as the prediction weighed it: what a person reads to see why a candidate is placed where
    /// it is. `None` where `time_of` is.
    pub fn prediction_of(
        &self,
        estimate: &KernelEstimate,
        demand: Work,
        hw: &Hardware,
    ) -> Option<Prediction> {
        self.predict(estimate, demand, hw, WorkerLimits::of(hw))
    }

    /// Where the kernel `estimate` describes goes in a round for a problem of `demand` on `hw`:
    /// how far its predicted time sits above the problem's floor
    /// ([`CandidatePriority::above_floor`]), or [`CandidatePriority::UNPREDICTED`], below every
    /// timed candidate, where either cannot be predicted. The
    /// estimate's own demand, where it states one, is the floor's.
    pub fn priority_of(
        &self,
        estimate: &KernelEstimate,
        demand: Work,
        hw: &Hardware,
    ) -> CandidatePriority {
        let demand = estimate.demand.unwrap_or(demand);
        match (self.time_of(estimate, demand, hw), self.floor_of(demand)) {
            (Some(predicted), Some(floor)) => CandidatePriority::above_floor(predicted, floor),
            _ => CandidatePriority::UNPREDICTED,
        }
    }
}

impl Peaks {
    /// [`time_of`](Self::time_of) for a worker that holds `limits`, `None` where its
    /// architecture is not known.
    fn predict(
        &self,
        estimate: &KernelEstimate,
        demand: Work,
        hw: &Hardware,
        limits: Option<WorkerLimits>,
    ) -> Option<Prediction> {
        let demand = estimate.demand.unwrap_or(demand);
        let staging = estimate.staging.as_ref()?;
        let cubes = estimate.cubes?.max(1);
        let residency = Residency::of(estimate, hw, limits)?;
        let active = cubes.min(residency.device_cubes) as f64;
        let (memory, cache, bandwidth_share) = match has_shared_reads(&staging.reads) {
            true => {
                self.predict_shared_traffic(staging, cubes, active, residency.device_cubes, hw)?
            }
            false => self.predict_unshared_traffic(staging, cubes, active, demand, hw)?,
        };

        // A drain atomic serializes its plane: every unit of it waits on one shared address.
        let plane = f64::from(hw.properties.hardware.plane_size_max.max(1));
        let operations = cubes as f64 * (staging.operations + staging.drain_atomics as f64 * plane);
        let lanes_filled = residency.lanes_filled(active, estimate.cube.units);
        let stretch = residency.last_wave_stretch(cubes);
        let compute = time_at(operations / lanes_filled, self.rate_of(estimate)?)?.mul_f64(stretch);
        let staged = cubes as f64 * (staging.shared_reads + staging.shared_writes) as f64;
        let shared =
            optional_time(staged / lanes_filled, self.shared_bytes_per_s)?.mul_f64(stretch);

        Some(Prediction {
            memory,
            cache,
            compute,
            shared,
            launch_overhead: self.launch_overhead,
            streams: residency.streams(cubes, staging.pipelining),
            // A kernel whose registers spill is not ranked down here: the estimate cannot tell
            // one that spills from one just under the register file, the fastest often being
            // the latter, so the race refuses the kernels the compiler reports spilling.
            overlap: staging.overlap(),
            bandwidth_share,
            lanes_filled,
            worker_cubes: residency.worker_cubes,
            device_cubes: residency.device_cubes,
        })
    }

    /// The rate the estimate's work computes at: its matrix instruction's, where it names one,
    /// else plain arithmetic's. `None` for a matrix instruction these peaks hold no rate for.
    fn rate_of(&self, estimate: &KernelEstimate) -> Option<f64> {
        match estimate.work.map(|work| work.instruction) {
            Some(ArithmeticInstruction::Matrix) => self.matrix_ops_per_s,
            _ => Some(self.vector_ops_per_s),
        }
    }

    /// Memory and cache time when no read stream declares cross-cube sharing: traffic up to the
    /// problem's own bytes comes from memory, and re-reads past it come from cache.
    fn predict_unshared_traffic(
        &self,
        staging: &CubeStaging,
        cubes: u64,
        active: f64,
        demand: Work,
        hw: &Hardware,
    ) -> Option<(Duration, Duration, f64)> {
        let transaction = hw.transaction_bytes();
        let read = transacted_bytes(&staging.reads, transaction);
        let written = transacted_bytes(&staging.writes, transaction);
        let stage_reads = read / staging.stages.max(1) as f64;
        let in_flight = active * stage_reads * stages_in_flight(staging.pipelining) as f64;
        let bandwidth_share = latency_hidden(in_flight, hw);
        let requested = cubes as f64 * (read + written);
        let from_memory = requested.min(demand.bytes as f64);
        let memory = time_at(from_memory / bandwidth_share, self.memory_bytes_per_s)?;
        let cache = optional_time(requested - from_memory, self.cache_bytes_per_s)?;
        Some((memory, cache, bandwidth_share))
    }

    /// Memory and cache time when read streams declare cross-cube sharing: wave-coherent shared
    /// reads charge memory once and run the remaining reads concurrently on the cache bus at the
    /// cache's bandwidth, while out-of-wave or cache-overflowing shares charge full memory traffic.
    fn predict_shared_traffic(
        &self,
        staging: &CubeStaging,
        cubes: u64,
        active: f64,
        device_cubes: u64,
        hw: &Hardware,
    ) -> Option<(Duration, Duration, f64)> {
        let traffic = shared_read_traffic(staging, cubes, active, device_cubes, hw);
        let bandwidth_share = latency_hidden(traffic.in_flight_bytes, hw);
        let dram = time_at(
            traffic.memory_bytes / bandwidth_share,
            self.memory_bytes_per_s,
        )?;
        let l2 = optional_time(traffic.concurrent_cache_bytes, self.cache_bytes_per_s)?;
        Some((dram.max(l2), Duration::ZERO, bandwidth_share))
    }
}

/// A predicted time, in the parts [`Peaks::time_of`] adds up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    /// The kernel's traffic from memory — no more than the problem's own bytes — at the share of
    /// the bandwidth its reads in flight reach.
    pub memory: Duration,
    /// What its cubes read again, one after another, at the cache's bandwidth.
    pub cache: Duration,
    /// Its arithmetic, at the share of the lanes its resident units fill, over every wave.
    pub compute: Duration,
    /// What its cubes stage, through shared memory, as far as they fill the device, over every
    /// wave.
    pub shared: Duration,
    /// What its launch costs on top.
    pub launch_overhead: Duration,
    /// The streams of work one worker interleaves: the cubes of the grid it holds at once, times
    /// the stages each holds in flight.
    pub streams: u64,
    /// The share of what the streams could hide behind one another that the walk's loads let
    /// them hide ([`CubeStaging::overlap`](cubek::std::microkernel::CubeStaging::overlap)).
    pub overlap: f64,
    /// The share of the bandwidth its reads in flight reach.
    pub bandwidth_share: f64,
    /// The share of the device's lanes its resident units fill.
    pub lanes_filled: f64,
    /// Its cubes resident on one worker.
    pub worker_cubes: u64,
    /// Its cubes resident on the whole device.
    pub device_cubes: u64,
}

impl Prediction {
    /// The predicted time: what the cubes keep the device busy for, and the launch.
    ///
    /// A worker's parts — waiting on memory, reading again what its cache holds, reading and
    /// writing what it staged, computing — follow one another within one stream of work, and
    /// overlap across the streams it interleaves as far as its loads let them: the slowest part
    /// takes its whole time, and of each other part the streams could hide all but their share,
    /// of which [`overlap`](Self::overlap) is hidden. One stream, or loads that hide nothing, add
    /// them all; many streams of loads that hide everything approach the slowest alone.
    pub fn time(&self) -> Duration {
        let parts = [self.memory, self.cache, self.shared, self.compute];
        let slowest = parts.into_iter().max().unwrap_or_default();
        let rest = parts.into_iter().sum::<Duration>() - slowest;
        let hideable = 1.0 - 1.0 / self.streams.max(1) as f64;
        let hidden = (self.overlap.clamp(0.0, 1.0) * hideable).clamp(0.0, 1.0);
        let busy = slowest + rest.mul_f64(1.0 - hidden);
        busy + self.launch_overhead
    }
}

/// How many cubes of one kernel a device runs at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Residency {
    /// Cubes resident on one worker.
    worker_cubes: u64,
    /// Cubes resident on the whole device.
    device_cubes: u64,
    /// The workers the device spreads a grid's cubes over, at least one: one where the device
    /// names none, the whole device read as one worker.
    worker_count: u64,
    /// Units issuing arithmetic each cycle across the device, where its architecture is known.
    device_lanes: Option<u64>,
}

impl Residency {
    /// The cubes of `estimate` resident on `hw` at once: as many as every limit of a worker
    /// allows — its units, its cubes, its registers and its shared memory — on every worker.
    /// Without a worker's limits, as many as fill the units the device wants in flight. `None`
    /// where the device says neither how wide it is nor how many workers it has.
    fn of(estimate: &KernelEstimate, hw: &Hardware, limits: Option<WorkerLimits>) -> Option<Self> {
        let units = u64::from(estimate.cube.units.max(1));
        let worker_count = hw
            .properties
            .hardware
            .num_streaming_multiprocessors
            .map(|count| u64::from(count).max(1));
        let Some((limits, worker_count)) = limits.zip(worker_count) else {
            let device_cubes = (u64::from(hw.units_to_fill()?) / units).max(1);
            let worker_count = worker_count.unwrap_or(1);
            return Some(Self {
                worker_cubes: device_cubes / worker_count,
                device_cubes,
                worker_count,
                device_lanes: None,
            });
        };
        // What a unit holds past the registers it addresses spills to memory, not the file.
        let registers = estimate.work.map_or(0, |work| {
            u64::from(work.registers.min(UnitWork::ADDRESSED_REGISTERS))
        });
        let shared = estimate.cube.shared_memory as u64;
        let worker_cubes = [
            u64::from(limits.units_count) / units,
            u64::from(limits.cubes_count),
            u64::from(limits.registers_count)
                .checked_div(registers * units)
                .unwrap_or(u64::MAX),
            (limits.shared_memory_bytes as u64)
                .checked_div(shared)
                .unwrap_or(u64::MAX),
        ]
        .into_iter()
        .min()
        .unwrap_or(1)
        .max(1);
        Some(Self {
            worker_cubes,
            device_cubes: worker_cubes * worker_count,
            worker_count,
            device_lanes: Some(u64::from(limits.lanes_count) * worker_count),
        })
    }

    /// The share of the device's lanes `active` cubes of `units` units keep issuing, one where
    /// the architecture is not known.
    fn lanes_filled(&self, active: f64, units: u32) -> f64 {
        self.device_lanes.map_or(1.0, |lanes| {
            (active * f64::from(units.max(1)) / lanes as f64).clamp(f64::MIN_POSITIVE, 1.0)
        })
    }

    /// A worker holds as many of the `cubes` as reside on it, or the fewer a grid spread over
    /// every worker leaves it: a grid of one cube a worker interleaves nothing but its own stages
    /// under `pipelining`. A grid the workers do not divide counts the most cubes any worker is
    /// given: those workers finish last.
    fn streams(&self, cubes: u64, pipelining: Pipelining) -> u64 {
        let held = cubes
            .div_ceil(self.worker_count)
            .clamp(1, self.worker_cubes.max(1));
        held * stages_in_flight(pipelining)
    }

    /// How much longer `cubes` take than whole waves of resident cubes would: the slots of
    /// every wave they take, over the cubes themselves.
    fn last_wave_stretch(&self, cubes: u64) -> f64 {
        let wave = self.device_cubes.max(1);
        let cubes = cubes.max(wave);
        (cubes.div_ceil(wave) * wave) as f64 / cubes as f64
    }
}

/// The stages `pipelining` keeps in flight at once, the one computed included: one at least, as
/// every kernel walks at least the stage it computes.
fn stages_in_flight(pipelining: Pipelining) -> u64 {
    pipelining.stage_count().max(1) as u64
}

/// The share of the bandwidth reads `in_flight` bytes at once reach: the bytes in flight over
/// those it takes to cover the memory's latency, which is what the units `hw` wants in flight
/// ([`Hardware::units_to_fill`]) each holding its widest load. One where the device says
/// nothing of its width, or nothing is read.
fn latency_hidden(in_flight: f64, hw: &Hardware) -> f64 {
    let load_bytes = f64::from(hw.properties.hardware.load_width / 8);
    let needed = hw
        .units_to_fill()
        .map(|units| f64::from(units) * load_bytes)
        .filter(|needed| *needed > 0.0 && in_flight > 0.0);
    needed.map_or(1.0, |needed| {
        (in_flight / needed).clamp(f64::MIN_POSITIVE, 1.0)
    })
}

/// `amount` at `per_s`, through cubecl's own reading of a peak: `None` for one it does not
/// measure.
fn time_at(amount: f64, per_s: f64) -> Option<Duration> {
    ResourceBound {
        amount: amount as usize,
        peak_per_s: per_s,
    }
    .time_at_peak()
}

/// [`time_at`] for an amount that may be nothing: no time whatever the rate, where `time_at`
/// would read an unmeasured peak as no time to give.
fn optional_time(amount: f64, per_s: f64) -> Option<Duration> {
    match amount > 0.0 {
        true => time_at(amount, per_s),
        false => Some(Duration::ZERO),
    }
}

/// Memory and concurrent cache traffic of a kernel whose read streams declare cross-cube sharing.
#[derive(Debug, Clone, Copy)]
struct SharedReadTraffic {
    /// Bytes fetched from memory across the whole grid.
    memory_bytes: f64,
    /// Bytes served concurrently from cache across the whole grid.
    concurrent_cache_bytes: f64,
    /// Distinct memory bytes in flight across the active wave.
    in_flight_bytes: f64,
}

/// Whether any read stream declares sharing across multiple cubes.
fn has_shared_reads(reads: &[GlobalStream]) -> bool {
    reads.iter().any(|stream| stream.sharing.is_shared())
}

/// Bytes one stage of the active wave keeps live across all read streams, counting each
/// wave-coherent shared stream once per sharing group.
fn concurrent_stage_working_set(
    staging: &CubeStaging,
    active: f64,
    device_cubes: u64,
    transaction: usize,
) -> f64 {
    let stages = staging.stages.max(1) as f64;
    let in_flight_stages = stages_in_flight(staging.pipelining) as f64;
    staging
        .reads
        .iter()
        .map(|stream| {
            let stage_bytes = transacted_stream(stream, transaction) / stages * in_flight_stages;
            let unique_active = match stream.sharing.is_shared()
                && stream.sharing.span_cubes_count <= device_cubes
            {
                true => (active / stream.sharing.cubes_count as f64).max(1.0),
                false => active,
            };
            unique_active * stage_bytes
        })
        .sum()
}

/// Split a staging's reads and writes into memory traffic and wave-coherent cache traffic: a
/// shared stream whose sharing cubes fit inside one resident wave (`span_cubes_count <=
/// device_cubes`) and whose wave's concurrent stage working set fits inside the last-level cache
/// charges memory once and the rest to cache; otherwise every cube's read charges memory.
fn shared_read_traffic(
    staging: &CubeStaging,
    cubes: u64,
    active: f64,
    device_cubes: u64,
    hw: &Hardware,
) -> SharedReadTraffic {
    let transaction = hw.transaction_bytes();
    let stages = staging.stages.max(1) as f64;
    let in_flight_stages = stages_in_flight(staging.pipelining) as f64;
    let working_set = concurrent_stage_working_set(staging, active, device_cubes, transaction);
    let fits_in_cache = hw
        .properties
        .hardware
        .last_level_cache_size
        .is_none_or(|cache_bytes| working_set <= cache_bytes as f64);

    let mut memory_per_cube = transacted_bytes(&staging.writes, transaction);
    let mut cache_per_cube = 0.0;
    let mut read_memory_per_cube = 0.0;
    for stream in &staging.reads {
        let bytes = transacted_stream(stream, transaction);
        let coherent = fits_in_cache
            && stream.sharing.is_shared()
            && stream.sharing.span_cubes_count <= device_cubes;
        let unique = match coherent {
            true => bytes / stream.sharing.cubes_count as f64,
            false => bytes,
        };
        read_memory_per_cube += unique;
        memory_per_cube += unique;
        cache_per_cube += bytes - unique;
    }
    SharedReadTraffic {
        memory_bytes: cubes as f64 * memory_per_cube,
        concurrent_cache_bytes: cubes as f64 * cache_per_cube,
        in_flight_bytes: active * (read_memory_per_cube / stages) * in_flight_stages,
    }
}

/// Bytes one stream moves in whole transactions of `transaction` bytes.
fn transacted_stream(stream: &GlobalStream, transaction: usize) -> f64 {
    let run = stream.run_bytes.max(1);
    stream.bytes as f64 * (run.div_ceil(transaction) * transaction) as f64 / run as f64
}

/// Bytes `streams` move in whole transactions of `transaction` bytes: each run rounded up to the
/// transactions it touches.
fn transacted_bytes(streams: &[GlobalStream], transaction: usize) -> f64 {
    streams
        .iter()
        .map(|stream| transacted_stream(stream, transaction))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::tile::launch::{CopyEngine, MoveFill};
    use cubek::std::devices;
    use cubek::std::microkernel::{CubeFootprint, CubeStaging, UnitWork};

    /// One byte a nanosecond and one operation a nanosecond, with a launch that costs nothing:
    /// a prediction reads in nanoseconds.
    const PEAKS: Peaks = Peaks {
        memory_bytes_per_s: 1e9,
        cache_bytes_per_s: 4e9,
        shared_bytes_per_s: 8e9,
        vector_ops_per_s: 1e9,
        matrix_ops_per_s: None,
        launch_overhead: Duration::ZERO,
    };

    /// A problem whose own bytes are as many as any kernel requests: every byte comes from
    /// memory.
    const ANY_DEMAND: Work = Work {
        compute_ops: 0,
        bytes: usize::MAX,
    };

    /// A worker holding 1024 units in at most 8 cubes, 64K registers, 64 KB of shared memory,
    /// 64 lanes.
    const LIMITS: WorkerLimits = WorkerLimits {
        units_count: 1024,
        cubes_count: 8,
        registers_count: 64 * 1024,
        shared_memory_bytes: 64 * 1024,
        lanes_count: 64,
    };

    /// A kernel of `cubes` cubes of 128 units, each reading `bytes` in full transactions, in
    /// one stage it holds alone, and computing nothing.
    fn reading(cubes: u64, bytes: u64) -> KernelEstimate {
        KernelEstimate {
            cubes: Some(cubes),
            cube: CubeFootprint {
                units: 128,
                shared_memory: 0,
            },
            demand: None,
            staging: Some(CubeStaging {
                operations: 0.0,
                reads: vec![GlobalStream::unshared(bytes, 1024)],
                writes: Vec::new(),
                stages: 1,
                slot_count: 1,
                drain_atomics: 0,
                shared_reads: 0,
                shared_writes: 0,
                pipelining: Pipelining::SINGLE,
                engine: CopyEngine::Units,
                fill: MoveFill::AsStored,
            }),
            work: Some(UnitWork {
                instruction: ArithmeticInstruction::Vector,
                registers: 16,
            }),
        }
    }

    /// Bytes a cube must read for the resident cubes of [`reading`] to hide the latency of a
    /// strix halo: what its wanted units each hold of their widest load, shared by every cube
    /// resident under [`LIMITS`].
    fn hiding_bytes(hw: &Hardware) -> u64 {
        let needed = u64::from(hw.units_to_fill().unwrap())
            * u64::from(hw.properties.hardware.load_width / 8);
        let resident = 8 * u64::from(
            hw.properties
                .hardware
                .num_streaming_multiprocessors
                .unwrap(),
        );
        needed.div_ceil(resident)
    }

    fn time(estimate: &KernelEstimate) -> Duration {
        let hw = devices::strix_halo();
        PEAKS
            .predict(estimate, ANY_DEMAND, &hw, Some(LIMITS))
            .expect("timed")
            .time()
    }

    /// `actual` within a percent of `expected`: a prediction is a float divided into a
    /// duration, and rounding the bytes a cube reads moves it by a little.
    fn assert_close(actual: Duration, expected: Duration) {
        let ratio = actual.as_secs_f64() / expected.as_secs_f64();
        assert!(
            (ratio - 1.0).abs() < 0.01,
            "{actual:?} against {expected:?}"
        );
    }

    /// Cubes that fill every worker and hide the latency read at the bandwidth.
    #[test]
    fn a_full_device_hiding_its_latency_reads_at_the_bandwidth() {
        let hw = devices::strix_halo();
        let bytes = hiding_bytes(&hw);
        let cubes = 8 * 40;
        assert_close(
            time(&reading(cubes, bytes)),
            Duration::from_nanos(cubes * bytes),
        );
    }

    /// Too few bytes in flight leave the bus idle while the reads wait: half of them, half the
    /// bandwidth.
    #[test]
    fn too_few_reads_in_flight_reach_part_of_the_bandwidth() {
        let hw = devices::strix_halo();
        let bytes = hiding_bytes(&hw) / 2;
        let cubes = 8 * 40;
        assert_close(
            time(&reading(cubes, bytes)),
            Duration::from_nanos(2 * cubes * bytes),
        );
    }

    /// A cube holding a second stage of the same reads has twice the bytes in flight.
    #[test]
    fn stages_in_flight_hide_latency() {
        let hw = devices::strix_halo();
        let bytes = hiding_bytes(&hw);
        let mut staged = reading(8 * 40, bytes);
        let staging = staged.staging.as_mut().unwrap();
        staging.stages = 2;
        let single = time(&staged);
        let staging = staged.staging.as_mut().unwrap();
        staging.pipelining = Pipelining::DOUBLE;
        staging.slot_count = 2;
        assert_close(time(&staged) * 2, single);
    }

    /// Shared memory a cube holds past a worker's share leaves fewer cubes resident, and so
    /// fewer reads in flight.
    #[test]
    fn shared_memory_limits_the_cubes_resident() {
        let hw = devices::strix_halo();
        let bytes = hiding_bytes(&hw);
        let free = reading(8 * 40, bytes);
        let mut staged = free.clone();
        staged.cube.shared_memory = LIMITS.shared_memory_bytes / 4;
        assert_close(time(&staged), time(&free) * 2);
    }

    /// Registers a cube's units hold past a worker's file leave fewer cubes resident.
    #[test]
    fn registers_limit_the_cubes_resident() {
        let hw = devices::strix_halo();
        let bytes = hiding_bytes(&hw);
        let free = reading(8 * 40, bytes);
        let mut heavy = free.clone();
        // 128 units of 128 registers fill a quarter of the file: four cubes a worker.
        heavy.work.as_mut().unwrap().registers = 128;
        assert_close(time(&heavy), time(&free) * 2);
    }

    /// A run shorter than a transaction pays the whole transaction.
    #[test]
    fn a_short_run_moves_whole_transactions() {
        let hw = devices::strix_halo();
        let bytes = hiding_bytes(&hw) * 4;
        let whole = reading(8 * 40, bytes);
        let mut short = whole.clone();
        short.staging.as_mut().unwrap().reads[0].run_bytes = hw.transaction_bytes() / 4;
        assert_close(time(&short), time(&whole) * 4);
    }

    /// `cubes` computing `operations` each and reading nothing.
    fn computing(cubes: u64, operations: f64) -> KernelEstimate {
        let mut kernel = reading(cubes, 0);
        kernel.staging.as_mut().unwrap().operations = operations;
        kernel
    }

    /// Arithmetic one cube past a whole wave of resident cubes takes a second wave.
    #[test]
    fn arithmetic_past_a_wave_takes_the_next_one() {
        let wave = 8 * 40;
        assert_close(
            time(&computing(wave + 1, 4096.0)),
            time(&computing(2 * wave, 4096.0)),
        );
    }

    /// Traffic one cube past a whole wave costs that cube's bytes alone: the short last wave
    /// shares the whole bandwidth.
    #[test]
    fn traffic_past_a_wave_costs_its_own_bytes() {
        let hw = devices::strix_halo();
        let bytes = hiding_bytes(&hw);
        let wave = 8 * 40;
        assert_close(
            time(&reading(wave + 1, bytes)),
            Duration::from_nanos((wave + 1) * bytes),
        );
    }

    /// A worker holding a single cube of a single stage cannot overlap its reads with its
    /// arithmetic: the two add up. Eight cubes a worker overlap them: each cube reads enough
    /// that one a worker already reaches the whole bandwidth and fills the lanes, so the two
    /// differ in the streams a worker interleaves alone.
    #[test]
    fn one_cube_of_one_stage_adds_traffic_and_arithmetic() {
        let hw = devices::strix_halo();
        let alone = WorkerLimits {
            cubes_count: 1,
            ..LIMITS
        };
        let predicted = |kernel: &KernelEstimate, limits: WorkerLimits| {
            PEAKS
                .predict(kernel, ANY_DEMAND, &hw, Some(limits))
                .expect("timed")
                .time()
        };
        let cubes = 8 * 40;
        let bytes = 8 * hiding_bytes(&hw);
        let mut kernel = reading(cubes, bytes);
        kernel.staging.as_mut().unwrap().operations = bytes as f64;
        let traffic_only = predicted(&reading(cubes, bytes), alone);
        let compute_only = predicted(&computing(cubes, bytes as f64), alone);
        let both = predicted(&kernel, alone);
        assert_close(both, traffic_only + compute_only);
        assert!(predicted(&kernel, LIMITS) < both);
    }

    /// Every part overlaps the others across the streams a worker interleaves, as far as its
    /// loads let them: one stream adds them; four, of loads that hide everything, leave a quarter
    /// of the parts under the slowest unhidden, and of loads that hide a third, three quarters.
    #[test]
    fn the_parts_under_the_slowest_hide_across_streams_as_the_loads_let_them() {
        let micros = Duration::from_micros;
        let prediction = |streams, overlap| Prediction {
            memory: micros(400),
            cache: micros(100),
            shared: micros(100),
            compute: micros(200),
            launch_overhead: Duration::ZERO,
            streams,
            overlap,
            bandwidth_share: 1.0,
            lanes_filled: 1.0,
            worker_cubes: streams,
            device_cubes: streams,
        };
        assert_eq!(prediction(1, 1.0).time(), micros(800));
        assert_eq!(prediction(4, 1.0).time(), micros(500));
        assert_eq!(prediction(4, 1.0 / 3.0).time(), micros(700));
        assert_eq!(prediction(4, 0.0).time(), micros(800));
    }

    /// A grid of fewer cubes than reside on the device leaves each worker only the cubes spread
    /// to it, and only those interleave: one cube a worker, of one stage, is one stream; one cube
    /// more counts the two the most loaded worker is given; a grid past the eight cubes resident
    /// on a worker under [`LIMITS`] adds none.
    #[test]
    fn a_worker_interleaves_only_the_cubes_the_grid_gives_it() {
        let hw = devices::strix_halo();
        let workers = u64::from(
            hw.properties
                .hardware
                .num_streaming_multiprocessors
                .unwrap(),
        );
        let streams = |cubes| {
            PEAKS
                .predict(&reading(cubes, 1024), ANY_DEMAND, &hw, Some(LIMITS))
                .expect("timed")
                .streams
        };
        assert_eq!(streams(workers), 1);
        assert_eq!(streams(workers + 1), 2);
        assert_eq!(streams(8 * workers), 8);
        assert_eq!(streams(16 * workers), 8);
    }

    /// Drain atomics serialize their plane, so they cost arithmetic as a plane's worth each.
    #[test]
    fn drain_atomics_cost_a_plane_each() {
        let mut atomics = reading(8 * 40, 0);
        atomics.staging.as_mut().unwrap().drain_atomics = 1024;
        let mut plain = reading(8 * 40, 0);
        let plane = f64::from(devices::strix_halo().properties.hardware.plane_size_max);
        plain.staging.as_mut().unwrap().operations = 1024.0 * plane;
        assert_close(time(&atomics), time(&plain));
    }

    /// What cubes request past the problem's own bytes is read again from the cache, at its
    /// bandwidth: a quarter of the requests from memory, the rest four times as fast.
    #[test]
    fn reads_past_the_problems_bytes_come_from_the_cache() {
        let hw = devices::strix_halo();
        let bytes = hiding_bytes(&hw);
        let cubes = 8 * 40;
        let requested = cubes * bytes;
        let demand = Work {
            compute_ops: 0,
            bytes: (requested / 4) as usize,
        };
        let predicted = PEAKS
            .predict(&reading(cubes, bytes), demand, &hw, Some(LIMITS))
            .unwrap();
        assert_close(predicted.memory, Duration::from_nanos(requested / 4));
        assert_close(predicted.cache, Duration::from_nanos(requested * 3 / 4 / 4));
    }

    /// What a cube stages moves through shared memory at its bandwidth, and bounds the cube
    /// alongside its traffic and arithmetic.
    #[test]
    fn staging_moves_through_shared_memory() {
        let mut staged = computing(8 * 40, 0.0);
        let staging = staged.staging.as_mut().unwrap();
        staging.shared_reads = 6000;
        staging.shared_writes = 2000;
        // 8000 bytes a cube at 8 bytes a nanosecond.
        assert_close(time(&staged), Duration::from_nanos(8 * 40 * 1000));
    }

    /// On a worker holding one cube of one stage, nothing interleaves with its own work: its
    /// arithmetic and its staging add up.
    #[test]
    fn one_stream_adds_a_workers_own_work() {
        let alone = WorkerLimits {
            cubes_count: 1,
            ..LIMITS
        };
        let hw = devices::strix_halo();
        let prediction = |kernel: &KernelEstimate| {
            (PEAKS.predict(kernel, ANY_DEMAND, &hw, Some(alone)))
                .unwrap()
                .time()
        };
        let arithmetic = computing(8 * 40, 1000.0);
        let mut both = arithmetic.clone();
        both.staging.as_mut().unwrap().shared_reads = 8000;
        // 8000 staged bytes a cube take as long as its 1000 operations: twice the arithmetic.
        let alone_time = prediction(&arithmetic);
        assert_close(prediction(&both), alone_time * 2 - PEAKS.launch_overhead);
    }

    /// Work on a matrix instruction the peaks hold no rate for predicts nothing.
    #[test]
    fn a_matrix_instruction_without_its_peak_predicts_nothing() {
        let hw = devices::strix_halo();
        let mut matrix = reading(8 * 40, 1024);
        matrix.work.as_mut().unwrap().instruction = ArithmeticInstruction::Matrix;
        assert_eq!(PEAKS.predict(&matrix, ANY_DEMAND, &hw, Some(LIMITS)), None);
    }

    /// A peak the device did not measure places the candidate below every timed one.
    #[test]
    fn an_unmeasured_peak_is_unpredicted() {
        let hw = devices::strix_halo();
        let unmeasured = Peaks {
            memory_bytes_per_s: 0.0,
            cache_bytes_per_s: 0.0,
            shared_bytes_per_s: 0.0,
            vector_ops_per_s: 0.0,
            matrix_ops_per_s: None,
            launch_overhead: Duration::ZERO,
        };
        let demand = Work {
            compute_ops: 0,
            bytes: 1024,
        };
        assert_eq!(
            unmeasured.priority_of(&reading(1, 1024), demand, &hw),
            CandidatePriority::UNPREDICTED
        );
    }

    /// The floor is the slower resource at the fastest instruction, and a launch.
    #[test]
    fn the_floor_is_the_slower_resource_and_a_launch() {
        let peaks = Peaks {
            matrix_ops_per_s: Some(3e9),
            launch_overhead: Duration::from_nanos(5),
            ..PEAKS
        };
        let demand = Work {
            compute_ops: 900,
            bytes: 200,
        };
        assert_close(peaks.floor_of(demand).unwrap(), Duration::from_nanos(305));
    }

    /// A shared stream whose sharing cubes fit in one wave and whose concurrent stage working set
    /// fits in the last-level cache charges memory once and runs the remaining reads concurrently
    /// on the cache bus: at sharing=2 with a 4x faster cache it stays memory-bound, while at
    /// sharing=8 (7x cache reads against 4x cache bandwidth) it becomes cache-bound.
    #[test]
    fn wave_coherent_shared_reads_charge_memory_once_and_bound_by_cache_when_heavy() {
        use cubek::std::microkernel::StreamSharing;

        let hw = devices::rtx_pro_6000();
        let limits = LIMITS;
        let shared = |sharing: u64, cubes: u64| {
            let mut kernel = reading(cubes, 2 * 1024 * 1024);
            let staging = kernel.staging.as_mut().unwrap();
            staging.stages = 128;
            staging.reads[0].sharing = StreamSharing::new(sharing, sharing);
            kernel
        };

        let unshared = PEAKS
            .predict(&shared(1, 256), ANY_DEMAND, &hw, Some(limits))
            .expect("unshared");
        let pair = PEAKS
            .predict(&shared(2, 512), ANY_DEMAND, &hw, Some(limits))
            .expect("pair");
        let heavy = PEAKS
            .predict(&shared(8, 2048), ANY_DEMAND, &hw, Some(limits))
            .expect("heavy");

        assert_close(pair.memory, unshared.memory);
        assert_eq!(pair.cache, Duration::ZERO);
        // 2048 cubes * 2 MiB * (7/8) / 4 B/ns = 896 MiB ns, vs 512 MiB ns DRAM -> 1.75x slower.
        assert_close(heavy.memory, unshared.memory.mul_f64(7.0 / 4.0));
    }

    /// A shared stream whose sharing cubes span past one resident wave falls back to full memory
    /// traffic.
    #[test]
    fn out_of_wave_shared_reads_charge_full_memory() {
        use cubek::std::microkernel::StreamSharing;

        let hw = devices::rtx_pro_6000();
        let limits = LIMITS;
        let mut kernel = reading(512, 2 * 1024 * 1024);
        let device_cubes = Residency::of(&kernel, &hw, Some(limits))
            .expect("residency")
            .device_cubes;
        let staging = kernel.staging.as_mut().unwrap();
        staging.stages = 128;
        staging.reads[0].sharing = StreamSharing::new(2, device_cubes + 1);

        let predicted = PEAKS
            .predict(&kernel, ANY_DEMAND, &hw, Some(limits))
            .expect("predicted");
        assert_close(
            predicted.memory,
            Duration::from_nanos(512 * 2 * 1024 * 1024),
        );
    }

    /// A shared stream whose concurrent stage working set exceeds the last-level cache falls back
    /// to full memory traffic.
    #[test]
    fn shared_reads_exceeding_last_level_cache_charge_full_memory() {
        use cubek::std::microkernel::StreamSharing;

        let hw = devices::rtx_pro_6000();
        let limits = LIMITS;
        let mut kernel = reading(512, 2 * 1024 * 1024);
        let staging = kernel.staging.as_mut().unwrap();
        // One stage holds the entire 2 MiB per cube -> 256 distinct copies = 512 MiB > 128 MiB L2.
        staging.stages = 1;
        staging.reads[0].sharing = StreamSharing::new(2, 2);

        let predicted = PEAKS
            .predict(&kernel, ANY_DEMAND, &hw, Some(limits))
            .expect("predicted");
        assert_close(
            predicted.memory,
            Duration::from_nanos(512 * 2 * 1024 * 1024),
        );
    }

    /// `reread_footprint` of a shared streaming kernel is one stage of the active wave rather than
    /// the whole walk, so cache bandwidth is probed at L2 rather than DRAM.
    #[test]
    fn shared_reread_footprint_is_one_concurrent_stage() {
        use cubek::std::microkernel::StreamSharing;

        let hw = devices::rtx_pro_6000();
        let mut kernel = reading(512, 2 * 1024 * 1024);
        let staging = kernel.staging.as_mut().unwrap();
        staging.stages = 128;
        staging.reads[0].sharing = StreamSharing::new(2, 2);

        let footprint = Peaks::reread_footprint(&kernel, ANY_DEMAND, &hw);
        // 512 active cubes / 2 sharing * (2 MiB / 128 stages) = 4 MiB.
        assert_eq!(footprint, 4 * 1024 * 1024);
    }
}
