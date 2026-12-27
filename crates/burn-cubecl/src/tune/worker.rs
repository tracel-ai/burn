//! What one worker of a device holds at once ([`WorkerLimits`]): the facts a prediction needs to
//! know how many cubes run side by side, which no runtime reports.

use cubek::std::Hardware;
use cubek::std::microkernel::{ArithmeticInstruction, UnitWork};

/// What one worker holds at once — one of the `num_streaming_multiprocessors` its runtime
/// reports, whatever the vendor calls it — and how many units issue arithmetic on it each cycle.
///
/// No runtime reports these, so they are read off the architecture the device compiles for: a
/// table of the ones this crate has numbers for, and nothing for any other. A prediction made
/// without them knows only what the runtime reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerLimits {
    /// Units resident at once.
    pub units_count: u32,
    /// Cubes resident at once, whatever their size.
    pub cubes_count: u32,
    /// 32-bit registers its units share.
    pub registers_count: u32,
    /// Shared memory its cubes share.
    pub shared_memory_bytes: usize,
    /// Units that issue vector arithmetic each cycle.
    pub lanes_count: u32,
    /// 32-bit registers a unit keeps its work in before the compiler spills the rest to memory,
    /// where that compiler reports no spill: a race then has only its estimate to tell a spilling
    /// kernel by. `None` where the compiler reports what it spills.
    pub unreported_spill_registers_count: Option<u32>,
}

impl WorkerLimits {
    /// The limits of a worker of `hw`'s architecture, read off the target it compiles for, or
    /// `None` for an architecture this table has no numbers for.
    pub fn of(hw: &Hardware) -> Option<Self> {
        Self::of_target(&hw.properties.identity.fingerprint)
    }

    /// How many times longer than its estimate predicts a kernel of `work` runs for the registers
    /// it spills unreported: every spilled one goes through memory at every step, so its time grows
    /// with them, and one where they fit or where the compiler reports the spill. A kernel on a
    /// matrix instruction walks shared memory, not the registers it holds beside it, and is left as
    /// predicted.
    pub fn unreported_spill_slowdown(&self, work: UnitWork) -> f64 {
        // Both measured on an M2 Pro: the addresses and loop state the compiler keeps beside what a
        // microkernel counts, and the spilled registers that cost a kernel its own time again.
        const ADDRESSING_REGISTERS_COUNT: u32 = 40;
        const SPILLED_REGISTERS_PER_SLOWDOWN: f64 = 12.0;
        match (self.unreported_spill_registers_count, work.instruction) {
            (Some(held), ArithmeticInstruction::Vector) => {
                let spilled = (work.registers + ADDRESSING_REGISTERS_COUNT).saturating_sub(held);
                1.0 + f64::from(spilled) / SPILLED_REGISTERS_PER_SLOWDOWN
            }
            _ => 1.0,
        }
    }
}

impl WorkerLimits {
    /// The limits for the compile target `fingerprint` names (`hip-kernel_gfx1151`, `ptx_sm90`,
    /// `ptx_sm121a`, `msl_Apple M2 Pro`).
    fn of_target(fingerprint: &str) -> Option<Self> {
        if let Some(arch) = fingerprint.strip_prefix("hip-kernel_gfx11") {
            return Some(Self::rdna3(arch));
        }
        if fingerprint.starts_with("hip-kernel_gfx120") {
            return Some(Self::rdna4());
        }
        if fingerprint.starts_with("msl_Apple M") {
            return Some(Self::apple_silicon());
        }
        let sm: u32 = fingerprint
            .strip_prefix("ptx_sm")?
            .trim_end_matches(|c: char| c.is_ascii_alphabetic())
            .parse()
            .ok()?;
        Self::nvidia(sm)
    }

    /// An Apple Silicon GPU core (`msl_Apple M*`): 1024 resident threads across 32-wide SIMD
    /// groups, 32 KiB of threadgroup memory, 256 KiB of 32-bit registers and 128 FP32 ALU lanes.
    /// A thread addresses 128 of the registers, and Metal says nothing of what it spills past them.
    fn apple_silicon() -> Self {
        Self {
            units_count: 1024,
            cubes_count: 32,
            registers_count: 64 * 1024,
            shared_memory_bytes: 32 * 1024,
            lanes_count: 128,
            unreported_spill_registers_count: Some(128),
        }
    }

    /// An RDNA3 or RDNA3.5 work-group processor, the worker HIP counts. The register file is 1536
    /// registers a lane on Navi 31 and 32 (`gfx1100`, `gfx1101`), 1024 on the rest.
    fn rdna3(arch: &str) -> Self {
        let registers_per_lane = match arch.starts_with("00") || arch.starts_with("01") {
            true => 1536,
            false => 1024,
        };
        Self::work_group_processor(registers_per_lane)
    }

    /// An RDNA4 work-group processor (`gfx1200`, `gfx1201`), laid out as Navi 31's: 768 KiB of
    /// registers and 128 KiB of LDS a work-group processor, as AMD's GPU specifications list them.
    fn rdna4() -> Self {
        Self::work_group_processor(1536)
    }

    /// A work-group processor of two compute units of two wave32 SIMDs each, sixteen waves a
    /// SIMD, 64 KB of LDS a compute unit, and `registers_per_lane` registers a lane of a SIMD.
    fn work_group_processor(registers_per_lane: u32) -> Self {
        const SIMDS: u32 = 4;
        const WAVE: u32 = 32;
        Self {
            units_count: SIMDS * 16 * WAVE,
            cubes_count: 32,
            registers_count: SIMDS * registers_per_lane * WAVE,
            shared_memory_bytes: 128 * 1024,
            lanes_count: SIMDS * WAVE,
            unreported_spill_registers_count: None,
        }
    }

    /// An NVIDIA streaming multiprocessor of compute capability `sm`, as the CUDA occupancy
    /// tables state it, or `None` for one they are not written down for here.
    fn nvidia(sm: u32) -> Option<Self> {
        let (units_count, cubes_count, shared_kb, lanes_count) = match sm {
            80 => (2048, 32, 164, 64),
            86 | 87 => (1536, 16, 100, 128),
            89 => (1536, 24, 100, 128),
            90 | 100 => (2048, 32, 228, 128),
            120 | 121 => (1536, 24, 100, 128),
            _ => return None,
        };
        Some(Self {
            units_count,
            cubes_count,
            registers_count: 64 * 1024,
            shared_memory_bytes: shared_kb * 1024,
            lanes_count,
            unreported_spill_registers_count: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rdna3_is_read_off_the_hip_target() {
        let halo = WorkerLimits::of_target("hip-kernel_gfx1151").expect("rdna3.5");
        let navi31 = WorkerLimits::of_target("hip-kernel_gfx1100").expect("rdna3");
        assert_eq!(halo.units_count, 2048);
        assert!(navi31.registers_count > halo.registers_count);
    }

    #[test]
    fn rdna4_is_read_off_the_hip_target() {
        let navi31 = WorkerLimits::of_target("hip-kernel_gfx1100");
        assert_eq!(WorkerLimits::of_target("hip-kernel_gfx1200"), navi31);
        assert_eq!(WorkerLimits::of_target("hip-kernel_gfx1201"), navi31);
    }

    #[test]
    fn nvidia_is_read_off_the_ptx_target() {
        assert_eq!(
            WorkerLimits::of_target("ptx_sm90").map(|limits| limits.units_count),
            Some(2048)
        );
        assert_eq!(
            WorkerLimits::of_target("ptx_sm86").map(|limits| limits.cubes_count),
            Some(16)
        );
        assert_eq!(
            WorkerLimits::of_target("ptx_sm90a").map(|limits| limits.units_count),
            Some(2048)
        );
        assert_eq!(
            WorkerLimits::of_target("ptx_sm100a").map(|limits| limits.shared_memory_bytes),
            Some(228 * 1024)
        );
        assert_eq!(
            WorkerLimits::of_target("ptx_sm121a").map(|limits| limits.cubes_count),
            Some(24)
        );
    }

    #[test]
    fn apple_silicon_is_read_off_the_msl_target() {
        let m2 = WorkerLimits::of_target("msl_Apple M2 Pro").expect("apple silicon");
        assert_eq!(m2.units_count, 1024);
        assert_eq!(m2.shared_memory_bytes, 32 * 1024);
        assert_eq!(m2.lanes_count, 128);
    }

    /// Only a compiler that says nothing of its spills has them read off the estimate, and only
    /// for a kernel whose arithmetic walks registers.
    #[test]
    fn a_spill_slows_a_kernel_only_where_its_compiler_reports_none() {
        let work = |instruction, registers| UnitWork {
            instruction,
            registers,
        };
        let slowdown = |target, work| {
            WorkerLimits::of_target(target)
                .expect("a known architecture")
                .unreported_spill_slowdown(work)
        };
        let spilling = work(ArithmeticInstruction::Vector, 100);

        assert_eq!(slowdown("msl_Apple M2 Pro", spilling), 2.0);
        assert_eq!(slowdown("ptx_sm90", spilling), 1.0);
        assert_eq!(slowdown("hip-kernel_gfx1200", spilling), 1.0);

        let fitting = work(ArithmeticInstruction::Vector, 88);
        assert_eq!(slowdown("msl_Apple M2 Pro", fitting), 1.0);
        let staged = work(ArithmeticInstruction::Matrix, 100);
        assert_eq!(slowdown("msl_Apple M2 Pro", staged), 1.0);
    }

    #[test]
    fn an_architecture_without_numbers_has_no_limits() {
        assert_eq!(WorkerLimits::of_target("ptx_sm75"), None);
        assert_eq!(WorkerLimits::of_target("hip-kernel_gfx942"), None);
        assert_eq!(WorkerLimits::of_target("spirv"), None);
    }
}
