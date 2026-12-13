//! What a device can do at best: the ceilings a component's [`Bounds`](crate::Bounds) are
//! divided by.

use burn_tensor::quantization::QuantValue;
use burn_tensor::{FloatDType, MatmulTile, MemoryAccess, PeakKey};
use serde::{Deserialize, Serialize};

/// A device's practical peaks, measured by saturating probe kernels.
///
/// Every ratio a report prints shares these denominators, so one bad reading invalidates all of
/// them at once. A probe can fail without erroring and return a small positive number, so a
/// scorer divides by [`trusted`](Self::trusted), never by the raw readings, and a report says
/// what [`findings`](Self::findings) found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Peaks {
    /// Copy bandwidth, bytes/s: every byte read and written back. The ceiling for traffic split
    /// evenly between the two directions, and the fallback denominator where a device reports no
    /// per-direction ceilings.
    pub copy_bytes_per_s: Option<f64>,
    /// Read bandwidth, bytes/s.
    ///
    /// A component's reads are charged at this and its writes at
    /// [`write_bytes_per_s`](Self::write_bytes_per_s), because the two differ: a bus pays to
    /// switch direction, and a store to a line the cache does not hold reads it first. A
    /// read-only stream legitimately runs above the copy ceiling.
    pub read_bytes_per_s: Option<f64>,
    /// Write bandwidth, bytes/s, in the bytes a kernel stores. See
    /// [`read_bytes_per_s`](Self::read_bytes_per_s).
    pub write_bytes_per_s: Option<f64>,
    /// The arithmetic peak, where the device has one.
    pub flops: Option<ComputePeak>,
    /// Block-scaled FP4 matrix peak, FLOP/s at 2 per multiply-add, where the device implements
    /// block-scaled FP4 matrix instructions.
    pub block_scaled_fp4_flops_per_s: Option<f64>,
    /// Seconds one kernel launch takes on the device, launched back to back: the least any
    /// kernel costs, whatever it moves.
    ///
    /// The bandwidth and arithmetic ceilings say nothing about a kernel that moves a few
    /// kilobytes. On an RTX PRO 6000 a norm over one token's hidden state would take 0.02 µs
    /// at the read ceiling, and a launch takes 2.5. Measured so a reader can hold such a
    /// kernel to it; no floor in this crate's reports charges it.
    pub launch_seconds: Option<f64>,
}

/// An arithmetic peak and the dtype it was measured at: the tensor-core kernel for 16-bit floats,
/// plain arithmetic otherwise.
///
/// One value, because the rate means nothing without the dtype and the dtype nothing without a
/// rate.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComputePeak {
    /// FLOP/s, at 2 per multiply-add.
    pub per_s: f64,
    /// The dtype it was measured at, which should be the one the run computes in.
    pub dtype: FloatDType,
}

/// What a reader must be told about a set of peaks before its numbers mean anything. See
/// [`Peaks::findings`].
///
/// A rejection dropped a reading and the components were scored on a coarser wall; a caveat
/// kept one, because nothing in the readings says which of them is wrong.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PeakFinding {
    /// The write ceiling came in above the read one, so both were dropped and bytes fall back to
    /// the copy ceiling. A store moves at least the bytes a load does, so this is the probe
    /// counting bytes it did not pay for, such as lines still resident in cache.
    ImpossibleDirections {
        /// The read ceiling the probe reported, bytes/s.
        read_bytes_per_s: f64,
        /// The write ceiling it reported above that, bytes/s.
        write_bytes_per_s: f64,
    },
    /// The two directions predict a copy ceiling the probe did not measure. Kept and still
    /// divided by: when the three disagree, nothing in the readings says which is wrong.
    ///
    /// A copy moves half its bytes each way, so its ceiling is the harmonic mean of the two
    /// directions. Only the ratio is tested, so all three reading low in the same proportion
    /// goes unseen.
    UnpredictedCopyCeiling {
        /// What the copy probe measured, bytes/s.
        measured_bytes_per_s: f64,
        /// What the two directions predict, bytes/s: their harmonic mean.
        predicted_bytes_per_s: f64,
    },
    /// The arithmetic peak came in below the device's own copy bandwidth, so it was dropped and
    /// components are scored without the float compute ceiling. Below one FLOP per byte moved no
    /// arithmetic would ever be worth doing between two loads, and no accelerator is built that
    /// way: such a reading is the probe failing.
    ImpossibleCompute {
        /// What the compute probe reported, FLOP/s.
        flops_per_s: f64,
    },
    /// The block-scaled FP4 matrix peak came in below the device's own copy bandwidth, so it was
    /// dropped and FP4 components are scored without an FP4 compute ceiling.
    ImpossibleFp4Compute {
        /// What the block-scaled FP4 compute probe reported, FLOP/s.
        flops_per_s: f64,
    },
}

/// How far the copy ceiling may sit from what the two directions predict before
/// [`Peaks::inconsistent_ceilings`] says so.
///
/// Wide on purpose: the prediction is a two-term model of a real bus and each reading carries a
/// few percent of noise, so a tight bound would report the model's own error. On a working probe
/// set the prediction lands within a percent; the inconsistent set this exists for was 61% out.
const CEILING_TOLERANCE: f64 = 0.25;

impl Peaks {
    /// Measure `device`'s peaks, the arithmetic one at `dtype`.
    ///
    /// The probes are saturating kernels that move clocks and thermals for whatever runs after
    /// them, so measure before the run, not between its parts. The runtime keeps each value for
    /// the process, so a second call is free. A device with no probes (one whose backend runs
    /// none, or a runtime without timing) reports `None` for each.
    ///
    /// A sharded compute device of several members is probed on its lead, its first member, which
    /// stands for every member.
    ///
    /// # Assumptions
    ///
    /// The members of a sharded compute device are one hardware, so the lead's peaks are each
    /// member's. An uneven split hands the lead its largest shard, so no member has more to do.
    ///
    /// # Guarantees
    ///
    /// - The arithmetic peak is measured by the probes for `dtype`, and carries `dtype`.
    /// - A sharded compute device of several members is probed on its first member only.
    /// - A device with no probes reports `None` for every peak.
    pub fn new(device: &burn_tensor::Device, dtype: FloatDType) -> Self {
        let lead = device
            .shard_members()
            .filter(|members| members.len() > 1)
            .and_then(|members| members.into_iter().next());
        let device = lead.as_ref().unwrap_or(device);
        let memory = |access| measured(device, PeakKey::Memory(access));
        Self {
            copy_bytes_per_s: memory(MemoryAccess::Copy),
            read_bytes_per_s: memory(MemoryAccess::Read),
            write_bytes_per_s: memory(MemoryAccess::Write),
            flops: compute_keys(dtype)
                .into_iter()
                .find_map(|key| measured(device, key))
                .map(|per_s| ComputePeak { per_s, dtype }),
            block_scaled_fp4_flops_per_s: measured(device, block_scaled_fp4_key()),
            launch_seconds: measured(device, PeakKey::Launch).map(|per_s| 1.0 / per_s),
        }
    }

    /// These peaks with non-positive, non-finite, or impossible readings dropped, so a scorer
    /// falls back to a coarser wall rather than divide by a broken denominator: an impossible
    /// arithmetic peak drops that compute wall, and an impossible pair of directions leaves the
    /// copy ceiling.
    ///
    /// A merely implausible reading is kept; see [`PeakFinding::UnpredictedCopyCeiling`].
    ///
    /// # Guarantees
    ///
    /// - Every retained rate in the returned [`Peaks`] is finite and strictly positive.
    /// - When `flops` or `block_scaled_fp4_flops_per_s` falls below `copy_bytes_per_s`, that
    ///   compute field is cleared independently.
    /// - When `write_bytes_per_s > read_bytes_per_s`, both directional ceilings are cleared.
    pub fn trusted(self) -> Self {
        let cleaned = self.cleaned();
        let trusted = Self {
            flops: unless_rejected(cleaned.flops, cleaned.rejected_compute()),
            block_scaled_fp4_flops_per_s: unless_rejected(
                cleaned.block_scaled_fp4_flops_per_s,
                cleaned.rejected_fp4_compute(),
            ),
            ..cleaned
        };
        // Both directions go together: they are scored as a pair, so keeping the believable
        // half of an impossible pair would divide one direction by a reading and the other
        // by nothing.
        match trusted.rejected_directions().is_some() {
            true => Self {
                read_bytes_per_s: None,
                write_bytes_per_s: None,
                ..trusted
            },
            false => trusted,
        }
    }

    /// Everything a reader must be told about these peaks, in the order a report says it: what
    /// was dropped, then what merely disagrees. Empty for a working probe set.
    ///
    /// The consistency check reads the [`trusted`](Self::trusted) peaks, so a pair already
    /// rejected is not also reported as disagreeing with the copy ceiling.
    ///
    /// # Guarantees
    ///
    /// - Every rejected reading (`ImpossibleDirections`, `ImpossibleCompute`,
    ///   `ImpossibleFp4Compute`) appears before any caveat (`UnpredictedCopyCeiling`).
    /// - Evaluates rejections against the same cleaned (finite, strictly positive) readings that
    ///   [`trusted`](Self::trusted) evaluates, so `findings` and `trusted` never disagree.
    /// - Returns an empty vector when no check fires.
    pub fn findings(self) -> Vec<PeakFinding> {
        let cleaned = self.cleaned();
        [
            cleaned.rejected_directions(),
            cleaned.rejected_compute(),
            cleaned.rejected_fp4_compute(),
            self.trusted().inconsistent_ceilings(),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

impl Peaks {
    /// These peaks with non-finite and non-positive readings cleared before plausibility checks.
    fn cleaned(self) -> Self {
        Self {
            copy_bytes_per_s: self.copy_bytes_per_s.and_then(positive_finite),
            read_bytes_per_s: self.read_bytes_per_s.and_then(positive_finite),
            write_bytes_per_s: self.write_bytes_per_s.and_then(positive_finite),
            flops: self
                .flops
                .filter(|peak| positive_finite(peak.per_s).is_some()),
            block_scaled_fp4_flops_per_s: self
                .block_scaled_fp4_flops_per_s
                .and_then(positive_finite),
            launch_seconds: self.launch_seconds.and_then(positive_finite),
        }
    }
    /// The arithmetic peak, when it is too low to believe.
    fn rejected_compute(self) -> Option<PeakFinding> {
        rejected_ceiling(self.flops.map(|peak| peak.per_s), self.copy_bytes_per_s)
            .map(|flops_per_s| PeakFinding::ImpossibleCompute { flops_per_s })
    }

    /// The block-scaled FP4 matrix peak, when it is too low to believe.
    fn rejected_fp4_compute(self) -> Option<PeakFinding> {
        rejected_ceiling(self.block_scaled_fp4_flops_per_s, self.copy_bytes_per_s)
            .map(|flops_per_s| PeakFinding::ImpossibleFp4Compute { flops_per_s })
    }

    /// The read and write ceilings, when they cannot both be true.
    fn rejected_directions(self) -> Option<PeakFinding> {
        let read = self.read_bytes_per_s?;
        let write = self.write_bytes_per_s?;
        (write > read).then_some(PeakFinding::ImpossibleDirections {
            read_bytes_per_s: read,
            write_bytes_per_s: write,
        })
    }

    /// The measured copy ceiling and the one the two directions predict, when they are too far
    /// apart to describe one device.
    fn inconsistent_ceilings(self) -> Option<PeakFinding> {
        let copy = self.copy_bytes_per_s?;
        let read = self.read_bytes_per_s?;
        let write = self.write_bytes_per_s?;
        let predicted = 2.0 / (1.0 / read + 1.0 / write);
        let apart = (predicted - copy).abs() / copy;
        (apart > CEILING_TOLERANCE).then_some(PeakFinding::UnpredictedCopyCeiling {
            measured_bytes_per_s: copy,
            predicted_bytes_per_s: predicted,
        })
    }
}

/// The arithmetic probes for `dtype`, in the order to try them.
///
/// A 16-bit float runs on tensor cores accumulating in f32, as a matmul does, at the largest
/// tile the device implements: a runtime declines a tile it does not, so the next is tried.
/// Every other dtype is plain arithmetic.
fn compute_keys(dtype: FloatDType) -> Vec<PeakKey> {
    match dtype {
        FloatDType::F16 | FloatDType::BF16 => [16, 8]
            .into_iter()
            .map(|edge| PeakKey::Matmul {
                dtype: dtype.into(),
                accumulator: FloatDType::F32.into(),
                tile: MatmulTile {
                    m: edge,
                    n: edge,
                    k: edge,
                },
            })
            .collect(),
        FloatDType::F32 | FloatDType::Flex32 | FloatDType::F64 => vec![PeakKey::Compute {
            dtype: match dtype {
                FloatDType::Flex32 => FloatDType::F32.into(),
                dtype => dtype.into(),
            },
        }],
    }
}

/// Block-scaled FP4 matrix probe; the backend resolves the device's own scaled MMA tile.
fn block_scaled_fp4_key() -> PeakKey {
    PeakKey::ScaledMatmul {
        value: QuantValue::E2M1,
        accumulator: FloatDType::F32.into(),
    }
}

/// `rate`, a compute ceiling in FLOP/s, when it falls below `copy`, the copy bandwidth in bytes/s;
/// `None` when either reading is missing.
fn rejected_ceiling(rate: Option<f64>, copy: Option<f64>) -> Option<f64> {
    let rate = rate?;
    let copy = copy?;
    (rate < copy).then_some(rate)
}

/// `reading`, or `None` where `rejection` found it impossible.
fn unless_rejected<T>(reading: Option<T>, rejection: Option<PeakFinding>) -> Option<T> {
    reading.filter(|_| rejection.is_none())
}

/// Return `rate` when it is finite and strictly positive.
fn positive_finite(rate: f64) -> Option<f64> {
    (rate.is_finite() && rate > 0.0).then_some(rate)
}

/// One peak, per second, or `None` where the device has none for `key` or reported a reading
/// that is zero or not finite.
fn measured(device: &burn_tensor::Device, key: PeakKey) -> Option<f64> {
    let peak = device.measure_peaks(&[key]).into_iter().next()?.ok()?;
    positive_finite(peak.per_second)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A compute peak below the copy bandwidth is a failed probe, and dividing by it would put
    /// a floor longer than the run: 0.0045 TFLOP/s beside 166 GB/s was such a reading.
    #[test]
    fn a_compute_peak_below_the_memory_peak_is_rejected() {
        let broken = Peaks {
            copy_bytes_per_s: Some(166.1e9),
            flops: Some(ComputePeak {
                per_s: 4.5e9,
                dtype: FloatDType::F16,
            }),
            ..Peaks::default()
        };
        assert_eq!(
            broken.rejected_compute(),
            Some(PeakFinding::ImpossibleCompute { flops_per_s: 4.5e9 })
        );
        assert_eq!(broken.trusted().flops.map(|flops| flops.per_s), None);
        assert_eq!(broken.trusted().copy_bytes_per_s, Some(166.1e9));
    }

    #[test]
    fn a_real_compute_peak_is_left_alone() {
        let measured = Peaks {
            copy_bytes_per_s: Some(198.9e9),
            flops: Some(ComputePeak {
                per_s: 49.3e12,
                dtype: FloatDType::F16,
            }),
            ..Peaks::default()
        };
        assert_eq!(measured.rejected_compute(), None);
        assert_eq!(
            measured.trusted().flops.map(|flops| flops.per_s),
            Some(49.3e12)
        );
    }

    /// A write ceiling above the read one takes both directions with it, and the copy ceiling
    /// survives as the fallback.
    #[test]
    fn an_impossible_write_ceiling_takes_both_directions_with_it() {
        let broken = Peaks {
            launch_seconds: None,
            copy_bytes_per_s: Some(156.0e9),
            read_bytes_per_s: Some(227.0e9),
            write_bytes_per_s: Some(281.0e9),
            flops: Some(ComputePeak {
                per_s: 49.3e12,
                dtype: FloatDType::F16,
            }),
            block_scaled_fp4_flops_per_s: None,
        };
        assert_eq!(
            broken.rejected_directions(),
            Some(PeakFinding::ImpossibleDirections {
                read_bytes_per_s: 227.0e9,
                write_bytes_per_s: 281.0e9,
            })
        );
        let trusted = broken.trusted();
        assert_eq!(trusted.read_bytes_per_s, None);
        assert_eq!(trusted.write_bytes_per_s, None);
        assert_eq!(trusted.copy_bytes_per_s, Some(156.0e9));
        assert_eq!(trusted.flops.map(|flops| flops.per_s), Some(49.3e12));
    }

    /// The ordering a working probe reports is left alone, and one direction alone has nothing
    /// to contradict.
    #[test]
    fn a_plausible_pair_of_directions_is_left_alone() {
        let measured = Peaks {
            copy_bytes_per_s: Some(161.0e9),
            read_bytes_per_s: Some(199.0e9),
            write_bytes_per_s: Some(137.0e9),
            ..Peaks::default()
        };
        assert_eq!(measured.rejected_directions(), None);
        assert_eq!(measured.trusted().read_bytes_per_s, Some(199.0e9));

        let half = Peaks {
            write_bytes_per_s: None,
            ..measured
        };
        assert_eq!(half.rejected_directions(), None);
    }

    /// The directions predict the copy ceiling: within a percent on a working set, 61% out on
    /// one that is wrong without being impossible.
    #[test]
    fn a_copy_ceiling_the_directions_do_not_predict_is_reported() {
        let measured = Peaks {
            copy_bytes_per_s: Some(161.0e9),
            read_bytes_per_s: Some(199.0e9),
            write_bytes_per_s: Some(137.0e9),
            ..Peaks::default()
        };
        assert_eq!(measured.inconsistent_ceilings(), None);

        let broken = Peaks {
            copy_bytes_per_s: Some(156.0e9),
            read_bytes_per_s: Some(227.0e9),
            write_bytes_per_s: Some(281.0e9),
            ..Peaks::default()
        };
        let Some(PeakFinding::UnpredictedCopyCeiling {
            measured_bytes_per_s: copy,
            predicted_bytes_per_s: predicted,
        }) = broken.inconsistent_ceilings()
        else {
            panic!("61% apart");
        };
        assert_eq!(copy, 156.0e9);
        assert!((predicted / 1e9 - 251.0).abs() < 1.0, "{predicted}");

        let no_directions = Peaks {
            read_bytes_per_s: None,
            write_bytes_per_s: None,
            ..measured
        };
        assert_eq!(no_directions.inconsistent_ceilings(), None);
    }

    /// A rejected pair is not also reported as inconsistent: one finding, in the terms that say
    /// what happened to the denominator.
    #[test]
    fn a_rejected_pair_is_not_also_reported_as_inconsistent() {
        let broken = Peaks {
            launch_seconds: None,
            copy_bytes_per_s: Some(156.0e9),
            read_bytes_per_s: Some(227.0e9),
            write_bytes_per_s: Some(281.0e9),
            flops: Some(ComputePeak {
                per_s: 49.3e12,
                dtype: FloatDType::F16,
            }),
            block_scaled_fp4_flops_per_s: None,
        };
        assert!(broken.inconsistent_ceilings().is_some(), "both checks fire");
        assert_eq!(
            broken.findings(),
            vec![PeakFinding::ImpossibleDirections {
                read_bytes_per_s: 227.0e9,
                write_bytes_per_s: 281.0e9,
            }]
        );
    }

    #[test]
    fn findings_name_what_was_dropped_before_what_was_doubted() {
        let odd = Peaks {
            launch_seconds: None,
            copy_bytes_per_s: Some(140.0e9),
            read_bytes_per_s: Some(234.0e9),
            write_bytes_per_s: Some(212.0e9),
            flops: Some(ComputePeak {
                per_s: 4.5e9,
                dtype: FloatDType::F16,
            }),
            block_scaled_fp4_flops_per_s: None,
        };
        let findings = odd.findings();
        assert_eq!(findings.len(), 2, "{findings:?}");
        assert_eq!(
            findings[0],
            PeakFinding::ImpossibleCompute { flops_per_s: 4.5e9 }
        );
        assert!(matches!(
            findings[1],
            PeakFinding::UnpredictedCopyCeiling { .. }
        ));
    }

    #[test]
    fn a_working_probe_set_reports_nothing() {
        let measured = Peaks {
            launch_seconds: None,
            copy_bytes_per_s: Some(161.0e9),
            read_bytes_per_s: Some(199.0e9),
            write_bytes_per_s: Some(137.0e9),
            flops: Some(ComputePeak {
                per_s: 49.3e12,
                dtype: FloatDType::F16,
            }),
            block_scaled_fp4_flops_per_s: None,
        };
        assert_eq!(measured.findings(), Vec::new());
    }

    /// All three low in the same proportion is what the ratio cannot see; stated so nobody
    /// reaches for this check expecting it.
    #[test]
    fn three_ceilings_low_together_pass_every_check() {
        let low = Peaks {
            copy_bytes_per_s: Some(161.0e9 * 0.7),
            read_bytes_per_s: Some(199.0e9 * 0.7),
            write_bytes_per_s: Some(137.0e9 * 0.7),
            ..Peaks::default()
        };
        assert_eq!(low.rejected_directions(), None);
        assert_eq!(low.inconsistent_ceilings(), None);
    }

    /// Without a copy reading there is nothing to judge an arithmetic one against.
    #[test]
    fn nothing_is_rejected_when_there_is_nothing_to_compare_against() {
        let partial = Peaks {
            flops: Some(ComputePeak {
                per_s: 4.5e9,
                dtype: FloatDType::F16,
            }),
            ..Peaks::default()
        };
        assert_eq!(partial.rejected_compute(), None);
        assert_eq!(
            partial.trusted().flops.map(|flops| flops.per_s),
            Some(4.5e9)
        );
    }

    #[test]
    fn an_fp4_peak_below_the_memory_peak_is_rejected_and_reported() {
        let broken = Peaks {
            copy_bytes_per_s: Some(166.1e9),
            block_scaled_fp4_flops_per_s: Some(4.5e9),
            ..Peaks::default()
        };
        assert_eq!(
            broken.findings(),
            vec![PeakFinding::ImpossibleFp4Compute { flops_per_s: 4.5e9 }]
        );
        assert_eq!(broken.trusted().block_scaled_fp4_flops_per_s, None);
    }

    /// Each compute peak is judged against the copy bandwidth on its own, so dropping one keeps
    /// the other.
    #[test]
    fn each_compute_peak_is_dropped_on_its_own() {
        let low_flops = Peaks {
            copy_bytes_per_s: Some(166.1e9),
            flops: Some(ComputePeak {
                per_s: 4.5e9,
                dtype: FloatDType::F16,
            }),
            block_scaled_fp4_flops_per_s: Some(1600.0e12),
            ..Peaks::default()
        };
        let trusted = low_flops.trusted();
        assert_eq!(trusted.flops, None);
        assert_eq!(trusted.block_scaled_fp4_flops_per_s, Some(1600.0e12));

        let low_fp4 = Peaks {
            flops: Some(ComputePeak {
                per_s: 49.3e12,
                dtype: FloatDType::F16,
            }),
            block_scaled_fp4_flops_per_s: Some(4.5e9),
            ..low_flops
        };
        let trusted = low_fp4.trusted();
        assert_eq!(trusted.flops.map(|flops| flops.per_s), Some(49.3e12));
        assert_eq!(trusted.block_scaled_fp4_flops_per_s, None);
    }

    #[test]
    fn a_valid_fp4_peak_is_kept_by_trusted_and_unreported() {
        let valid = Peaks {
            copy_bytes_per_s: Some(166.1e9),
            block_scaled_fp4_flops_per_s: Some(1600.0e12),
            ..Peaks::default()
        };
        assert_eq!(valid.findings(), Vec::new());
        assert_eq!(
            valid.trusted().block_scaled_fp4_flops_per_s,
            Some(1600.0e12)
        );
    }

    #[test]
    fn non_finite_or_non_positive_peaks_are_dropped_without_contradicting_findings() {
        let infinite_copy = Peaks {
            copy_bytes_per_s: Some(f64::INFINITY),
            flops: Some(ComputePeak {
                per_s: 50.0e12,
                dtype: FloatDType::F16,
            }),
            block_scaled_fp4_flops_per_s: Some(1600.0e12),
            ..Peaks::default()
        };
        assert_eq!(infinite_copy.findings(), Vec::new());
        let trusted = infinite_copy.trusted();
        assert_eq!(trusted.copy_bytes_per_s, None);
        assert_eq!(trusted.flops.map(|p| p.per_s), Some(50.0e12));
        assert_eq!(trusted.block_scaled_fp4_flops_per_s, Some(1600.0e12));
    }

    #[test]
    fn non_finite_or_non_positive_peaks_are_dropped_by_trusted() {
        let bad = Peaks {
            copy_bytes_per_s: Some(166.1e9),
            block_scaled_fp4_flops_per_s: Some(f64::NAN),
            flops: Some(ComputePeak {
                per_s: 0.0,
                dtype: FloatDType::F16,
            }),
            ..Peaks::default()
        };
        let trusted = bad.trusted();
        assert_eq!(trusted.block_scaled_fp4_flops_per_s, None);
        assert_eq!(trusted.flops, None);
    }
}
