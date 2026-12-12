//! What a device is doing, or can do: the answers that have to run something —
//! read its counters, look through its allocator, launch probes.

use burn_std::{DType, QuantValue};

/// One reading of the counters the card behind a device keeps: how busy it and
/// its memory are, how hot it runs and what it draws. A figure is `None` where
/// no counter gives it, and for a counter that measures between two readings,
/// the first time it is read.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DeviceTelemetry {
    /// The share of the counter's last period the device spent running work,
    /// from 0 to 100.
    pub busy_percent: Option<f32>,
    /// The share of the counter's last period its memory spent reading or
    /// writing, from 0 to 100.
    pub memory_busy_percent: Option<f32>,
    /// How hot it runs, in degrees Celsius.
    pub temperature_celsius: Option<f32>,
    /// What it draws, in watts.
    pub power_watts: Option<f32>,
}

/// A peak throughput a device is asked for: what a probe launched on it
/// measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PeakKey {
    /// Traffic across the memory interface, over as much as it takes at once,
    /// in bytes per second.
    Memory(MemoryAccess),
    /// Arithmetic on operands of `dtype` without matrix hardware, in
    /// operations per second.
    Compute {
        /// The operands' type.
        dtype: DType,
    },
    /// A matrix product on the device's matrix hardware, operands of `dtype`
    /// summed in `accumulator`, one `tile` at a time, in operations per second.
    Matmul {
        /// The operands' type.
        dtype: DType,
        /// The running sum's type.
        accumulator: DType,
        /// The shape the hardware multiplies at once.
        tile: MatmulTile,
    },
    /// Kernel launches, in launches per second.
    Launch,
    /// A block-scaled matrix product on the device's scaled matrix hardware,
    /// operands of `value` summed in `accumulator`, in operations per second.
    ScaledMatmul {
        /// The quantized element type of the operands.
        value: QuantValue,
        /// The running sum's type.
        accumulator: DType,
    },
}

#[cfg(feature = "cubecl")]
impl PeakKey {
    /// Convert this peak key into a CubeCL [`ThroughputKey`](cubecl::throughput::ThroughputKey)
    /// against `features`.
    ///
    /// # Guarantees
    ///
    /// - Never panics on quantized [`DType`] or unsupported [`QuantValue`] inputs; returns
    ///   [`PeakError::Unsupported`] instead.
    /// - For [`PeakKey::ScaledMatmul`], matches only `features.matmul.scaled_mma` (selecting the
    ///   device's largest symmetric scaled MMA tile for `(value, accumulator)`) and never falls
    ///   back to unscaled CMMA or MMA instructions.
    ///
    /// # Errors
    ///
    /// Returns [`PeakError::Unsupported`] when:
    /// - `dtype` or `accumulator` is a quantized [`DType::QFloat`] without a plain element type,
    /// - `value` in [`PeakKey::ScaledMatmul`] has no scaled MMA element representation, or
    /// - `features.matmul.scaled_mma` reports no symmetric tile matching `(value, accumulator)`.
    pub fn to_throughput(
        self,
        features: &cubecl::features::Features,
    ) -> Result<cubecl::throughput::ThroughputKey, PeakError> {
        let mode = match self {
            Self::Memory(access) => cubecl::throughput::ThroughputMode::memory(access.into()),
            Self::Compute { dtype } => cubecl::throughput::ThroughputMode::ComputeDirect {
                dtype: try_dtype_to_elem_type(dtype).ok_or(PeakError::Unsupported)?,
            },
            Self::Matmul {
                dtype,
                accumulator,
                tile,
            } => cubecl::throughput::ThroughputMode::ComputeCmma {
                dtype: try_dtype_to_elem_type(dtype).ok_or(PeakError::Unsupported)?,
                config: cubecl::throughput::ComputeCmmaConfig {
                    accumulator_type: try_dtype_to_elem_type(accumulator)
                        .ok_or(PeakError::Unsupported)?,
                    cmma_dims: cubecl::throughput::CmmaDims {
                        m: tile.m as usize,
                        n: tile.n as usize,
                        k: tile.k as usize,
                    },
                },
            },
            Self::ScaledMatmul { value, accumulator } => {
                scaled_matmul_mode(value, accumulator, features)?
            }
            Self::Launch => cubecl::throughput::ThroughputMode::Launch,
        };
        Ok(cubecl::throughput::ThroughputKey { mode })
    }
}

#[cfg(feature = "cubecl")]
fn is_shadowed_by_unscaled_mma(
    scaled: &cubecl::features::ScaledMmaConfig,
    features: &cubecl::features::Features,
) -> bool {
    let matches_tile = |cfg: &cubecl::features::MmaConfig| {
        cfg.a_type == scaled.a_type
            && cfg.b_type == scaled.b_type
            && cfg.cd_type == scaled.cd_type
            && cfg.m == scaled.m
            && cfg.n == scaled.n
            && cfg.k == scaled.k
    };
    features.matmul.cmma.iter().any(matches_tile) || features.matmul.mma.iter().any(matches_tile)
}

#[cfg(feature = "cubecl")]
fn scaled_matmul_mode(
    value: QuantValue,
    accumulator: DType,
    features: &cubecl::features::Features,
) -> Result<cubecl::throughput::ThroughputMode, PeakError> {
    let dtype = scaled_mma_value_to_elem_type(value).ok_or(PeakError::Unsupported)?;
    let accumulator_type = try_dtype_to_elem_type(accumulator).ok_or(PeakError::Unsupported)?;
    let matched = features
        .matmul
        .scaled_mma
        .iter()
        .filter(|cfg| {
            cfg.a_type == dtype
                && cfg.b_type == dtype
                && cfg.cd_type == accumulator_type
                && !is_shadowed_by_unscaled_mma(cfg, features)
        })
        .max_by_key(|cfg| u64::from(cfg.m) * u64::from(cfg.n) * u64::from(cfg.k))
        .ok_or(PeakError::Unsupported)?;
    Ok(cubecl::throughput::ThroughputMode::ComputeCmma {
        dtype,
        config: cubecl::throughput::ComputeCmmaConfig {
            accumulator_type,
            cmma_dims: cubecl::throughput::CmmaDims {
                m: matched.m as usize,
                n: matched.n as usize,
                k: matched.k as usize,
            },
        },
    })
}

#[cfg(feature = "cubecl")]
fn try_dtype_to_elem_type(dtype: DType) -> Option<cubecl::ir::ElemType> {
    match dtype {
        DType::QFloat(_) => None,
        other => Some(crate::cubecl::dtype_to_elem_type(other)),
    }
}

#[cfg(feature = "cubecl")]
fn scaled_mma_value_to_elem_type(value: QuantValue) -> Option<cubecl::ir::ElemType> {
    use cubecl::ir::{ElemType, FloatKind, IntKind};

    Some(match value {
        QuantValue::E2M1 => ElemType::Float(FloatKind::E2M1x2),
        QuantValue::E4M3 => ElemType::Float(FloatKind::E4M3),
        QuantValue::E5M2 => ElemType::Float(FloatKind::E5M2),
        QuantValue::F16 => ElemType::Float(FloatKind::F16),
        QuantValue::BF16 => ElemType::Float(FloatKind::BF16),
        QuantValue::F32 => ElemType::Float(FloatKind::F32),
        QuantValue::Q8F | QuantValue::Q8S => ElemType::Int(IntKind::I8),
        QuantValue::Q4F
        | QuantValue::Q4S
        | QuantValue::Q2F
        | QuantValue::Q2S
        | QuantValue::Index8
        | QuantValue::Index4
        | QuantValue::Index2 => return None,
    })
}

/// Which directions of traffic a [`PeakKey::Memory`] probe issues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MemoryAccess {
    /// Reads every byte and writes it back: the ceiling of a kernel that both
    /// loads and stores.
    Copy,
    /// Reads only: the ceiling of a kernel that streams what it never writes
    /// back, which may exceed a copy's.
    Read,
    /// Writes only: the ceiling of a kernel that streams stores it never reads
    /// back.
    Write,
}

/// The shape a device's matrix hardware multiplies at once: an `m`×`k` by
/// `k`×`n` product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct MatmulTile {
    /// Rows of the product.
    pub m: u32,
    /// Columns of the product.
    pub n: u32,
    /// The inner dimension.
    pub k: u32,
}

/// A peak throughput, per second, in the unit its [`PeakKey`] names.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Peak {
    /// Bytes, operations or launches per second.
    pub per_second: f64,
}

/// Which way a [host link](crate::Backend::measure_host_link) probe moves its bytes, between the
/// calling process's memory and a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostTransfer {
    /// From the process until the device holds them: across the network to a remote device.
    Upload,
    /// From the device back into the process.
    Download,
}

/// Why a device has no peak for a [`PeakKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PeakError {
    /// The device implements no such operation, or the backend runs no probe.
    Unsupported,
    /// The device's timer reported no elapsed time for any shape of the probe.
    NoTiming,
    /// The device could not allocate the buffers the probe runs over.
    Allocation,
    /// The probe did not run: it failed to compile or launch, or the device
    /// faulted under it.
    Launch,
    /// A link probe's transfer between two devices failed.
    Transfer,
}

impl core::fmt::Display for PeakError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Unsupported => "unsupported",
            Self::NoTiming => "no timing",
            Self::Allocation => "allocation failed",
            Self::Launch => "launch failed",
            Self::Transfer => "transfer failed",
        })
    }
}

impl core::error::Error for PeakError {}
