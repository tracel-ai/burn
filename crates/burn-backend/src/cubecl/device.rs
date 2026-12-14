//! A device's description and measurements in cubecl's words, for a backend
//! that answers them on cubecl.

use crate::{DeviceDescription, HardwareKind, MemoryAccess, PeakError};
use cubecl::device as cube_device;
use cubecl::throughput as cube;

impl From<cube_device::DeviceDescription> for DeviceDescription {
    fn from(description: cube_device::DeviceDescription) -> Self {
        Self {
            name: description.name,
            kind: description.kind.into(),
            max_memory: description.max_memory,
            architecture: description.architecture,
            driver_version: description.driver_version,
        }
    }
}

impl From<cube_device::DeviceKind> for HardwareKind {
    fn from(kind: cube_device::DeviceKind) -> Self {
        match kind {
            cube_device::DeviceKind::Discrete => Self::DiscreteGpu,
            cube_device::DeviceKind::Integrated => Self::IntegratedGpu,
            cube_device::DeviceKind::Virtual => Self::VirtualGpu,
            cube_device::DeviceKind::Cpu => Self::Cpu,
            // The kind is non-exhaustive: a kind cubecl adds later is none of
            // the above to Burn until it names it.
            _ => Self::Other,
        }
    }
}

impl From<MemoryAccess> for cube::MemoryAccess {
    fn from(access: MemoryAccess) -> Self {
        match access {
            MemoryAccess::Copy => Self::Copy,
            MemoryAccess::Read => Self::Read,
            MemoryAccess::Write => Self::Write,
        }
    }
}

impl From<cube::ThroughputError> for PeakError {
    fn from(error: cube::ThroughputError) -> Self {
        match error {
            cube::ThroughputError::Unsupported => Self::Unsupported,
            cube::ThroughputError::NoTiming => Self::NoTiming,
            cube::ThroughputError::Allocation => Self::Allocation,
            cube::ThroughputError::Launch => Self::Launch,
            cube::ThroughputError::Disabled => Self::Unsupported,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{MatmulTile, MemoryAccess, PeakError, PeakKey};
    use burn_std::{DType, QuantScheme, QuantStore, QuantValue};
    use cubecl::features::{Features, MmaConfig, ScaledMmaConfig};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::throughput as cube;

    fn e2m1_qfloat() -> DType {
        DType::QFloat(
            QuantScheme::default()
                .with_value(QuantValue::E2M1)
                .with_store(QuantStore::PackedNative(0)),
        )
    }

    fn fp4_scaled_mma(m: u32, n: u32, k: u32) -> ScaledMmaConfig {
        ScaledMmaConfig {
            a_type: ElemType::Float(FloatKind::E2M1x2),
            b_type: ElemType::Float(FloatKind::E2M1x2),
            cd_type: ElemType::Float(FloatKind::F32),
            scales_type: ElemType::Float(FloatKind::E4M3),
            m,
            n,
            k,
            scales_factor: 4,
        }
    }

    #[test]
    fn scaled_matmul_declines_when_device_has_only_unscaled_cmma() {
        let mut features = Features::default();
        features.matmul.cmma.insert(MmaConfig {
            a_type: ElemType::Float(FloatKind::F16),
            b_type: ElemType::Float(FloatKind::F16),
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 16,
            k: 16,
        });
        let key = PeakKey::ScaledMatmul {
            value: QuantValue::E2M1,
            accumulator: DType::F32,
        };
        assert_eq!(key.to_throughput(&features), Err(PeakError::Unsupported));
    }

    #[test]
    fn scaled_matmul_declines_scaled_tile_shadowed_by_unscaled_mma() {
        let mut features = Features::default();
        features.matmul.mma.insert(MmaConfig {
            a_type: ElemType::Float(FloatKind::E4M3),
            b_type: ElemType::Float(FloatKind::E4M3),
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 32,
        });
        features.matmul.scaled_mma.insert(ScaledMmaConfig {
            a_type: ElemType::Float(FloatKind::E4M3),
            b_type: ElemType::Float(FloatKind::E4M3),
            cd_type: ElemType::Float(FloatKind::F32),
            scales_type: ElemType::Float(FloatKind::UE8M0),
            m: 16,
            n: 8,
            k: 32,
            scales_factor: 1,
        });
        let key = PeakKey::ScaledMatmul {
            value: QuantValue::E4M3,
            accumulator: DType::F32,
        };
        assert_eq!(key.to_throughput(&features), Err(PeakError::Unsupported));
    }

    #[test]
    fn scaled_matmul_picks_largest_matching_scaled_mma_tile() {
        let mut features = Features::default();
        features.matmul.scaled_mma.insert(fp4_scaled_mma(8, 8, 32));
        features.matmul.scaled_mma.insert(fp4_scaled_mma(16, 8, 64));
        let key = PeakKey::ScaledMatmul {
            value: QuantValue::E2M1,
            accumulator: DType::F32,
        };
        let resolved = key.to_throughput(&features).expect("scaled MMA matches");
        assert_eq!(
            resolved.mode,
            cube::ThroughputMode::ComputeCmma {
                dtype: ElemType::Float(FloatKind::E2M1x2),
                config: cube::ComputeCmmaConfig {
                    accumulator_type: ElemType::Float(FloatKind::F32),
                    cmma_dims: cube::CmmaDims { m: 16, n: 8, k: 64 },
                },
            }
        );
    }

    #[test]
    fn scaled_matmul_declines_unsupported_quant_values() {
        let features = Features::default();
        for value in [QuantValue::Q4S, QuantValue::Q2S, QuantValue::Index4] {
            let key = PeakKey::ScaledMatmul {
                value,
                accumulator: DType::F32,
            };
            assert_eq!(key.to_throughput(&features), Err(PeakError::Unsupported));
        }
    }

    #[test]
    fn compute_declines_qfloat_dtype_without_panicking() {
        let key = PeakKey::Compute {
            dtype: e2m1_qfloat(),
        };
        assert_eq!(
            key.to_throughput(&Features::default()),
            Err(PeakError::Unsupported)
        );
    }

    #[test]
    fn scaled_matmul_declines_qfloat_accumulator_without_panicking() {
        let key = PeakKey::ScaledMatmul {
            value: QuantValue::E2M1,
            accumulator: e2m1_qfloat(),
        };
        assert_eq!(
            key.to_throughput(&Features::default()),
            Err(PeakError::Unsupported)
        );
    }

    #[test]
    fn matmul_declines_qfloat_operands_or_accumulator_without_panicking() {
        let tile = MatmulTile {
            m: 16,
            n: 16,
            k: 16,
        };
        let bad_operand = PeakKey::Matmul {
            dtype: e2m1_qfloat(),
            accumulator: DType::F32,
            tile,
        };
        let bad_acc = PeakKey::Matmul {
            dtype: DType::F16,
            accumulator: e2m1_qfloat(),
            tile,
        };
        let features = Features::default();
        assert_eq!(
            bad_operand.to_throughput(&features),
            Err(PeakError::Unsupported)
        );
        assert_eq!(
            bad_acc.to_throughput(&features),
            Err(PeakError::Unsupported)
        );
    }

    #[test]
    fn non_scaled_peak_keys_convert_to_their_throughput_modes() {
        let features = Features::default();
        assert_eq!(
            PeakKey::Memory(MemoryAccess::Copy)
                .to_throughput(&features)
                .expect("memory converts")
                .mode,
            cube::ThroughputMode::memory(cube::MemoryAccess::Copy)
        );
        assert_eq!(
            PeakKey::Compute { dtype: DType::F32 }
                .to_throughput(&features)
                .expect("compute converts")
                .mode,
            cube::ThroughputMode::ComputeDirect {
                dtype: ElemType::Float(FloatKind::F32),
            }
        );
        assert_eq!(
            PeakKey::Matmul {
                dtype: DType::F16,
                accumulator: DType::F32,
                tile: MatmulTile {
                    m: 16,
                    n: 16,
                    k: 16,
                },
            }
            .to_throughput(&features)
            .expect("matmul converts")
            .mode,
            cube::ThroughputMode::ComputeCmma {
                dtype: ElemType::Float(FloatKind::F16),
                config: cube::ComputeCmmaConfig {
                    accumulator_type: ElemType::Float(FloatKind::F32),
                    cmma_dims: cube::CmmaDims {
                        m: 16,
                        n: 16,
                        k: 16,
                    },
                },
            }
        );
        assert_eq!(
            PeakKey::Launch
                .to_throughput(&features)
                .expect("launch converts")
                .mode,
            cube::ThroughputMode::Launch
        );
    }
}
