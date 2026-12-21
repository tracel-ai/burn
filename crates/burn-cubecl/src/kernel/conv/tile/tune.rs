//! Autotune staged convolution settings. The caller handles unsupported inputs before tuning.
//! Once tuning starts, the tuner keeps its own fallback if no staged candidate wins.

use crate::tune::{
    Arithmetic, Autotune, CandidateIdentity, CandidatePriority, Ceiling, CheckedOutput,
    GroupPriority, Identity, MatrixLists, Predictor, Roofline, TuneCandidate, Written,
};
use cubecl::client::Client;
use cubecl::features::Features;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::throughput::{CmmaDims, MemoryAccess, ThroughputKey};
use cubecl::tile::launch::Decline;
use cubecl::tune::{LocalTuner, TunableSet, local_tuner};
use cubecl_common::device::ServiceId;
use cubek::convolution::kernels::tiled::{
    ConvRoutineKind, ConvTensors, CubeStagedConvCandidate, CubeStagedConvPrepared,
    CubeStagedConvSettings, CubeStagedConvTuneKey,
};
use cubek::matmul::definition::MatmulElems;
use cubek::std::Hardware;
use cubek::std::routine::{ROUTINE_LISTS_NO_SETTING, first_served};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, PoisonError, RwLock};

const TILE_GROUP: &str = "tile";
const FLOOR_NAME: &str = "conv-tile-floor";

/// What a candidate of the autotune is identified by: its settings, or the floor by name.
type TileConvIdentity = CandidateIdentity<CubeStagedConvSettings>;

/// A convolution and the buffer it writes.
type TileConvInputs = Written<ConvTensors>;

/// The autotune as it is built, before it closes into its candidates.
type TileConvAutotune =
    Autotune<CubeStagedConvTuneKey, TileConvInputs, CheckedOutput, TileConvIdentity>;

/// The autotune's candidates.
type TileConvTunables =
    TunableSet<CubeStagedConvTuneKey, TileConvInputs, CheckedOutput, TileConvIdentity>;

static TUNER: LocalTuner<CubeStagedConvTuneKey, ServiceId> = local_tuner!("tile-conv");

/// Per-device staged convolution state built once so launches reuse the device description,
/// prepared candidate launches, and keys known to decline every staged setting.
struct TileConvDevice {
    hw: Hardware,
    list: Arc<[CubeStagedConvCandidate]>,
    unserved: RwLock<HashSet<CubeStagedConvTuneKey>>,
}

impl TileConvDevice {
    fn is_unserved(&self, key: &CubeStagedConvTuneKey) -> bool {
        self.unserved
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(key)
    }

    fn mark_unserved(&self, key: CubeStagedConvTuneKey) {
        self.unserved
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key);
    }
}

static DEVICES: LazyLock<RwLock<HashMap<ServiceId, Arc<TileConvDevice>>>> =
    LazyLock::new(RwLock::default);

/// Whether `client`'s device advertises a plane matrix instruction multiplying `dtypes`'s global
/// inputs into its register accumulator, which every staged convolution setting requires.
pub(crate) fn staged_supports_elements(client: &Client, dtypes: &MatmulElems) -> bool {
    features_support_elements(&client.properties().features, dtypes)
}

fn features_support_elements(features: &Features, dtypes: &MatmulElems) -> bool {
    let e2m1 = ElemType::Float(FloatKind::E2M1);
    let (lhs, rhs, sum) = (dtypes.lhs_global, dtypes.rhs_global, dtypes.acc_register);
    if lhs == e2m1 || rhs == e2m1 {
        return false;
    }
    let matmul = &features.matmul;
    matmul
        .cmma
        .iter()
        .chain(matmul.mma.iter())
        .any(|config| config.a_type == lhs && config.b_type == rhs && config.cd_type == sum)
}

/// Whether every listed staged setting declines `key` during preparation, meaning no tensors with
/// `key` can be served by any setting in `list`.
fn all_decline_key(list: &[CubeStagedConvCandidate], key: &CubeStagedConvTuneKey) -> bool {
    list.iter()
        .all(|candidate| candidate.prepared(key).is_none())
}

/// Run tiled convolution when a staged setting can serve `tensors`.
///
/// # Guarantees
///
/// An empty output succeeds without a launch. On a decline, nothing has launched and the
/// caller can continue with its own convolution strategy.
///
/// # Errors
///
/// Returns a [`Decline`] if no staged setting serves the input, the cached staged winner
/// rejects it, or the cached winner is the tuner's fallback.
pub fn conv_tile_autotune(tensors: ConvTensors, out: TensorHandle) -> Result<(), Decline> {
    if tensors.is_empty() {
        return Ok(());
    }
    let client = tensors.client().clone();
    let id = client.service_id();
    let dev = device(&client);
    if dev.list.is_empty() {
        return Err(ROUTINE_LISTS_NO_SETTING);
    }
    let tunables = TUNER.init(&id, {
        let (list, client) = (dev.list.clone(), client.clone());
        move || candidates(list.clone(), Predictor::on_device(&client))
    });
    let key = CubeStagedConvTuneKey::of(&tensors, &dev.hw);
    match TUNER.winner_identity(&id, &tunables, &key) {
        Some(CandidateIdentity::Routine(settings)) => {
            launch_winner(&id, &client, &dev.list, &settings, tunables, tensors, out)
        }
        Some(CandidateIdentity::Named(_)) => Err(Decline::Unserved {
            why: "the cached convolution winner is the tile floor",
        }),
        None => {
            if dev.is_unserved(&key) {
                return Err(Decline::Unserved {
                    why: "no staged convolution setting serves this key",
                });
            }
            let attempts = dev.list.iter().map(|candidate| candidate.serves(&tensors));
            if let Err(decline) = first_served(attempts, ROUTINE_LISTS_NO_SETTING) {
                if all_decline_key(&dev.list, &key) {
                    dev.mark_unserved(key);
                }
                return Err(decline);
            }
            TUNER.execute(&id, &client, tunables, Written::new(tensors, out));
            Ok(())
        }
    }
}

/// Launches the already-elected staged winner directly without re-running `serves` and a second
/// tuner lookup, except under `autotune-checks` where every hit is cross-checked through the
/// tuner.
fn launch_winner(
    #[cfg_attr(not(feature = "autotune-checks"), allow(unused_variables))] id: &ServiceId,
    #[cfg_attr(not(feature = "autotune-checks"), allow(unused_variables))] client: &Client,
    list: &[CubeStagedConvCandidate],
    settings: &CubeStagedConvSettings,
    #[cfg_attr(not(feature = "autotune-checks"), allow(unused_variables))] tunables: Arc<
        TileConvTunables,
    >,
    tensors: ConvTensors,
    #[cfg_attr(not(feature = "autotune-checks"), allow(unused_variables))] out: TensorHandle,
) -> Result<(), Decline> {
    let candidate = list
        .iter()
        .find(|c| c.settings() == settings)
        .ok_or(ROUTINE_LISTS_NO_SETTING)?;
    #[cfg(feature = "autotune-checks")]
    {
        candidate.serves(&tensors)?;
        TUNER.execute(id, client, tunables, Written::new(tensors, out));
        Ok(())
    }
    #[cfg(not(feature = "autotune-checks"))]
    {
        candidate.launch(tensors)
    }
}

/// The cached device description and candidate list for `client`'s device, built on first touch.
fn device(client: &Client) -> Arc<TileConvDevice> {
    let id = client.service_id();
    if let Some(cached) = DEVICES
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&id)
        .cloned()
    {
        return cached;
    }
    let hw = Hardware::from_client(client);
    let list: Arc<[CubeStagedConvCandidate]> = CubeStagedConvCandidate::list(&hw).into();
    let entry = Arc::new(TileConvDevice {
        hw,
        list,
        unserved: RwLock::default(),
    });
    DEVICES
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .entry(id)
        .or_insert(entry)
        .clone()
}

/// `tensors` at the first of `list` that serves them, or on the plane window routine where none
/// does.
fn launch_floor(
    list: &[CubeStagedConvCandidate],
    hw: &Hardware,
    tensors: ConvTensors,
) -> Result<(), Decline> {
    let listed = list
        .iter()
        .map(|candidate| candidate.launch(tensors.clone()));
    let floor =
        std::iter::once_with(|| ConvRoutineKind::PlaneWindow.launch_on(hw, tensors.clone()));
    first_served(listed.chain(floor), ROUTINE_LISTS_NO_SETTING)
}

/// One listed setting, as the autotune races it, on the device it was listed for.
///
/// Its priority is its routine's estimate timed at the device's peaks, against the
/// convolution's roofline ([`Predictor::priority_of`]).
#[derive(Debug, Clone)]
struct TileConvTuneCandidate {
    candidate: CubeStagedConvCandidate,
    predictor: Predictor,
}

impl TuneCandidate for TileConvTuneCandidate {
    type Strategy = CubeStagedConvSettings;
    type Key = CubeStagedConvTuneKey;
    type Blueprint = CubeStagedConvPrepared;

    fn strategy(&self) -> &CubeStagedConvSettings {
        self.candidate.settings()
    }

    /// Its estimate timed at the device's peaks, on the largest instruction the device offers
    /// the key's elements; last where the routine declines the problem, which it then does at
    /// launch before compiling anything.
    fn priority(&self, key: &CubeStagedConvTuneKey) -> CandidatePriority {
        let hw = self.predictor.hardware();
        let arithmetic = Arithmetic::contraction(hw, key.lhs, key.rhs, key.sum);
        self.predictor
            .priority_of(self.candidate.estimate(key), arithmetic)
    }

    fn blueprint(&self, key: &CubeStagedConvTuneKey) -> Option<CubeStagedConvPrepared> {
        self.candidate.prepared(key)
    }
}

/// The largest matrix instruction `hw` offers at `key`'s elements accumulating in the key's sum,
/// or `None` where it offers none.
fn instruction(key: &CubeStagedConvTuneKey, hw: &Hardware) -> Option<CmmaDims> {
    MatrixLists::CooperativeAndManual.largest_instruction(hw, key.lhs, key.rhs, key.sum)
}

/// The bound `key`'s convolution has on `hw`: the largest instruction the device offers at the
/// key's elements accumulating in the key's sum (plain arithmetic where it offers none), or the
/// read bus, whichever is higher for the key.
fn ceiling(key: &CubeStagedConvTuneKey, hw: &Hardware) -> Ceiling {
    Ceiling::Either {
        compute: ThroughputKey::compute(instruction(key, hw), key.lhs, key.sum),
        memory: MemoryAccess::Read,
    }
}

/// The autotune over `list` on `predictor`'s device: every listed setting, in a round its bound may
/// end early at a candidate close enough to the convolution's roofline, and [`launch_floor`] where
/// none serves.
fn candidates(list: Arc<[CubeStagedConvCandidate]>, predictor: Predictor) -> TileConvTunables {
    let hw = predictor.hardware().clone();
    let keyed = hw.clone();
    let mut autotune = TileConvAutotune::new(move |inputs: &TileConvInputs| {
        CubeStagedConvTuneKey::of(&inputs.operands, &keyed)
    });
    let tile = autotune.group(TILE_GROUP, GroupPriority::DEFAULT);
    let floor = (list.clone(), hw.clone());
    let raced = list
        .iter()
        .map(|candidate| TileConvTuneCandidate {
            candidate: candidate.clone(),
            predictor: predictor.clone(),
        })
        .collect();
    autotune
        .bounded(
            move |key: &CubeStagedConvTuneKey, inputs: &TileConvInputs| Roofline {
                client: inputs.operands.client().clone(),
                ceiling: ceiling(key, &hw),
                work: inputs.operands.demand(),
            },
        )
        .identified(&tile, raced, CandidateIdentity::new, |raced, inputs| {
            let client = inputs.operands.client().clone();
            inputs.run(&client, |tensors| {
                raced.candidate.launch(tensors).map_err(|refusal| {
                    format!(
                        "{} does not serve this problem: {refusal:?}",
                        raced.strategy()
                    )
                })
            })
        })
        .floor(<TileConvIdentity as Identity>::named(
            FLOOR_NAME,
            move |inputs: TileConvInputs| {
                let (list, hw) = &floor;
                let client = inputs.operands.client().clone();
                inputs.run(&client, |tensors| {
                    launch_floor(list, hw, tensors).map_err(|refusal| format!("{refusal:?}"))
                })
            },
        ))
        .finish()
}

crate::tune::checks_tests_mod!(race_checks);

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek::std::devices;

    /// An NVIDIA GPU offering cmma `16x16x16` over `f16`, accumulating in `f32`.
    fn nvidia() -> Hardware {
        let f16 = ElemType::Float(FloatKind::F16);
        let shape = MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 16,
            k: 16,
        };
        devices::offering_cmma(devices::h100(), [shape])
    }

    /// The set raced over the device's list comes out the same every time it is built, so the
    /// autotune's checksum is stable.
    #[test]
    fn the_set_is_built_in_one_order() {
        let hw = nvidia();
        let checksum = || {
            let list = CubeStagedConvCandidate::list(&hw).into();
            candidates(list, Predictor::described(hw.clone())).compute_checksum()
        };
        assert!(!CubeStagedConvCandidate::list(&hw).is_empty());
        assert_eq!(checksum(), checksum());
    }

    #[test]
    fn hardware_supports_elements_matches_device_matrix_instructions() {
        use cubek::matmul::definition::MatmulGlobalElems;

        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let f16_elems = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: f16,
            rhs: f16,
            out: f16,
        });
        let f32_elems = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: f32,
            rhs: f32,
            out: f32,
        });

        let nvidia_hw = nvidia();
        assert!(features_support_elements(
            &nvidia_hw.properties.features,
            &f16_elems
        ));
        assert!(!features_support_elements(
            &nvidia_hw.properties.features,
            &f32_elems
        ));

        let no_mma_hw = devices::m2_pro();
        assert!(!features_support_elements(
            &no_mma_hw.properties.features,
            &f32_elems
        ));

        let f32_cmma_hw = devices::offering_cmma(
            devices::m2_pro(),
            [MmaConfig {
                a_type: f32,
                b_type: f32,
                cd_type: f32,
                m: 8,
                n: 8,
                k: 8,
            }],
        );
        assert!(features_support_elements(
            &f32_cmma_hw.properties.features,
            &f32_elems
        ));

        let bf16 = ElemType::Float(FloatKind::BF16);
        let bf16_elems = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: bf16,
            rhs: bf16,
            out: bf16,
        });
        let manual_mma_hw = devices::offering_mma(
            devices::h100(),
            [MmaConfig {
                a_type: bf16,
                b_type: bf16,
                cd_type: f32,
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        assert!(features_support_elements(
            &manual_mma_hw.properties.features,
            &bf16_elems
        ));
    }

    #[test]
    fn unserved_keys_are_identified_when_every_listed_setting_declines() {
        use cubek::convolution::components::ConvolutionOperation;
        use cubek::convolution::kernels::tiled::{ConvBias, SpatialDim};
        use cubek::convolution::{EndPadding, SpatialWindow};

        let hw = nvidia();
        let list = CubeStagedConvCandidate::list(&hw);
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let window = SpatialWindow {
            stride: 1,
            padding: 1,
            dilation: 1,
            end: EndPadding::AsBeginning,
        };
        let spatial = vec![
            SpatialDim {
                gathered_cells: 16,
                tap_count: 3,
                out_cells: 16,
                window,
            };
            2
        ];
        let base_key = CubeStagedConvTuneKey {
            operation: ConvolutionOperation::Forward,
            lhs: f16,
            rhs: f16,
            out: f16,
            sum: f32,
            batch_count: 4,
            group_count: 1,
            in_channel_count: 64,
            out_channel_count: 64,
            spatial,
            bias: ConvBias::Absent,
            lhs_width_elems: 8,
            rhs_width_elems: 8,
        };
        let f32_key = CubeStagedConvTuneKey {
            lhs: f32,
            rhs: f32,
            out: f32,
            sum: f32,
            ..base_key.clone()
        };
        let depthwise_key = CubeStagedConvTuneKey {
            group_count: 64,
            in_channel_count: 1,
            out_channel_count: 1,
            ..base_key.clone()
        };

        assert!(!all_decline_key(&list, &base_key));
        assert!(all_decline_key(&list, &f32_key));
        assert!(all_decline_key(&list, &depthwise_key));
    }
}
