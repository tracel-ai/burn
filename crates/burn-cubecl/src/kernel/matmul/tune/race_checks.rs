//! The matmul autotunes under the autotune checks, on a device: a candidate that writes nothing, or
//! writes values another candidate does not, must be flagged against a correct one.
#![cfg(all(
    feature = "autotune-checks",
    any(
        feature = "wgpu",
        feature = "metal",
        feature = "cpu",
        feature = "cuda",
        feature = "hip"
    )
))]

use super::{
    MatmulAutotuneGroups,
    base::{MatmulProduct, MatmulTunables, MatmulTuneCall, candidate_list, launch_tuned},
    floor,
};
use crate::{
    CubeDevice,
    tune::{CandidateIdentity, GroupPriority},
};
use cubecl::{
    CubeTuneId,
    ir::{ElemType, FloatKind},
    std::tensor::TensorHandle,
    tune::{LocalTuner, Tunable, local_tuner},
};
use cubek::matmul::kernels::{
    CandidateGroup, MatmulCandidate, MatmulKey, MatmulRace, MatmulRoutine, MatmulTensors,
    NO_FRAMEWORK_DEQUANTIZE, TensorDequantizer, UnitRegistersMatmulRoutine,
    UnitRegistersMatmulRoutineSettings,
    tensor::{PlainTensor, StoredTensor},
};
use cubek::microkernel::matmul::MatmulOperand;
use cubek::std::Hardware;
use std::sync::Arc;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const ROWS: usize = 13;
const DEPTH: usize = 7;
const COLUMNS: usize = 11;

static SILENT: LocalTuner<MatmulKey, CubeTuneId> = local_tuner!("matmul-silent");
static WRONG: LocalTuner<MatmulKey, CubeTuneId> = local_tuner!("matmul-wrong");

struct NoDequantizer;

impl TensorDequantizer for NoDequantizer {
    fn dequantize(
        &self,
        _: MatmulOperand,
        _: ElemType,
    ) -> Result<PlainTensor, cubecl::tile::launch::Decline> {
        Err(NO_FRAMEWORK_DEQUANTIZE)
    }
}

fn values(count: usize) -> Vec<f32> {
    (0..count).map(|i| (i % 13) as f32 * 0.1 - 0.5).collect()
}

fn operand(client: &cubecl::client::Client, shape: [usize; 2], values: &[f32]) -> StoredTensor {
    let handle = client.create_from_slice(bytemuck::cast_slice(values));
    StoredTensor::plain(PlainTensor::from_handle(TensorHandle::new(
        handle,
        shape,
        [shape[1], 1],
        F32,
    )))
}

/// A float product of `[ROWS, DEPTH]` by `[DEPTH, COLUMNS]` into an unzeroed destination.
fn product() -> MatmulTuneCall {
    let device = CubeDevice::default();
    let client = device.client();
    let (destination, _) = PlainTensor::empty_contiguous(&client, [ROWS, COLUMNS].into(), F32);
    MatmulTuneCall {
        hw: Hardware::from_client(&client),
        client: client.clone(),
        tune_id: CubeTuneId::new(&client, &device),
        lhs: operand(&client, [ROWS, DEPTH], &values(ROWS * DEPTH)),
        rhs: operand(&client, [DEPTH, COLUMNS], &values(DEPTH * COLUMNS)),
        out: F32,
        destination,
        dequantizer: Arc::new(NoDequantizer),
        workspace: None,
    }
}

/// The unit routine at its default into `call`'s destination, from `lhs` instead of the call's.
fn launched_from(call: &MatmulTuneCall, lhs: StoredTensor) {
    let candidate = MatmulCandidate::from_settings(
        call.hw.clone(),
        UnitRegistersMatmulRoutineSettings::DEFAULT.into(),
        CandidateGroup::Float,
    );
    let tensors = MatmulTensors::writing_into(
        &call.client,
        lhs,
        call.rhs.clone(),
        PlainTensor::from_handle(call.destination.clone()),
        UnitRegistersMatmulRoutine::ROWS_KIND,
    )
    .expect("the destination takes the product");
    candidate.launch(&tensors).expect("the unit routine serves");
}

fn writes_nothing(call: MatmulTuneCall) -> Result<MatmulProduct, String> {
    let (_, product) = call.checked();
    Ok(product)
}

fn writes_wrong_values(call: MatmulTuneCall) -> Result<MatmulProduct, String> {
    let (call, product) = call.checked();
    let zeros = operand(&call.client, [ROWS, DEPTH], &vec![0.0; ROWS * DEPTH]);
    launched_from(&call, zeros);
    Ok(product)
}

/// The decoded floor, then the candidate `second`.
fn correct_then(
    hw: &Hardware,
    second: fn(MatmulTuneCall) -> Result<MatmulProduct, String>,
) -> MatmulTunables {
    let mut autotune = candidate_list();
    let group = autotune.group("checks", GroupPriority::DEFAULT);
    autotune
        .candidate(&group, floor::decoded(hw))
        .candidate_after(
            &group,
            Tunable::identified(CandidateIdentity::Named("second".to_string()), second),
        )
        .finish()
}

fn race(
    tuner: &'static LocalTuner<MatmulKey, CubeTuneId>,
    second: fn(MatmulTuneCall) -> Result<MatmulProduct, String>,
) {
    let call = product();
    let hw = call.hw.clone();
    let tunables = tuner.init(&call.tune_id, move || correct_then(&hw, second));
    tuner.execute(&call.tune_id.clone(), &call.client.clone(), tunables, call);
}

/// The destination holds the product once the race is over, though no candidate wrote it.
#[test]
fn race_delivers_the_product_to_its_destination() {
    let call = product();
    let key = call.key();
    let race = MatmulRace::from_key(&call.hw, &key).expect("a float product is raced");
    let expected = product();
    launched_from(&expected, expected.lhs.clone());
    launch_tuned(race, call.clone(), MatmulAutotuneGroups::default());
    crate::tune::check_equivalent(&call.client, call.destination, expected.destination)
        .expect("the destination holds the product");
}

/// With a tune decisions sink enabled, cubecl collects a mismatch instead of panicking, so the
/// two flagged tests then fail on "did not panic": a loud failure, never a false pass.
#[test]
#[should_panic(expected = "should match the reference output")]
fn candidate_that_writes_nothing_is_flagged() {
    race(&SILENT, writes_nothing);
}

#[test]
#[should_panic(expected = "should match the reference output")]
fn candidate_that_writes_wrong_values_is_flagged() {
    race(&WRONG, writes_wrong_values);
}
