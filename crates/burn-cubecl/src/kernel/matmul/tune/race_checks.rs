//! The matmul autotunes under the autotune checks, on a device.

use super::{
    MatmulAutotuneGroups,
    base::{MatmulTunables, MatmulTuneCall, candidate_list, launch_tuned},
    floor,
};
use crate::{
    CubeDevice,
    tune::{
        CandidateIdentity, CheckedOutput, GroupPriority, check_equivalent,
        flagged::{flagged_tests, ramp, unwritten_like},
    },
};
use cubecl::{
    CubeTuneId,
    client::Client,
    ir::{ElemType, FloatKind, IntKind},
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
const I32: ElemType = ElemType::Int(IntKind::I32);
const ROWS: usize = 13;
const DEPTH: usize = 7;
const COLUMNS: usize = 11;

static SILENT_INTEGER: LocalTuner<MatmulKey, CubeTuneId> = local_tuner!("silent-integer");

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

/// A ramp of `scale` over a `[rows, columns]` operand of `dtype`.
fn operand(
    client: &Client,
    shape: [usize; 2],
    dtype: ElemType,
    scale: f32,
) -> (StoredTensor, TensorHandle) {
    let values = ramp(shape[0] * shape[1], scale);
    let bytes: Vec<u8> = match dtype {
        ElemType::Int(_) => {
            let ints: Vec<i32> = values.iter().map(|value| (value * 10.0) as i32).collect();
            bytemuck::cast_slice(&ints).to_vec()
        }
        _ => bytemuck::cast_slice(&values).to_vec(),
    };
    let handle = TensorHandle::new(
        client.create_from_slice(&bytes),
        shape,
        [shape[1], 1],
        dtype,
    );
    (StoredTensor::plain(PlainTensor::from_handle(handle.clone())), handle)
}

/// A product of `[ROWS, DEPTH]` by `[DEPTH, COLUMNS]` of `dtype` into an unwritten destination.
fn product(dtype: ElemType) -> MatmulTuneCall {
    let device = CubeDevice::default();
    let client = device.client();
    let (destination, _) = PlainTensor::empty_contiguous(&client, [ROWS, COLUMNS].into(), dtype);
    MatmulTuneCall {
        hw: Hardware::from_client(&client),
        client: client.clone(),
        tune_id: CubeTuneId::new(&client, &device),
        lhs: operand(&client, [ROWS, DEPTH], dtype, 1.0).0,
        rhs: operand(&client, [DEPTH, COLUMNS], dtype, 1.0).0,
        out: dtype,
        destination: unwritten_like(&client, &destination),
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

fn writes_nothing(call: MatmulTuneCall) -> Result<CheckedOutput, String> {
    Ok(CheckedOutput::swapped(call).1)
}

fn writes_wrong_values(call: MatmulTuneCall) -> Result<CheckedOutput, String> {
    let (call, product) = CheckedOutput::swapped(call);
    let (zeros, _) = operand(&call.client, [ROWS, DEPTH], call.out, 0.0);
    launched_from(&call, zeros);
    Ok(product)
}

/// The decoded floor, then the candidate `second`.
fn correct_then(
    hw: &Hardware,
    second: fn(MatmulTuneCall) -> Result<CheckedOutput, String>,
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

fn race_of(
    dtype: ElemType,
    tuner: &'static LocalTuner<MatmulKey, CubeTuneId>,
    second: fn(MatmulTuneCall) -> Result<CheckedOutput, String>,
) {
    let call = product(dtype);
    let hw = call.hw.clone();
    let id = call.tune_id.clone();
    let client = call.client.clone();
    let tunables = tuner.init(&id, move || correct_then(&hw, second));
    tuner.execute(&id, &client, tunables, call);
}

fn race(
    tuner: &'static LocalTuner<MatmulKey, CubeTuneId>,
    second: fn(MatmulTuneCall) -> Result<CheckedOutput, String>,
) {
    race_of(F32, tuner, second);
}

flagged_tests!(MatmulKey, race, writes_nothing, writes_wrong_values);

/// An integer output is flagged too: a silent candidate leaves all ones, which no product is.
#[test]
#[should_panic(expected = "should match the reference output")]
fn integer_candidate_that_writes_nothing_is_flagged() {
    race_of(I32, &SILENT_INTEGER, writes_nothing);
}

fn delivered_matches_the_unit_routine(dtype: ElemType) {
    let call = product(dtype);
    let key = call.key();
    let race = MatmulRace::from_key(&call.hw, &key).expect("an unpacked product is raced");
    let expected = product(dtype);
    launched_from(&expected, expected.lhs.clone());
    launch_tuned(race, call.clone(), MatmulAutotuneGroups::default());
    check_equivalent(&call.client, call.destination, expected.destination)
        .expect("the destination holds the product");
}

#[test]
fn race_delivers_the_product_to_its_destination() {
    delivered_matches_the_unit_routine(F32);
}

#[test]
fn race_delivers_the_integer_product_to_its_destination() {
    delivered_matches_the_unit_routine(I32);
}
