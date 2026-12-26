//! Races over packed caches on the test device, their winners against the attention the host
//! computes over the vectors the codes stand for.

use super::AttentionAutotune;
use crate::CubeDevice;
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::zspace::Shape;
use cubek::attention::{
    AttentionCache, AttentionQueries, AttentionScoring, AttentionTensors, AttentionVisibility,
    KeyFixup, KvBitWidths, KvSource, PackedAttentionCache, PackedAttentionOperand, QjlFixup,
    QueryPlacement,
};
use cubek::std::Hardware;
use cubek::std::tensor::PlainTensor;

const F32: ElemType = ElemType::Float(FloatKind::F32);

const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const COORDS: usize = 64;
const PAGE_POSITIONS: usize = 16;
/// The pages of each sequence, in order: no page follows the one before it in the pool, and one
/// page is no sequence's.
const PAGES: [[usize; 4]; 2] = [[5, 0, 7, 2], [3, 8, 1, 6]];
const POOL_PAGES: usize = 9;
const KEYS: usize = PAGES[0].len() * PAGE_POSITIONS;
const LENGTHS: [usize; 2] = [KEYS - 3, 18];

/// How the cache lies on the device.
#[derive(Debug, Clone, Copy)]
enum Lies {
    /// Each sequence's positions one after another.
    Dense,
    /// In a pool of pages.
    Paged,
}

/// The keys or the values of a pool on the host, each vector's codes, its length and the table
/// its codes index.
struct PackedRows {
    bits: u32,
    codes: Vec<u32>,
    norms: Vec<f32>,
    table: Vec<f32>,
}

impl PackedRows {
    fn random(bits: u32, seed: u64) -> Self {
        let rows = POOL_PAGES * KV_HEADS * PAGE_POSITIONS;
        let mut draw = draws(seed);
        Self {
            bits,
            codes: (0..rows * COORDS)
                .map(|_| (draw() * (1 << bits) as f32) as u32)
                .collect(),
            norms: (0..rows).map(|_| 0.5 + draw()).collect(),
            table: (0..1 << bits).map(|_| 2.0 * draw() - 1.0).collect(),
        }
    }

    /// The residual lengths and the signs table of a fix-up beside these keys.
    fn fixup_of(&self, seed: u64) -> Self {
        let mut draw = draws(seed);
        Self {
            bits: self.bits,
            codes: self.codes.clone(),
            norms: self.norms.iter().map(|_| draw()).collect(),
            table: self.table.iter().map(|_| 2.0 * draw() - 1.0).collect(),
        }
    }

    /// The vector `row` stands for.
    fn vector(&self, row: usize) -> impl Iterator<Item = f64> + '_ {
        let norm = f64::from(self.norms[row]);
        self.codes[row * COORDS..][..COORDS]
            .iter()
            .map(move |&code| norm * f64::from(self.table[code as usize]))
    }

    fn norms_on(&self, client: &Client, shape: [usize; 3], rows: &[usize]) -> PlainTensor {
        let norms: Vec<f32> = rows.iter().map(|&row| self.norms[row]).collect();
        floats(client, &[&shape[..], &[1]].concat(), &norms)
    }

    fn operand_on(
        &self,
        client: &Client,
        shape: [usize; 3],
        rows: &[usize],
    ) -> PackedAttentionOperand {
        let per_word = (u32::BITS / self.bits) as usize;
        let words: Vec<u32> = rows
            .iter()
            .flat_map(|row| self.codes[row * COORDS..][..COORDS].chunks(per_word))
            .map(|codes| {
                codes
                    .iter()
                    .rev()
                    .fold(0, |word, code| word << self.bits | code)
            })
            .collect();
        PackedAttentionOperand {
            words: PlainTensor::from_u32s(
                client,
                &[&shape[..], &[COORDS / per_word]].concat(),
                &words,
            ),
            norms: self.norms_on(client, shape, rows),
            codebook: floats(client, &[self.table.len()], &self.table),
        }
    }
}

/// A call over a packed cache, on the host.
struct PackedCall {
    fixup: Option<PackedRows>,
    keys: PackedRows,
    values: PackedRows,
    query_count: usize,
    query: Vec<f32>,
}

impl PackedCall {
    fn new(bits: u32, fixup: KeyFixup, query_count: usize) -> Self {
        let keys = PackedRows::random(bits, 1);
        let fixup = match fixup {
            KeyFixup::RoundOnly => None,
            KeyFixup::Qjl => Some(keys.fixup_of(2)),
        };
        let line = COORDS * (1 + usize::from(fixup.is_some()));
        let mut draw = draws(3);
        Self {
            values: PackedRows::random(bits, 4),
            query: (0..LENGTHS.len() * HEADS * query_count * line)
                .map(|_| 2.0 * draw() - 1.0)
                .collect(),
            fixup,
            keys,
            query_count,
        }
    }

    fn scoring(&self) -> AttentionScoring {
        AttentionScoring::standard(AttentionVisibility::new(
            self.query_count > 1,
            None,
            QueryPlacement::Last,
        ))
    }

    /// The pool's row holding `position` of `sequence` under key head `kv`.
    fn row(sequence: usize, kv: usize, position: usize) -> usize {
        let page = PAGES[sequence][position / PAGE_POSITIONS];
        (page * KV_HEADS + kv) * PAGE_POSITIONS + position % PAGE_POSITIONS
    }

    fn source(&self, client: &Client, lies: Lies) -> KvSource {
        let (shape, rows): (_, Vec<usize>) = match lies {
            Lies::Paged => (
                [POOL_PAGES, KV_HEADS, PAGE_POSITIONS],
                (0..POOL_PAGES * KV_HEADS * PAGE_POSITIONS).collect(),
            ),
            Lies::Dense => (
                [PAGES.len(), KV_HEADS, KEYS],
                (0..PAGES.len() * KV_HEADS * KEYS)
                    .map(|at| Self::row(at / (KV_HEADS * KEYS), at / KEYS % KV_HEADS, at % KEYS))
                    .collect(),
            ),
        };
        let fixup = self.fixup.as_ref().map(|fixup| QjlFixup {
            errs: fixup.norms_on(client, shape, &rows),
            sign_codebook: floats(client, &[fixup.table.len()], &fixup.table),
        });
        let bits = KvBitWidths {
            key_bits: self.keys.bits,
            value_bits: self.values.bits,
        };
        let source = KvSource::new(AttentionCache::Packed(PackedAttentionCache::new(
            self.keys.operand_on(client, shape, &rows),
            self.values.operand_on(client, shape, &rows),
            bits,
            fixup,
        )));
        match lies {
            Lies::Dense => source,
            Lies::Paged => {
                let table: Vec<u32> = PAGES
                    .as_flattened()
                    .iter()
                    .map(|&page| page as u32)
                    .collect();
                source.paged(PlainTensor::from_u32s(
                    client,
                    &[PAGES.len(), PAGES[0].len()],
                    &table,
                ))
            }
        }
    }

    /// What the attention `[b, q, h, d]` comes to on the host.
    fn expected(&self) -> Vec<f64> {
        let line = self.query.len() / (LENGTHS.len() * HEADS * self.query_count);
        let scale = f64::from(self.scoring().scale.value_for_head_dim(COORDS));
        let mut out = Vec::new();
        for (sequence, length) in LENGTHS.into_iter().enumerate() {
            for (query, head) in (0..self.query_count).flat_map(|q| (0..HEADS).map(move |h| (q, h)))
            {
                let at = (sequence * HEADS + head) * self.query_count + query;
                let lines = &self.query[at * line..][..line];
                // The last query sees every attended key, and each before it one key fewer.
                let seen = length - (self.query_count - 1 - query);
                let rows = (0..seen).map(|key| Self::row(sequence, head * KV_HEADS / HEADS, key));
                let scores: Vec<f64> = rows
                    .clone()
                    .map(|row| {
                        let fixup = self.fixup.iter().flat_map(|fixup| fixup.vector(row));
                        let dot: f64 = self
                            .keys
                            .vector(row)
                            .chain(fixup)
                            .zip(lines)
                            .map(|(key, &query)| key * f64::from(query))
                            .sum();
                        scale * dot
                    })
                    .collect();
                let largest = scores.iter().copied().fold(f64::MIN, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - largest).exp()).collect();
                let total: f64 = weights.iter().sum();
                let mut mixed = [0.0; COORDS];
                for (row, weight) in rows.zip(weights) {
                    for (sum, value) in mixed.iter_mut().zip(self.values.vector(row)) {
                        *sum += value * weight / total;
                    }
                }
                out.extend(mixed);
            }
        }
        out
    }

    /// What the tuned attention writes, its output full of `untouched` before it.
    ///
    /// # Errors
    ///
    /// As [`AttentionAutotune::execute`], with the output.
    fn tuned(&self, lies: Lies, untouched: f32) -> Result<Vec<f32>, Vec<f32>> {
        let device = CubeDevice::default();
        let client = device.client();
        let line = self.query.len() / (LENGTHS.len() * HEADS * self.query_count);
        let shape = [LENGTHS.len(), self.query_count, HEADS, COORDS];
        let held = vec![untouched; shape.iter().product()];
        let out = TensorHandle::new_contiguous(
            shape,
            client.create_from_slice(bytemuck::cast_slice(&held)),
            F32,
        );
        let queries = AttentionQueries::Dense {
            query: floats(
                &client,
                &[LENGTHS.len(), HEADS, self.query_count, line],
                &self.query,
            ),
            lengths: PlainTensor::from_u32s(
                &client,
                &[LENGTHS.len()],
                &LENGTHS.map(|length| length as u32),
            ),
        };
        let tensors = AttentionTensors::attention(
            &client,
            queries,
            self.source(&client, lies),
            self.scoring(),
            PlainTensor::from_handle(out.clone()),
        )
        .expect("a packed cache of these widths is read");

        let served = AttentionAutotune::default().execute(&device, tensors, KEYS);

        let bytes = client
            .read_one(out.handle)
            .expect("the output should read back");
        let written = bytemuck::cast_slice(&bytes).to_vec();
        match served {
            Ok(()) => Ok(written),
            Err(why) => {
                assert!(!why.is_broken(), "{why}");
                Err(written)
            }
        }
    }
}

/// Numbers in `[0, 1)`, the same ones for the same `seed`.
fn draws(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn floats(client: &Client, shape: &[usize], values: &[f32]) -> PlainTensor {
    PlainTensor::from_handle(TensorHandle::new_contiguous(
        Shape::from(shape.to_vec()),
        client.create_from_slice(bytemuck::cast_slice(values)),
        F32,
    ))
}

/// Races `query_count` queries over a cache that lies as `lies` says, and checks what the winner
/// wrote, or that a device with no routine for the call was left its output as it was: a decode is
/// declined only without a committed plane width, a prompt also where no staged cube serves it.
fn check_race(bits: u32, fixup: KeyFixup, query_count: usize, lies: Lies) {
    const UNTOUCHED: f32 = 7.0;
    const TOLERANCE: f64 = 2e-4;
    let call = PackedCall::new(bits, fixup, query_count);
    match call.tuned(lies, UNTOUCHED) {
        Ok(written) => {
            let expected = call.expected();
            assert_eq!(written.len(), expected.len());
            for (at, (&actual, expected)) in written.iter().zip(expected).enumerate() {
                assert!(
                    (f64::from(actual) - expected).abs() < TOLERANCE,
                    "{lies:?}, value {at}: {actual} for {expected}"
                );
            }
        }
        Err(written) => {
            let hw = Hardware::from_client(&CubeDevice::default().client());
            assert!(query_count > 1 || hw.plane_dim().is_err(), "{lies:?}");
            assert!(written.iter().all(|&value| value == UNTOUCHED));
        }
    }
}

#[test]
fn a_decode_over_four_bit_pages_races_to_the_host_attention() {
    check_race(4, KeyFixup::RoundOnly, 1, Lies::Paged);
}

#[test]
fn a_decode_over_eight_bit_sequences_races_to_the_host_attention() {
    check_race(8, KeyFixup::RoundOnly, 1, Lies::Dense);
}

#[test]
fn a_decode_over_four_bit_qjl_sequences_races_to_the_host_attention() {
    check_race(4, KeyFixup::Qjl, 1, Lies::Dense);
}

#[test]
fn a_decode_over_eight_bit_qjl_pages_races_to_the_host_attention() {
    check_race(8, KeyFixup::Qjl, 1, Lies::Paged);
}

#[test]
fn a_prompt_over_four_bit_pages_races_to_the_host_attention() {
    check_race(4, KeyFixup::RoundOnly, 9, Lies::Paged);
}

#[test]
fn a_prompt_over_eight_bit_sequences_races_to_the_host_attention() {
    check_race(8, KeyFixup::RoundOnly, 9, Lies::Dense);
}

/// No routine that reads the fix-up runs a prompt fast, so its caller is told rather than raced.
#[test]
fn a_prompt_over_qjl_keys_is_declined_and_writes_nothing() {
    const UNTOUCHED: f32 = 7.0;
    let written = PackedCall::new(4, KeyFixup::Qjl, 9)
        .tuned(Lies::Paged, UNTOUCHED)
        .expect_err("the staged cube reads no fix-up");
    assert!(written.iter().all(|&value| value == UNTOUCHED));
}
