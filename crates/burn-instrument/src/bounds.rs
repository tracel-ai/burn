use burn_tensor::kind::Basic;
use burn_tensor::quantization::quantized_data_len;
use burn_tensor::{DType, Shape, Tensor};

use crate::observer::lead_share_priced;
use crate::pricing_lead;

/// What one component must move and compute to run **alone**, at best: with nothing of its own
/// reaching global memory twice.
///
/// A two-wall roofline. One wall is traffic through global memory, declared per direction as
/// [`read`](Self::read) and [`write`](Self::write); the other is [`flops`](Self::flops), the
/// inner loop's logical arithmetic. A component's floor is the taller of the two quotients
/// against the device's peaks. Neither says anything about shared memory, registers or tensor
/// cores.
///
/// These are **lower bounds**: no execution moves fewer bytes or does less arithmetic, and one
/// that appears to has been mispriced. They describe the component in isolation, so fusing it
/// into a neighbour goes below them. A composite's own bounds therefore sit below the sum of its
/// children's in each direction ([`moves_within`](Self::moves_within)), and the gap is the
/// intermediate traffic a perfect fuser would remove.
///
/// A floor that depends on the values, such as the distinct rows a lookup selects, may read them
/// back: the `Instrument` evaluates bounds in a pricing run of their own, and
/// the run it times evaluates none. Leave bounds off where a component will be fused into its
/// neighbour: a floor no achievable kernel can meet is worse than none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "std", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "std", serde(deny_unknown_fields))]
pub struct Bounds {
    /// Bytes read from global memory, at the widths the tensors are stored in (see
    /// [`tensor_bytes`]).
    ///
    /// Declared apart from [`write`](Self::write) because a device's read and write ceilings
    /// differ, and a single total cannot be scored against either: a weight-streaming matmul
    /// that writes one short vector is almost pure read and can run above the device's copy
    /// ceiling.
    pub read: u64,
    /// Bytes written to global memory. See [`read`](Self::read).
    pub write: u64,
    /// Multiply-add FLOPs, at 2 per multiply-add.
    ///
    /// Logical only: dequantizing a quantized operand is real work and absent here, so a
    /// quantized component's achieved compute is not comparable to a float run of the same
    /// shape.
    pub flops: u64,
}

impl Bounds {
    /// Everything the component moves, both directions.
    ///
    /// The figure to print or to compare two declarations by, not the one to divide by a peak,
    /// since each direction has its own.
    pub fn bytes(self) -> u64 {
        self.read + self.write
    }

    /// Whether this moves no more than `ceiling` in **either** direction: the relation a
    /// composite's own bounds hold against the sum of its parts'.
    ///
    /// Per direction rather than over [`bytes`](Self::bytes): a composite that shifted traffic
    /// from reads to writes inside one unchanged total would declare a floor above its parts'.
    pub fn moves_within(self, ceiling: Bounds) -> bool {
        self.read <= ceiling.read && self.write <= ceiling.write
    }
    /// The bounds of this component's backward, where it declares none of its own with
    /// `#[compute(backward = ...)]`.
    ///
    /// # Assumptions
    ///
    /// The backward reads what the forward read and the gradient of what it wrote, writes a
    /// gradient as large as each input, and does the forward's arithmetic twice, once per operand
    /// of each product, as a matmul or a convolution does for its input and its weight.
    pub fn backward(self) -> Bounds {
        Bounds {
            read: self.read + self.write,
            write: self.read,
            flops: 2 * self.flops,
        }
    }
}

impl core::ops::Add for Bounds {
    type Output = Bounds;

    fn add(self, other: Bounds) -> Bounds {
        Bounds {
            read: self.read + other.read,
            write: self.write + other.write,
            flops: self.flops + other.flops,
        }
    }
}

impl core::iter::Sum for Bounds {
    fn sum<I: Iterator<Item = Bounds>>(iter: I) -> Bounds {
        iter.fold(Bounds::default(), |total, bounds| total + bounds)
    }
}

/// The bytes a tensor occupies **as it is stored**: for a quantized tensor, its packed values
/// plus its scales, not the width its elements read back as. Any kind of tensor: indices and
/// masks are traffic too. While the lead's share is priced ([`pricing_lead`]), the bytes of the
/// lead's shard, read without asking for it: bytes alone do not make a floor the lead's.
///
/// Why [`Bounds`] are declared by the component rather than computed for it: the component holds
/// the tensor and so knows its scheme, and no caller has to restate it.
pub fn tensor_bytes<const D: usize, K: Basic>(tensor: &Tensor<D, K>) -> u64 {
    stored_bytes(&dims_priced(tensor, lead_share_priced()), tensor.dtype())
}

/// The bytes of the gradient a backward computes for `tensor`: its [`tensor_bytes`] where
/// autodiff tracks it, and `0` where it does not, as for a frozen weight or an input that needs no
/// gradient.
///
/// A component's backward bounds read it for each tensor it was handed, since autodiff computes
/// only the gradients the graph needs.
pub fn gradient_bytes<const D: usize>(tensor: &Tensor<D>) -> u64 {
    #[cfg(feature = "instrument")]
    return u64::from(tensor.is_tracked()) * tensor_bytes(tensor);
    #[cfg(not(feature = "instrument"))]
    tensor_bytes(tensor)
}

/// The shape [`Bounds`] are declared from: `tensor`'s, or while the lead's share is priced
/// ([`pricing_lead`]), its shard on the lead, as [`Tensor::shard_dims`] gives it.
///
/// A floor that reads shapes through this and sizes through [`tensor_bytes`] prices a sharded
/// compute device's lead with the same declaration as the device: a split operand reads as the
/// lead's shard, a replicated one whole.
pub fn tensor_dims<const D: usize, K: Basic>(tensor: &Tensor<D, K>) -> [usize; D] {
    dims_priced(tensor, pricing_lead())
}

/// `tensor`'s shape, or its shard on the lead where `lead`.
fn dims_priced<const D: usize, K: Basic>(tensor: &Tensor<D, K>, lead: bool) -> [usize; D] {
    let lead = lead.then(|| tensor.shard_dims()).flatten();
    match lead.as_deref() {
        Some([lead, ..]) => *lead,
        _ => tensor.dims(),
    }
}

/// The bytes a tensor of `dims` occupies when stored as `dtype`, a quantized one laid out as
/// its packed words and scales are. See [`tensor_bytes`].
fn stored_bytes(dims: &[usize], dtype: DType) -> u64 {
    match dtype {
        DType::QFloat(scheme) => quantized_data_len(&scheme, &Shape::from(dims.to_vec())) as u64,
        dtype => dims.iter().map(|dim| *dim as u64).product::<u64>() * dtype.size() as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_tensor::Device;
    use burn_tensor::quantization::{QuantScheme, QuantStore, QuantValue};

    #[cfg(feature = "instrument")]
    #[test]
    fn a_tracked_tensor_has_a_gradient_as_large_as_it() {
        let tracked = Tensor::<1>::ones([4], &Device::flex().autodiff()).require_grad();

        assert_eq!(gradient_bytes(&tracked), 16);
    }

    #[cfg(feature = "instrument")]
    #[test]
    fn an_untracked_tensor_has_no_gradient() {
        let untracked = Tensor::<1>::ones([4], &Device::flex().autodiff());

        assert_eq!(gradient_bytes(&untracked), 0);
    }

    #[test]
    fn a_backward_reads_what_the_forward_moved_and_writes_its_inputs() {
        let forward = Bounds {
            read: 8,
            write: 4,
            flops: 2,
        };

        assert_eq!(
            forward.backward(),
            Bounds {
                read: 12,
                write: 8,
                flops: 4
            }
        );
    }

    /// Each row of a `[3, 3]` 4-bit tensor packs into a word of its own, and its scale follows.
    #[test]
    fn a_packed_tensor_occupies_its_padded_words_and_its_scale() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_store(QuantStore::PackedU32(0));

        assert_eq!(stored_bytes(&[3, 3], DType::QFloat(scheme)), 3 * 4 + 4);
    }

    /// An index or mask tensor is priced as stored too: its elements at their width.
    #[test]
    fn an_index_tensor_occupies_its_elements_at_their_width() {
        let device = Default::default();
        let indices = Tensor::<2, burn_tensor::Int>::zeros([3, 4], &device);
        let mask = indices.clone().equal_elem(1);

        assert_eq!(tensor_bytes(&indices), 12 * indices.dtype().size() as u64);
        assert_eq!(tensor_bytes(&mask), 12 * mask.dtype().size() as u64);
    }

    /// A `[2, 6]` tensor over two flex members, split as `sharding` says.
    #[cfg(feature = "instrument")]
    fn over_two_members(sharding: burn_tensor::Sharding) -> Tensor<2> {
        use burn_tensor::{Device, Sharding, Shards};

        let device = Device::shard_options(&[Device::flex(), Device::flex()])
            .init()
            .expect("two flex members form a sharded compute device");
        let shape = match sharding {
            Sharding::Split { dim: 1 } => [2, 3],
            _ => [2, 6],
        };
        let shards = (device.shard_members())
            .expect("a sharded compute device")
            .iter()
            .map(|member| Tensor::zeros(shape, member))
            .collect();
        Tensor::from_shards(Shards { shards, sharding }, &device).expect("each member's part")
    }

    #[cfg(feature = "instrument")]
    #[test]
    fn the_lead_reads_its_shard_of_a_split_tensor() {
        let tensor = over_two_members(burn_tensor::Sharding::Split { dim: 1 });

        assert_eq!(crate::price_at_lead(|| tensor_dims(&tensor)), [2, 3]);
    }

    #[cfg(feature = "instrument")]
    #[test]
    fn the_leads_bytes_are_those_of_its_shard() {
        let tensor = over_two_members(burn_tensor::Sharding::Split { dim: 1 });

        let lead = crate::price_at_lead(|| tensor_bytes(&tensor));

        assert_eq!(lead, tensor_bytes(&tensor) / 2);
    }

    #[cfg(feature = "instrument")]
    #[test]
    fn the_lead_reads_a_replicated_tensor_whole() {
        let tensor = over_two_members(burn_tensor::Sharding::Replicated);

        assert_eq!(crate::price_at_lead(|| tensor_dims(&tensor)), [2, 6]);
    }

    #[cfg(feature = "instrument")]
    #[test]
    fn the_device_reads_a_split_tensor_whole() {
        let tensor = over_two_members(burn_tensor::Sharding::Split { dim: 1 });

        assert_eq!(tensor_dims(&tensor), [2, 6]);
    }

    #[cfg(feature = "instrument")]
    #[test]
    fn a_tensor_on_one_device_reads_whole_at_the_lead() {
        let tensor = Tensor::<2>::zeros([3, 4], &Default::default());

        assert_eq!(crate::price_at_lead(|| tensor_dims(&tensor)), [3, 4]);
    }

    #[cfg(feature = "instrument")]
    #[test]
    fn bytes_alone_do_not_make_a_floor_the_leads() {
        let tensor = over_two_members(burn_tensor::Sharding::Split { dim: 1 });
        let lead = crate::Observing.price_lead();

        let read = tensor_bytes(&tensor);

        assert_eq!(
            lead.priced(Some(Bounds {
                read,
                write: 0,
                flops: 0
            })),
            None
        );
    }

    #[cfg(feature = "instrument")]
    #[test]
    fn a_shape_read_at_the_lead_makes_a_floor_the_leads() {
        let tensor = over_two_members(burn_tensor::Sharding::Split { dim: 1 });
        let lead = crate::Observing.price_lead();

        let [_, columns] = tensor_dims(&tensor);

        let floor = Bounds {
            read: columns as u64,
            write: 0,
            flops: 0,
        };
        assert_eq!(lead.priced(Some(floor)), Some(floor));
    }

    /// A declaration that moved traffic from reads to writes inside one unchanged total is
    /// rejected; held on the total, it would pass with a floor above its parts'.
    #[test]
    fn shifting_traffic_between_directions_does_not_move_within() {
        let parts = Bounds {
            read: 100,
            write: 20,
            flops: 0,
        };
        let shifted = Bounds {
            read: 20,
            write: 100,
            flops: 0,
        };
        assert_eq!(shifted.bytes(), parts.bytes(), "the total is untouched");
        assert!(!shifted.moves_within(parts));

        let fused = Bounds {
            read: 90,
            write: 15,
            flops: 0,
        };
        assert!(fused.moves_within(parts));
        assert!(parts.moves_within(parts), "the relation is not strict");
    }

    /// Bounds sum per direction, which is what lets a composite's parts be compared with it read
    /// for read and write for write.
    #[test]
    fn bounds_add_per_direction() {
        let parts = [
            Bounds {
                read: 8,
                write: 2,
                flops: 4,
            },
            Bounds {
                read: 5,
                write: 1,
                flops: 2,
            },
        ];
        let sum: Bounds = parts.into_iter().sum();
        assert_eq!(
            sum,
            Bounds {
                read: 13,
                write: 3,
                flops: 6
            }
        );
    }
}
