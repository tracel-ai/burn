//! The floors of a run, taken in a run of their own so the one timed evaluates none.

use std::sync::Mutex;

use super::devices::DeviceList;

use crate::{Bounds, BoundsScope, ComponentObserver, Declaration};

/// What one entry of the pricing runs declared.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Priced {
    /// See [`Declaration::bounds`].
    pub bounds: Option<Bounds>,
    /// The same declaration at the lead's share, by a pricing run of the lead (see
    /// [`bounds_scope`](crate::bounds_scope)).
    pub lead_bounds: Option<Bounds>,
}

/// The floors each entry of the pricing runs declared, in the order entered.
///
/// The timed run replays the same closure, so its entries arrive in the same order and take
/// their floors by position. A bounds function evaluated here may read values back: nothing
/// here is timed, so a sync costs the measurement nothing.
#[derive(Default)]
pub struct Floors {
    /// Each entry's floor for the device.
    device: std::vec::IntoIter<Option<Bounds>>,
    /// Each entry's floor at the lead's share, empty where no run priced the lead.
    lead: std::vec::IntoIter<Option<Bounds>>,
}

impl Floors {
    /// The floors of a run priced for the device, and of the same run priced for its lead.
    pub fn new(device: &Pricing, lead: Option<&Pricing>) -> Self {
        Self {
            device: device.taken().into_iter(),
            lead: lead.map(Pricing::taken).unwrap_or_default().into_iter(),
        }
    }

    /// The floors of the next entry, or none past the last one priced.
    pub fn next(&mut self) -> Priced {
        Priced {
            bounds: self.device.next().flatten(),
            lead_bounds: self.lead.next().flatten(),
        }
    }
}

/// Records the floor of every entry of a pricing run.
pub struct Pricing {
    /// Each entry's floor, in the order entered.
    floors: Mutex<Vec<Option<Bounds>>>,
    /// The share the entries evaluate their bounds for.
    scope: BoundsScope,
    /// Flushed by a thread leaving the run: see [`ComponentObserver::left`].
    devices: DeviceList,
}

impl Pricing {
    /// Records a pricing run on `devices` of `scope`'s share.
    pub fn new(scope: BoundsScope, devices: DeviceList) -> Self {
        Self {
            floors: Mutex::default(),
            scope,
            devices,
        }
    }

    fn taken(&self) -> Vec<Option<Bounds>> {
        std::mem::take(&mut self.floors.lock().expect("no entry panicked pricing"))
    }
}

impl ComponentObserver for Pricing {
    fn enter(&self, declared: Declaration<'_>) {
        (self.floors.lock().expect("no entry panicked pricing")).push(declared.bounds);
    }

    fn exit(&self) {}

    fn bounds_scope(&self) -> BoundsScope {
        self.scope
    }

    /// A fused device's sync drains only the calling thread's queue, so what the thread left
    /// queued would otherwise run inside the timed run.
    fn left(&self) {
        self.devices
            .flush("the device takes the work of a thread leaving the run");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_tensor::Device;

    fn flex() -> DeviceList {
        DeviceList::new(&[Device::flex()])
    }

    /// An entry of `pricing` that declared `read` bytes.
    fn declare(pricing: &Pricing, read: u64) {
        pricing.enter(Declaration {
            label: "attention",
            variant: None,
            site: "test::forward",
            bounds: Some(Bounds {
                read,
                write: 0,
                flops: 0,
                fp4_flops: 0,
            }),
        });
    }

    #[test]
    fn an_entry_takes_its_floors_from_the_device_and_the_leads_runs() {
        let (device, lead) = (
            Pricing::new(BoundsScope::Whole, flex()),
            Pricing::new(BoundsScope::Lead, flex()),
        );
        declare(&device, 4);
        declare(&lead, 2);

        let floors = Floors::new(&device, Some(&lead)).next();

        assert_eq!(floors.bounds.map(|bounds| bounds.read), Some(4));
        assert_eq!(floors.lead_bounds.map(|bounds| bounds.read), Some(2));
    }

    #[test]
    fn a_run_not_priced_at_the_lead_declares_no_lead_floor() {
        let device = Pricing::new(BoundsScope::Whole, flex());
        declare(&device, 4);

        let floors = Floors::new(&device, None).next();

        assert_eq!(floors.lead_bounds, None);
    }
}
