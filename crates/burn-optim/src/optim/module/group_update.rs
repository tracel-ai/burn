use super::{DynOptimizer, GroupParameter};
use alloc::vec::Vec;
use core::slice;

/// The parameters participating in one [`GroupOptimizer`](crate::GroupOptimizer) update.
///
/// # Guarantees
///
/// Entries follow module mapping order. Each parameter ID appears once,
/// even when the module contains multiple references to the parameter.
pub struct GroupUpdate {
    /// Arrival order for inspection and writeback.
    parameters: Vec<GroupParameter>,
}

impl GroupUpdate {
    /// Inspect the group before consuming tensors for the update.
    pub fn iter(&self) -> slice::Iter<'_, GroupParameter> {
        self.parameters.iter()
    }

    /// Borrow each entry for an individual or batched update.
    pub fn iter_mut(&mut self) -> slice::IterMut<'_, GroupParameter> {
        self.parameters.iter_mut()
    }

    /// Apply one prepared optimizer to every entry at its effective learning rate.
    ///
    /// # Panics
    ///
    /// Panics if a gradient has already been consumed.
    pub fn step_each(&mut self, optimizer: &dyn DynOptimizer) {
        for parameter in self {
            parameter.step(optimizer);
        }
    }
}

impl GroupUpdate {
    pub(crate) fn new() -> Self {
        Self {
            parameters: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, parameter: GroupParameter) {
        self.parameters.push(parameter);
    }

    pub(crate) fn into_parameters(self) -> impl Iterator<Item = GroupParameter> {
        self.parameters.into_iter()
    }
}

impl<'a> IntoIterator for &'a GroupUpdate {
    type Item = &'a GroupParameter;
    type IntoIter = slice::Iter<'a, GroupParameter>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut GroupUpdate {
    type Item = &'a mut GroupParameter;
    type IntoIter = slice::IterMut<'a, GroupParameter>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}
