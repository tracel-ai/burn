//! The backward of every component, entered at the path its forward was.
//!
//! Autodiff runs every step of a backward from one call, so without this all of a backward's
//! work lands on the component open around that call. Each operation recorded while a component
//! is open keeps that component, and its step is run with the same path entered again, below the
//! components still open around the backward: `train step › backward › block › conv2d`. Each
//! component's backward is declared once per run, with the floor [`Bounds::backward`] derives from
//! its forward's, so it is scored as its forward is.

use alloc::boxed::Box;
use alloc::vec::Vec;
use std::collections::HashSet;
use std::sync::Arc;

use burn_autodiff::scope::{StepScope, StepScoper, StepScoping};

use crate::observer::{OpenComponent, innermost_open};
use crate::{Bounds, Declaration, Tag, observing};

/// Has autodiff run each backward step under the components its operation was recorded in.
pub(crate) fn install() {
    BackwardPlacer.install();
}

/// Places each step of a backward at the path its operation was recorded at.
struct BackwardPlacer;

impl StepScoper for BackwardPlacer {
    fn capture(&self) -> Option<StepScope> {
        observing()?;
        innermost_open().map(|component| component as StepScope)
    }

    fn scoping(&self) -> Box<dyn StepScoping> {
        Box::new(Reentry {
            around: innermost_open()
                .map(|component| component.path())
                .unwrap_or_default(),
            entered: Vec::new(),
            declared: HashSet::new(),
        })
    }
}

/// The forward components one backward has entered again.
struct Reentry {
    /// The components open when the backward began, outermost first: the steps' components are
    /// entered below them, and a recorded path that starts with some of them skips those. Position
    /// Usage.
    around: Vec<Arc<OpenComponent>>,
    /// The forward components entered again, outermost first, each with the tag that holds its
    /// backward open. Arrival Usage, from the innermost end.
    entered: Vec<(Arc<OpenComponent>, Tag)>,
    /// The forward components whose backward has been declared with its floor. Membership Usage.
    declared: HashSet<Recorded>,
}

impl StepScoping for Reentry {
    fn enter(&mut self, scope: Option<&StepScope>) {
        let path = scope
            .and_then(|scope| scope.clone().downcast::<OpenComponent>().ok())
            .map(|component| component.path())
            .unwrap_or_default();
        let below = &path[shared(&path, &self.around)..];
        let open: Vec<_> = self
            .entered
            .iter()
            .map(|(component, _)| component.clone())
            .collect();
        self.leave_to(shared(below, &open));

        let Some(observing) = observing() else {
            return;
        };
        for component in &below[self.entered.len()..] {
            // The floor goes on the first entry only, so a backward its steps enter several
            // times is charged it once, and the timed run, which declares none, enters the same
            // components in the same order.
            let bounds = component
                .bounds
                .filter(|_| self.declared.insert(Recorded(component.clone())))
                .map(Bounds::backward);
            let tag = observing.enter(Declaration {
                label: &component.label,
                variant: component.variant.as_deref(),
                site: component.site,
                bounds,
            });
            self.entered.push((component.clone(), tag));
        }
    }
}

impl Reentry {
    /// Leaves the innermost entered components until `depth` are left open.
    fn leave_to(&mut self, depth: usize) {
        // One at a time: a tag closes the innermost open component, so they close innermost first.
        while self.entered.len() > depth {
            self.entered.pop();
        }
    }
}

impl Drop for Reentry {
    fn drop(&mut self) {
        self.leave_to(0);
    }
}

/// How many components `path` and `other` share from the outermost.
fn shared(path: &[Arc<OpenComponent>], other: &[Arc<OpenComponent>]) -> usize {
    path.iter()
        .zip(other)
        .take_while(|(a, b)| Arc::ptr_eq(a, b))
        .count()
}

/// A forward component, the same one only as itself: two entries of one label are two.
struct Recorded(Arc<OpenComponent>);

impl PartialEq for Recorded {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Recorded {}

impl core::hash::Hash for Recorded {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).hash(state);
    }
}

#[cfg(test)]
mod tests {
    use burn_tensor::{Device, Tensor};

    use crate::observed::entered;
    use crate::{Bounds, compute};

    /// What the expansion names, as a crate depending on `burn` sees it.
    mod burn {
        pub use crate as instrument;
    }

    /// A layer with a floor, doubling what it is given.
    struct Doubler;

    impl Doubler {
        fn bounds(&self, _x: &Tensor<1>) -> Bounds {
            Bounds {
                read: 8,
                write: 4,
                flops: 2,
            }
        }

        #[compute(label = "double", bounds = Self::bounds)]
        fn forward(&self, x: Tensor<1>) -> Tensor<1> {
            x * 2.0
        }
    }

    /// The call that runs the backward, a component of its own.
    struct Step;

    impl Step {
        #[compute(label = "backward")]
        fn backward(&self, loss: Tensor<1>) {
            drop(loss.backward());
        }
    }

    /// A layer's backward is entered again below the backward's own component, with the floor
    /// derived from its forward's; work recorded outside every component stays on the backward.
    #[test]
    fn a_layer_backward_is_entered_where_its_forward_was() {
        let device = Device::flex().autodiff();
        let run = entered(|| {
            let x = Tensor::<1>::ones([4], &device).require_grad();
            let loss = Doubler.forward(x).sum();
            Step.backward(loss);
        });

        assert_eq!(
            run.events(),
            [
                "+double:-:12",
                "-",
                "+backward:-:-",
                "+double:-:20",
                "-",
                "-"
            ],
            "the backward of `double` reads 12 bytes and writes 8, under `backward`"
        );
    }
}
