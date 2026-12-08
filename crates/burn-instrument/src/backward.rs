//! The backward of every component, entered at the same path as its forward, inside the
//! components open around the backward.
//!
//! A forward that checkpointing recomputes runs inside the backward step that needs it, so its
//! kernels count toward that step's component.

use alloc::boxed::Box;
use alloc::vec::Vec;
use std::collections::HashSet;
use std::sync::Arc;

use burn_autodiff::scope::{ScopeCapturer, StepPlacer, StepScope};

use crate::open::{OpenComponent, innermost_open, path_to};
use crate::{Declaration, Tag, observing};

/// Captures the innermost component each operation is recorded in.
pub struct ComponentScopeCapturer;

impl ScopeCapturer for ComponentScopeCapturer {
    fn capture(&self) -> Option<StepScope> {
        observing()?;
        innermost_open().map(|component| component as StepScope)
    }

    fn placer(&self) -> Box<dyn StepPlacer> {
        Box::new(ComponentStepPlacer {
            around: path_to(innermost_open()),
            entered: Vec::new(),
            declared: HashSet::new(),
        })
    }
}

/// Enters the forward components of each step of one backward again.
struct ComponentStepPlacer {
    /// The components open when the backward began, outermost first, compared from the outermost
    /// with the path of each step.
    around: Vec<Arc<OpenComponent>>,
    /// The forward components entered again, outermost first, each with the tag that holds its
    /// backward open: pushed and popped at the innermost end.
    entered: Vec<(Arc<OpenComponent>, Tag)>,
    /// The forward components whose backward has been declared with its floor, asked whether one
    /// was already.
    declared: HashSet<ComponentKey>,
}

impl StepPlacer for ComponentStepPlacer {
    fn place(&mut self, scope: Option<&StepScope>) {
        let recorded = scope.map(|scope| {
            scope
                .clone()
                .downcast::<OpenComponent>()
                .expect("a placer is given only the scopes its own capturer captured")
        });
        let path = path_to(recorded);
        let below = &path[shared(&path, &self.around)..];
        let kept = shared(below, self.entered.iter().map(|(component, _)| component));
        self.leave_to_depth(kept);

        let Some(observing) = observing() else {
            return;
        };
        for component in &below[kept..] {
            // A component's backward is entered again each time its steps resume after another
            // component's. Only the first entry declares the bounds, so they count once.
            let bounds = component
                .backward
                .filter(|_| self.declared.insert(ComponentKey(component.clone())));
            let tag = observing.enter_priced(Declaration {
                label: &component.label,
                variant: component.variant.as_deref(),
                site: component.site,
                bounds,
            });
            self.entered.push((component.clone(), tag));
        }
    }
}

impl ComponentStepPlacer {
    /// Leaves the innermost entered components until `depth` are left open.
    fn leave_to_depth(&mut self, depth: usize) {
        // One at a time: a tag closes the innermost open component, so they close innermost first.
        while self.entered.len() > depth {
            self.entered.pop();
        }
    }
}

impl Drop for ComponentStepPlacer {
    fn drop(&mut self) {
        self.leave_to_depth(0);
    }
}

/// How many components `path` and `other` share from the outermost.
fn shared<'a>(
    path: &[Arc<OpenComponent>],
    other: impl IntoIterator<Item = &'a Arc<OpenComponent>>,
) -> usize {
    path.iter()
        .zip(other)
        .take_while(|(a, b)| Arc::ptr_eq(a, b))
        .count()
}

/// A forward component, equal only to itself: two entries of one label are two keys.
struct ComponentKey(Arc<OpenComponent>);

impl PartialEq for ComponentKey {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ComponentKey {}

impl core::hash::Hash for ComponentKey {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).hash(state);
    }
}

#[cfg(test)]
mod tests {
    use burn_tensor::{Device, Tensor};

    use crate::observed::{entered, entered_at_lead};
    use crate::{Bounds, compute};

    mod burn {
        pub use crate as instrument;
    }

    /// Doubles its input, with a floor priced for the device and for the lead alike.
    struct Doubler;

    impl Doubler {
        fn bounds(&self, _x: &Tensor<1>) -> Bounds {
            crate::pricing_lead();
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

    /// Triples its input, with a backward floor of its own priced for the device and for the lead
    /// alike.
    struct Tripler;

    impl Tripler {
        fn bounds(&self, _x: &Tensor<1>) -> Bounds {
            Bounds {
                read: 8,
                write: 4,
                flops: 2,
            }
        }

        fn backward_bounds(&self, _x: &Tensor<1>) -> Bounds {
            crate::pricing_lead();
            Bounds {
                read: 4,
                write: 2,
                flops: 0,
            }
        }

        #[compute(label = "triple", bounds = Self::bounds, backward = Self::backward_bounds)]
        fn forward(&self, x: Tensor<1>) -> Tensor<1> {
            x * 3.0
        }
    }

    /// Halves its input, with a backward floor of its own that does not price the lead's share.
    struct Halver;

    impl Halver {
        fn backward_bounds(&self, _x: &Tensor<1>) -> Bounds {
            Bounds {
                read: 4,
                write: 2,
                flops: 0,
            }
        }

        #[compute(label = "halve", backward = Self::backward_bounds)]
        fn forward(&self, x: Tensor<1>) -> Tensor<1> {
            x * 0.5
        }
    }

    /// Records one operation at depth 1 and one at depth 3 in a single entry, with the depth 2
    /// one of `branch` between them in the backward.
    struct Joiner;

    impl Joiner {
        fn bounds(&self, _x: &Tensor<1>, _branch: &Tensor<1>) -> Bounds {
            Bounds {
                read: 8,
                write: 4,
                flops: 2,
            }
        }

        #[compute(label = "join", bounds = Self::bounds)]
        fn forward(&self, x: Tensor<1>, branch: Tensor<1>) -> Tensor<1> {
            (x * 2.0) * branch
        }
    }

    /// Records one operation at depth 1 and one at depth 2.
    struct Brancher;

    impl Brancher {
        #[compute(label = "branch")]
        fn forward(&self, x: Tensor<1>) -> Tensor<1> {
            (x * 3.0) * 5.0
        }
    }

    /// Makes a leaf that requires a gradient.
    struct Maker;

    impl Maker {
        #[compute(label = "make")]
        fn make(&self, device: &Device) -> Tensor<1> {
            Tensor::<1>::ones([4], device).require_grad()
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

    fn device() -> Device {
        Device::flex().autodiff()
    }

    fn leaf() -> Tensor<1> {
        Tensor::<1>::ones([4], &device()).require_grad()
    }

    #[test]
    fn a_layer_backward_is_entered_below_the_backward() {
        let run = entered(|| {
            let loss = Doubler.forward(leaf()).sum();
            Step.backward(loss);
        });

        assert_eq!(run.lines(), ["double", "backward (unpriced)", "  double"]);
    }

    /// The forward reads 8 bytes and writes 4: its backward reads 12 and writes 8.
    #[test]
    fn a_layer_backward_declares_the_backward_of_its_forwards_bounds() {
        let run = entered(|| {
            let loss = Doubler.forward(leaf()).sum();
            Step.backward(loss);
        });

        assert_eq!(run.events()[3], "+double:-:20");
    }

    #[test]
    fn a_layer_backward_keeps_its_bounds_in_the_leads_pricing_run() {
        let run = entered_at_lead(|| {
            let loss = Doubler.forward(leaf()).sum();
            Step.backward(loss);
        });

        assert_eq!(run.events()[3], "+double:-:20");
    }

    #[test]
    fn a_layer_backward_declares_its_own_backward_bounds() {
        let run = entered(|| {
            let loss = Tripler.forward(leaf()).sum();
            Step.backward(loss);
        });

        assert_eq!(run.events()[3], "+triple:-:6");
    }

    #[test]
    fn a_layer_backward_keeps_its_own_bounds_priced_at_the_lead() {
        let run = entered_at_lead(|| {
            let loss = Tripler.forward(leaf()).sum();
            Step.backward(loss);
        });

        assert_eq!(run.events()[3], "+triple:-:6");
    }

    #[test]
    fn a_layer_backward_drops_its_own_bounds_not_priced_at_the_lead() {
        let run = entered_at_lead(|| {
            let loss = Halver.forward(leaf()).sum();
            Step.backward(loss);
        });

        assert_eq!(run.events()[3], "+halve:-:-");
    }

    /// `join` is entered again after `branch`'s step, and declares its bounds on its first entry
    /// only.
    #[test]
    fn a_layer_entered_again_declares_its_backward_bounds_once() {
        let run = entered(|| {
            let x = leaf();
            let loss = Joiner.forward(x.clone(), Brancher.forward(x)).sum();
            Step.backward(loss);
        });

        let lines = run.lines();
        let backward = lines.iter().position(|line| line.starts_with("backward"));
        let joins: Vec<_> = lines[backward.unwrap()..]
            .iter()
            .filter(|line| line.trim_start().starts_with("join"))
            .collect();
        assert_eq!(joins, ["  join", "  join (unpriced)"]);
    }

    #[test]
    fn work_recorded_outside_every_component_stays_on_the_backward() {
        let run = entered(|| {
            let loss = (leaf() * 2.0).sum();
            Step.backward(loss);
        });

        assert_eq!(run.lines(), ["backward (unpriced)"]);
    }

    #[test]
    fn work_recorded_unobserved_stays_on_the_backward() {
        let loss = Doubler.forward(leaf()).sum();
        let run = entered(|| Step.backward(loss));

        assert_eq!(run.lines(), ["backward (unpriced)"]);
    }

    /// A leaf's step does no work in the backward.
    #[test]
    fn a_leaf_made_inside_a_component_is_not_entered_again() {
        let run = entered(|| {
            let loss = (Maker.make(&device()) * 2.0).sum();
            Step.backward(loss);
        });

        assert_eq!(run.lines(), ["make (unpriced)", "backward (unpriced)"]);
    }
}
