use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;
use burn_std::sync::Mutex;

use super::{CandidatePriority, TuneCandidate};

/// Places each candidate of a list for a key without recomputing earlier candidates' blueprints
/// for every position: the duplicate mask of each recent key is computed once in one pass over
/// the list, then indexed by position.
pub struct PriorityResolver<K, C> {
    /// The candidates in list order (Position Usage).
    candidates: Arc<[C]>,
    /// Duplicate masks of the keys resolved last, oldest first: looked up by key (Keyed Usage)
    /// and oldest dropped once full (Arrival Usage). Each mask has one entry per candidate in
    /// list order (Position Usage), `true` where an earlier candidate compiles the same launch.
    repeats: Mutex<VecDeque<(K, Arc<[bool]>)>>,
}

impl<K: PartialEq + Clone, C: TuneCandidate<Key = K>> PriorityResolver<K, C> {
    /// A resolver over `candidates`, having checked no key yet.
    pub fn new(candidates: Arc<[C]>) -> Self {
        Self {
            candidates,
            repeats: Mutex::new(VecDeque::new()),
        }
    }

    /// Where `candidates[position]` goes in a round for `key`, or `None` where an earlier
    /// candidate of the list compiles the same launch — the same answer as
    /// [`super::priority_of`], asking each candidate for its blueprint once a key rather than
    /// once per later candidate.
    pub fn resolve(&self, position: usize, key: &K) -> Option<CandidatePriority> {
        let repeats = self.repeats_for(key);
        (!repeats[position]).then(|| self.candidates[position].priority(key))
    }
}

impl<K: PartialEq + Clone, C: TuneCandidate<Key = K>> PriorityResolver<K, C> {
    /// The most keys kept: a model's handful of shapes per autotune set.
    const RECENT_KEY_COUNT: usize = 16;

    /// The duplicate mask for `key`, read from cache or computed in one pass over the list.
    fn repeats_for(&self, key: &K) -> Arc<[bool]> {
        if let Some((_, mask)) = self.repeats.lock().iter().find(|(kept, _)| kept == key) {
            return mask.clone();
        }
        let mask = repeats_of(&self.candidates, key);
        let mut repeats = self.repeats.lock();
        if let Some((_, kept)) = repeats.iter().find(|(k, _)| k == key) {
            return kept.clone();
        }
        if repeats.len() == Self::RECENT_KEY_COUNT {
            repeats.pop_front();
        }
        repeats.push_back((key.clone(), mask.clone()));
        mask
    }
}

/// For each candidate in `candidates`, whether an earlier candidate compiles the same launch for
/// `key`, asking each candidate for its blueprint once.
fn repeats_of<C: TuneCandidate>(candidates: &[C], key: &C::Key) -> Arc<[bool]> {
    let mut seen: Vec<C::Blueprint> = Vec::new();
    candidates
        .iter()
        .map(|candidate| record_blueprint(&mut seen, candidate.blueprint(key)))
        .collect()
}

/// Whether `compiled` matches a blueprint already in `seen`; otherwise records it in `seen`.
fn record_blueprint<B: PartialEq>(seen: &mut Vec<B>, compiled: Option<B>) -> bool {
    let Some(blueprint) = compiled else {
        return false;
    };
    if seen.contains(&blueprint) {
        return true;
    }
    seen.push(blueprint);
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::priority_of;
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct Counted {
        lowered: u32,
        compiles: Option<u8>,
        blueprint_calls: Arc<AtomicUsize>,
    }

    impl TuneCandidate for Counted {
        type Strategy = u32;
        type Key = u32;
        type Blueprint = u8;

        fn strategy(&self) -> &u32 {
            &self.lowered
        }

        fn priority(&self, _key: &u32) -> CandidatePriority {
            CandidatePriority::FIRST.lowered(self.lowered)
        }

        fn blueprint(&self, _key: &u32) -> Option<u8> {
            self.blueprint_calls.fetch_add(1, Ordering::Relaxed);
            self.compiles
        }
    }

    #[test]
    fn resolver_matches_priority_of_and_reads_each_blueprint_once() {
        let blueprint_calls = Arc::new(AtomicUsize::new(0));
        let make = |lowered, compiles| Counted {
            lowered,
            compiles,
            blueprint_calls: blueprint_calls.clone(),
        };
        let candidates: Arc<[Counted]> = Arc::from([
            make(3, Some(1)),
            make(0, Some(1)),
            make(2, None),
            make(1, Some(2)),
            make(4, None),
            make(5, Some(2)),
        ]);
        let resolver = PriorityResolver::new(candidates.clone());
        let resolved: Vec<_> = (0..candidates.len())
            .map(|position| resolver.resolve(position, &7))
            .collect();

        assert_eq!(blueprint_calls.load(Ordering::Relaxed), candidates.len());
        let expected: Vec<_> = (0..candidates.len())
            .map(|position| priority_of(&candidates, position, &7))
            .collect();
        assert_eq!(resolved, expected);
    }

    #[test]
    fn resolver_evicts_oldest_key_once_full() {
        let blueprint_calls = Arc::new(AtomicUsize::new(0));
        let candidates: Arc<[Counted]> = Arc::from([
            Counted {
                lowered: 0,
                compiles: Some(1),
                blueprint_calls: blueprint_calls.clone(),
            },
            Counted {
                lowered: 1,
                compiles: Some(1),
                blueprint_calls: blueprint_calls.clone(),
            },
        ]);
        let resolver = PriorityResolver::new(candidates.clone());
        let total = PriorityResolver::<u32, Counted>::RECENT_KEY_COUNT as u32 + 2;
        for key in 0..total {
            assert!(resolver.resolve(0, &key).is_some());
            assert!(resolver.resolve(1, &key).is_none());
        }

        // Key 0 was evicted once more than `RECENT_KEY_COUNT` keys were resolved.
        let before = blueprint_calls.load(Ordering::Relaxed);
        assert!(resolver.resolve(0, &0).is_some());
        assert_eq!(
            blueprint_calls.load(Ordering::Relaxed) - before,
            candidates.len()
        );
    }
}
