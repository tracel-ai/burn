//! Crate-private holder mediating process-wide routine election ([`InstalledElector`]).

use super::RoutineElector;
use cubecl::{Device, client::Client};
use cubek::matmul::{MatmulKey, MatmulRace, MatmulRoutineSettings};
use cubek::reduce::{ReduceCandidate, ReduceKey};
use std::sync::OnceLock;

/// Process-wide elector slot populated by [`RoutineElector::install`].
static ELECTOR: OnceLock<&'static dyn RoutineElector> = OnceLock::new();

/// Mediates installation and lookups against a single-assignment [`RoutineElector`] slot.
pub struct InstalledElector {
    slot: &'static OnceLock<&'static dyn RoutineElector>,
}

impl InstalledElector {
    /// Returns a handle to the process-wide installed elector slot.
    pub fn global() -> Self {
        Self { slot: &ELECTOR }
    }

    /// Installs `elector` if no elector has been installed yet; ignores subsequent installs.
    pub fn install(&self, elector: &'static dyn RoutineElector) {
        let _ = self.slot.set(elector);
    }

    /// Queries the installed elector for the reduce routine elected for `key`.
    ///
    /// # Assumptions
    ///
    /// - `client` belongs to `device`.
    pub fn elect_reduce(
        &self,
        client: &Client,
        device: &Device,
        key: &ReduceKey,
    ) -> Option<ReduceCandidate> {
        self.slot.get()?.elect_reduce(client, device, key)
    }

    /// Queries the installed elector for the matmul routine elected for `key` in `race`.
    ///
    /// # Assumptions
    ///
    /// - `client` belongs to `device`.
    #[cfg_attr(not(feature = "autotune"), allow(dead_code))]
    pub fn elect_matmul(
        &self,
        race: MatmulRace,
        client: &Client,
        device: &Device,
        key: &MatmulKey,
    ) -> Option<MatmulRoutineSettings> {
        self.slot.get()?.elect_matmul(race, client, device, key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Geometry;
    use cubek::matmul::kernels::OperandMetadata;
    use cubek::matmul::{MatmulReading, OperandKind, OperandLayout};
    use cubek::microkernel::matmul::MatmulDestination;
    use cubek::reduce::{ReduceElements, ReduceOperation};
    use cubek::std::devices;
    use cubek::std::matmul_dimensions::N;

    struct StubElector {
        returns_some: bool,
    }

    impl RoutineElector for StubElector {
        fn elect_reduce(
            &self,
            _client: &Client,
            _device: &Device,
            _key: &ReduceKey,
        ) -> Option<ReduceCandidate> {
            self.returns_some
                .then(|| ReduceCandidate::list(&devices::h100()).into_iter().next())
                .flatten()
        }

        fn elect_matmul(
            &self,
            _race: MatmulRace,
            _client: &Client,
            _device: &Device,
            _key: &MatmulKey,
        ) -> Option<MatmulRoutineSettings> {
            self.returns_some
                .then_some(MatmulRoutineSettings::FALLBACK[0])
        }
    }

    fn sample_keys() -> (ReduceKey, MatmulKey) {
        let f32_elem = ElemType::Float(FloatKind::F32);
        let reduce_key = ReduceKey::stated(
            &Geometry::row_major(&[4, 8]),
            &Geometry::row_major(&[4, 1]),
            1,
            ReduceOperation::Sum,
            ReduceElements::for_operation(ReduceOperation::Sum, f32_elem, None),
        );
        let meta = burn_std::Metadata::new([4, 4], [4, 1]);
        let operand = OperandMetadata {
            meta: &meta,
            kind: OperandKind::Float,
            elem: f32_elem,
            start_bytes: 0,
        };
        let matmul_key = MatmulKey::from_metadata(
            f32_elem,
            operand,
            operand,
            OperandLayout::Along(N),
            None,
            0,
            MatmulDestination::Buffer,
            MatmulReading::AsStored,
            false,
            None,
        );
        (reduce_key, matmul_key)
    }

    #[test]
    fn returns_none_before_install() {
        static UNINSTALLED: OnceLock<&'static dyn RoutineElector> = OnceLock::new();

        let elector = InstalledElector { slot: &UNINSTALLED };
        let device = cubecl::test_device();
        let client = device.client();
        let (reduce_key, matmul_key) = sample_keys();
        assert!(
            elector
                .elect_reduce(&client, &device, &reduce_key)
                .is_none()
        );
        assert!(
            elector
                .elect_matmul(MatmulRace::ManyRows, &client, &device, &matmul_key)
                .is_none()
        );
    }

    #[test]
    fn install_returns_elected_routines_and_ignores_second_install() {
        static SLOT: OnceLock<&'static dyn RoutineElector> = OnceLock::new();
        static PRIMARY: StubElector = StubElector { returns_some: true };
        static SECONDARY: StubElector = StubElector {
            returns_some: false,
        };

        let elector = InstalledElector { slot: &SLOT };
        let device = cubecl::test_device();
        let client = device.client();
        let (reduce_key, matmul_key) = sample_keys();

        elector.install(&PRIMARY);
        assert!(
            elector
                .elect_reduce(&client, &device, &reduce_key)
                .is_some()
        );
        assert_eq!(
            elector.elect_matmul(MatmulRace::ManyRows, &client, &device, &matmul_key),
            Some(MatmulRoutineSettings::FALLBACK[0])
        );

        elector.install(&SECONDARY);
        assert!(
            elector
                .elect_reduce(&client, &device, &reduce_key)
                .is_some()
        );
        assert_eq!(
            elector.elect_matmul(MatmulRace::ManyRows, &client, &device, &matmul_key),
            Some(MatmulRoutineSettings::FALLBACK[0])
        );
    }
}
