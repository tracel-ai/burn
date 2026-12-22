#![cfg(all(feature = "client", feature = "server", feature = "websocket"))]

mod common;

use burn_backend::{
    Backend, EnvironmentError, EnvironmentId, PruneOptions, distributed::ReduceOperation,
    ops::CollectiveOps,
};
use burn_dispatch::{Dispatch, DispatchDevice};
use burn_flex::Flex;
use burn_remote::{
    ConnectError, DeviceQueryError,
    server::{
        AuthorizationRequest, BackendServer, ClientId, ServeError, TokenAuthorizer,
        WebSocketTransport,
    },
    telemetry::{OpClass, TelemetryEvent, TelemetryProbe, TelemetrySubscription},
};
use burn_std::id::ParamId;
use burn_tensor::{
    Bool, DType, Device, DeviceType, Distribution, Int, Tensor, TensorData, Tolerance, Transaction,
    distributed::{DistributedConfig, DistributedContext},
    quantization::{BlockScale, ScaleDtype},
    remote::RemoteHost,
    server::RemoteServer,
};
use common::{assert_same_bytes, int8_scheme, wire_floats, wire_schemes};
use serial_test::serial;

const TOKEN: &str = "fleet-token";

/// A 4 MiB tensor, which a session carries in several frames.
const MANY_FRAMES_LONG: usize = 1024 * 1024;

/// Far beyond what a bounded step here takes when it works, so only a hang reaches it.
const HANG_LIMIT: std::time::Duration = std::time::Duration::from_secs(10);

/// Far beyond what the concurrent rounds take when they work.
const CONCURRENT_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

/// The environment variable naming the server a `transfer_client` process dials.
const TRANSFER_CLIENT_SERVER: &str = "BURN_REMOTE_TRANSFER_CLIENT_SERVER";

/// The environment variable giving a `transfer_client` process its index, which sets the values
/// of its tensors.
const TRANSFER_CLIENT_INDEX: &str = "BURN_REMOTE_TRANSFER_CLIENT_INDEX";

/// What a `transfer_client` prints once connected, and after each round.
const TRANSFER_CLIENT_READY: &str = "transfer client ready";
const TRANSFER_CLIENT_DONE: &str = "transfer client round done";

/// Rounds of `two_clients_keep_their_own_transfers`, each one transfer per client.
const TRANSFER_ROUNDS: usize = 200;

/// Far beyond what every round of `two_clients_keep_their_own_transfers` takes when it works.
const TRANSFER_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

/// Run `body` on a worker thread and fail the test if it does not finish within `timeout`.
///
/// A hung worker cannot be killed, so the test thread panics and the process exit takes it away.
fn with_deadlock_watchdog<T: Send + 'static>(
    timeout: std::time::Duration,
    body: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let value = body();
        let _ = tx.send(());
        value
    });
    match rx.recv_timeout(timeout) {
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("Deadlock: still blocked after {timeout:?}")
        }
        Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => handle
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
    }
}

/// Serve `server` over WebSocket on a port the OS picks, returning the host to dial.
///
/// The listener is bound before this returns, so a client can connect at once.
fn serve(rt: &tokio::runtime::Runtime, server: BackendServer<Flex>) -> RemoteHost {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let host = host_of(&listener);
    let serving = server.serve_async(WebSocketTransport::from_listener(listener));
    rt.spawn(async move { serving.await.unwrap() });
    host
}

/// Bind `address` again once a stopped server has freed it. Another test's socket on an
/// OS-picked port can hold it for a moment.
fn rebind(address: std::net::SocketAddr) -> std::net::TcpListener {
    for _ in 0..50 {
        match std::net::TcpListener::bind(address) {
            Ok(listener) => return listener,
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(100)),
        }
    }
    panic!("{address} stayed taken after its server stopped");
}

/// A server restarted on its port: the host, and the device connected before the restart, seen
/// to have ended by a failed read.
fn restarted_server(rt: &tokio::runtime::Runtime) -> (RemoteHost, Device) {
    let serve = |listener| {
        rt.spawn(
            BackendServer::<Flex>::new(vec![Default::default()])
                .serve_async(WebSocketTransport::from_listener(listener)),
        )
    };
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let host = host_of(&listener);
    let first = serve(listener);

    let old = Device::remote_options(&host).init().unwrap();
    let doubled = Tensor::<1>::from_floats([1.0], &old) * 2.0;
    assert_eq!(doubled.try_into_vec_as::<f32>().unwrap(), vec![2.0]);

    first.abort();
    assert!(rt.block_on(first).unwrap_err().is_cancelled());
    // A read fails only once the client has seen the session end, which a reconnect relies on.
    let stale = old.clone();
    with_deadlock_watchdog(HANG_LIMIT, move || {
        let read = (Tensor::<1>::from_floats([1.0], &stale) * 2.0).try_into_data();
        assert!(read.is_err(), "a session outlived its server: {read:?}");
    });

    serve(rebind(address));
    (host, old)
}

fn host_of(listener: &std::net::TcpListener) -> RemoteHost {
    RemoteHost::websocket(&format!("ws://{}", listener.local_addr().unwrap()))
}

/// The error `serving` stops with, which it must do within the hang limit.
fn serve_error(serving: impl Future<Output = Result<(), ServeError>>) -> ServeError {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async { tokio::time::timeout(HANG_LIMIT, serving).await })
        .expect("the server is still serving")
        .unwrap_err()
}

#[test]
fn a_device_the_server_does_not_host_is_an_error() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));

    let result = Device::remote_options(&host).device_index(1).init();

    assert!(
        matches!(
            result,
            Err(ConnectError::NoSuchDevice {
                device_count: 1,
                ..
            })
        ),
        "{result:?}"
    );
    rt.shutdown_background();
}

#[test]
fn only_a_websocket_client_with_the_token_is_admitted() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default()])
            .with_authorizer(TokenAuthorizer::new(TOKEN).unwrap()),
    );

    let refused = Device::remote_options(&host.clone().with_credential("wrong-token")).init();
    assert!(
        matches!(refused, Err(ConnectError::Unauthorized)),
        "{refused:?}"
    );
    Device::remote_options(&host.with_credential(TOKEN))
        .init()
        .unwrap();

    rt.shutdown_background();
}

/// A server reads at most 64 KiB from a client before admitting it, so a larger credential can
/// never pass, and is refused before a session is opened for it.
#[test]
fn a_credential_too_large_for_the_handshake_is_refused_before_connecting() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));

    let refused = Device::remote_options(&host.with_credential(vec![b'x'; 64 * 1024 + 1])).init();

    assert!(
        matches!(refused, Err(ConnectError::InvalidConfiguration { .. })),
        "{refused:?}"
    );
    rt.shutdown_background();
}

#[test]
fn a_websocket_authorizer_sees_the_client_by_its_address() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let (seen, clients) = std::sync::mpsc::channel();
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default()]).with_authorizer(
            move |request: AuthorizationRequest<'_>| {
                seen.send(request.client).map_err(|err| err.to_string())
            },
        ),
    );

    Device::remote_options(&host).init().unwrap();

    let client = clients.try_recv().unwrap();
    assert!(
        matches!(client, ClientId::WebSocket(address) if address.ip().is_loopback()),
        "{client:?}"
    );
    rt.shutdown_background();
}

#[test]
fn a_server_that_never_starts_is_unreachable_once_the_retries_run_out() {
    // Bound but never listening: every dial is refused, and no other socket can take the port.
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let host = RemoteHost::websocket(&format!("ws://{}", socket.local_addr().unwrap()));

    with_deadlock_watchdog(std::time::Duration::from_secs(60), move || {
        let result = Device::remote_options(&host).init();
        assert!(
            matches!(result, Err(ConnectError::Unreachable { .. })),
            "{result:?}"
        );
    });
    drop(socket);
}

#[test]
fn a_dial_waits_for_a_websocket_server_that_starts_late() {
    // Past the first retries, well inside the retry window.
    const SERVER_LATE_BY: std::time::Duration = std::time::Duration::from_millis(700);
    const LISTEN_BACKLOG: u32 = 128;

    // Bound but not listening: dials are refused, and no other socket can take the port.
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let host = RemoteHost::websocket(&format!("ws://{}", socket.local_addr().unwrap()));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.spawn(async move {
        tokio::time::sleep(SERVER_LATE_BY).await;
        let listener = socket.listen(LISTEN_BACKLOG).unwrap().into_std().unwrap();
        BackendServer::<Flex>::new(vec![Default::default()])
            .serve_async(WebSocketTransport::from_listener(listener))
            .await
            .unwrap();
    });

    with_deadlock_watchdog(std::time::Duration::from_secs(30), move || {
        let device = Device::remote_options(&host).init().unwrap();
        let output = Tensor::<1>::from_floats([1.0, 2.0], &device) * 2.0;
        assert_eq!(output.try_into_vec_as::<f32>().unwrap(), vec![2.0, 4.0]);
    });

    rt.shutdown_background();
}

/// A `transfer_client` process, killed when dropped if still running.
struct TransferClient {
    index: usize,
    child: std::process::Child,
    rounds: std::process::ChildStdin,
    lines: std::io::Lines<std::io::BufReader<std::process::ChildStdout>>,
}

impl TransferClient {
    fn spawn(address: &str, index: usize) -> Self {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["transfer_client", "--exact", "--ignored", "--nocapture"])
            .env(TRANSFER_CLIENT_SERVER, address)
            .env(TRANSFER_CLIENT_INDEX, index.to_string())
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let rounds = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let lines = std::io::BufRead::lines(std::io::BufReader::new(stdout));
        Self {
            index,
            child,
            rounds,
            lines,
        }
    }

    /// Wait for the client to print `marker`, which libtest may prefix with the test's name.
    fn wait_for(&mut self, marker: &str) {
        for line in self.lines.by_ref() {
            if line.unwrap().ends_with(marker) {
                return;
            }
        }
        let status = self.child.wait().unwrap();
        panic!("transfer client {} stopped with {status}", self.index);
    }

    fn start_round(&mut self) {
        std::io::Write::write_all(&mut self.rounds, b"go\n").unwrap();
    }

    fn wait(&mut self) {
        let status = self.child.wait().unwrap();
        assert!(
            status.success(),
            "transfer client {} stopped with {status}",
            self.index
        );
    }
}

impl Drop for TransferClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn two_clients_keep_their_own_transfers() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("ws://{}", listener.local_addr().unwrap());
    let serving = BackendServer::<Flex>::new(vec![Default::default(), Default::default()])
        .serve_async(WebSocketTransport::from_listener(listener));
    rt.spawn(async move { serving.await.unwrap() });

    // Each round starts in both processes at once, so their transfers are in flight together and
    // any id the two clients share meets in the server's one registry.
    let mut clients = [0, 1].map(|index| TransferClient::spawn(&address, index));
    with_deadlock_watchdog(TRANSFER_LIMIT, move || {
        clients
            .iter_mut()
            .for_each(|client| client.wait_for(TRANSFER_CLIENT_READY));
        for _ in 0..TRANSFER_ROUNDS {
            clients.iter_mut().for_each(TransferClient::start_round);
            clients
                .iter_mut()
                .for_each(|client| client.wait_for(TRANSFER_CLIENT_DONE));
        }
        // Let clients finish teardown and flush coverage before Drop's forced cleanup.
        clients.iter_mut().for_each(TransferClient::wait);
    });
    rt.shutdown_background();
}

/// One client of `two_clients_keep_their_own_transfers`, in a process of its own so that it
/// connects as a client of its own. Each round, started by a line on stdin, moves a tensor between
/// the server's two devices and checks that it arrives as it left.
#[test]
#[ignore = "started by two_clients_keep_their_own_transfers"]
fn transfer_client() {
    let (Ok(address), Ok(index)) = (
        std::env::var(TRANSFER_CLIENT_SERVER),
        std::env::var(TRANSFER_CLIENT_INDEX),
    ) else {
        return;
    };
    let index: usize = index.parse().unwrap();
    let host = RemoteHost::websocket(&address);
    let devices = [0, 1].map(|device| {
        Device::remote_options(&host)
            .device_index(device)
            .init()
            .unwrap()
    });
    println!("{TRANSFER_CLIENT_READY}");

    with_deadlock_watchdog(TRANSFER_LIMIT, move || {
        let mut rounds = std::io::stdin().lines();
        for round in 0..TRANSFER_ROUNDS {
            rounds.next().unwrap().unwrap();
            let value = (index * TRANSFER_ROUNDS + round) as f32;
            let expected = TensorData::new(vec![value; 256], [256]);
            let moved = Tensor::<1>::from_data(expected.clone(), &devices[round % 2])
                .to_device(&devices[(round + 1) % 2]);
            moved.into_data().assert_eq(&expected, false);
            println!("{TRANSFER_CLIENT_DONE}");
        }
    });
}

#[test]
fn random_requests_keep_their_seeds_across_remote_reseeding() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()]),
    );
    let device = Device::remote_options(&host).init().unwrap();
    let other = Device::remote_options(&host)
        .device_index(1)
        .init()
        .unwrap();
    let float = || Tensor::<1>::random([12], Distribution::Default, &device);
    let int = || Tensor::<1, Int>::random([12], Distribution::Uniform(0., 1000.), &device);

    device.seed(7);
    let expected_float = float().into_data();
    let expected_int = int().into_data();
    device.seed(7);
    let pending_float = float();
    let pending_int = int();
    // Both server devices share Flex's implicit RNG; neither reset may affect these draws.
    other.seed(13);
    device.seed(19);
    pending_int.into_data().assert_eq(&expected_int, false);
    pending_float.into_data().assert_eq(&expected_float, false);
    rt.shutdown_background();
}

#[test]
fn a_link_between_two_servers_is_timed_at_each_size_asked() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host_1 = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let host_2 = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device_1 = Device::remote_options(&host_1).init().unwrap();
    let device_2 = Device::remote_options(&host_2).init().unwrap();

    let sizes = [1 << 20, 4096];

    let peaks = device_1.measure_link(&device_2, &sizes);

    assert_eq!(peaks.len(), sizes.len());
    assert!(
        peaks
            .iter()
            .all(|peak| peak.is_ok_and(|peak| peak.per_second > 0.0)),
        "{peaks:?}"
    );
    let reversed = device_1.measure_link(&device_2, &[4096, 1 << 20]);
    assert_eq!(reversed, [peaks[1], peaks[0]]);
    // A size no server serves does not keep an uncached one from being measured.
    let with_empty = device_1.measure_link(&device_2, &[0, 16 << 10]);
    assert_eq!(with_empty[0], Err(burn_tensor::PeakError::Unsupported));
    assert!(with_empty[1].is_ok(), "{with_empty:?}");

    rt.shutdown_background();
}

#[test]
fn a_remote_devices_host_link_is_timed_by_its_client() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();

    let uploads =
        device.measure_host_link(burn_tensor::HostTransfer::Upload, &[1 << 20, 0, u64::MAX]);
    let downloads = device.measure_host_link(burn_tensor::HostTransfer::Download, &[4096]);

    assert!(
        uploads[0].is_ok_and(|peak| peak.per_second > 0.0),
        "{uploads:?}"
    );
    assert_eq!(uploads[1], Err(burn_tensor::PeakError::Unsupported));
    assert_eq!(uploads[2], Err(burn_tensor::PeakError::Unsupported));
    assert!(
        downloads[0].is_ok_and(|peak| peak.per_second > 0.0),
        "{downloads:?}"
    );

    rt.shutdown_background();
}

#[test]
fn a_link_within_a_server_is_its_backends_to_answer() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()]),
    );
    let device_0 = Device::remote_options(&host).init().unwrap();
    let device_1 = Device::remote_options(&host)
        .device_index(1)
        .init()
        .unwrap();

    // Flex runs no link probe.
    assert_eq!(
        device_0.measure_link(&device_1, &[4096]),
        [Err(burn_tensor::PeakError::Unsupported)]
    );

    rt.shutdown_background();
}

#[test]
fn test_to_device_over_websocket() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();

    let host_1 = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let host_2 = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));

    let device_1 = Device::remote_options(&host_1).init().unwrap();
    let device_2 = Device::remote_options(&host_2).init().unwrap();

    // Some random input on device 1.
    let input_shape = [1, 28, 28];
    let input = Tensor::<3>::random(input_shape, Distribution::Default, &device_1);
    let numbers_expected: Vec<f32> = input.to_data().try_into_vec().unwrap();

    // Move tensor to device 2.
    let input = input.to_device(&device_2);
    let numbers: Vec<f32> = input.to_data().try_into_vec().unwrap();
    assert_eq!(numbers, numbers_expected);

    // Move tensor back to device 1.
    let input = input.to_device(&device_1);
    let numbers: Vec<f32> = input.into_data().try_into_vec().unwrap();
    assert_eq!(numbers, numbers_expected);

    rt.shutdown_background();
}

#[test]
fn ctc_loss_over_websocket_matches_its_closed_form() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();

    // Three frames, uniform over blank and one label. Six of the eight paths collapse to the
    // single-label target, so the loss is -ln(6/8).
    let log_probs = Tensor::<3>::full([3, 1, 2], 0.5f32.ln(), &device);
    let loss = burn_tensor::module::ctc_loss(
        log_probs,
        Tensor::<2, Int>::from_ints([[1]], &device),
        Tensor::<1, Int>::from_ints([3], &device),
        Tensor::<1, Int>::from_ints([1], &device),
        0,
    );

    let loss: Vec<f32> = loss.into_data().try_into_vec().unwrap();
    assert!((loss[0] - (8.0f32 / 6.0).ln()).abs() < 1e-5, "{loss:?}");

    rt.shutdown_background();
}

#[test]
fn a_transaction_returns_each_tensor_in_the_order_it_was_registered() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();

    let floats = Tensor::<1>::from_floats([1.0, 2.0], &device);
    let [first, ints, bools, second] = Transaction::default()
        .register(floats.clone())
        .register(Tensor::<1, Int>::from_ints([3, 4], &device))
        .register(Tensor::<1, Bool>::from_bool([true, false], &device))
        .register(floats * 10.0)
        .execute()
        .try_into()
        .unwrap();

    assert_eq!(first.iter::<f32>().collect::<Vec<_>>(), [1.0, 2.0]);
    assert_eq!(ints.iter::<i64>().collect::<Vec<_>>(), [3, 4]);
    assert_eq!(bools.iter::<bool>().collect::<Vec<_>>(), [true, false]);
    assert_eq!(second.iter::<f32>().collect::<Vec<_>>(), [10.0, 20.0]);

    rt.shutdown_background();
}

#[test]
fn a_transaction_reads_a_tensor_registered_twice() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();

    // The first read borrows the tensor and the second takes it, so their order matters.
    let tensor = Tensor::<1>::from_floats([1.0, 2.0], &device);
    let [first, second] = Transaction::default()
        .register(tensor.clone())
        .register(tensor)
        .execute()
        .try_into()
        .unwrap();

    assert_eq!(first.iter::<f32>().collect::<Vec<_>>(), [1.0, 2.0]);
    assert_eq!(second.iter::<f32>().collect::<Vec<_>>(), [1.0, 2.0]);

    rt.shutdown_background();
}

#[test]
fn a_transaction_reads_tensors_from_two_servers_in_order() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host_1 = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let host_2 = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device_1 = Device::remote_options(&host_1).init().unwrap();
    let device_2 = Device::remote_options(&host_2).init().unwrap();

    let [first, second, third] = Transaction::default()
        .register(Tensor::<1>::from_floats([1.0], &device_1))
        .register(Tensor::<1>::from_floats([2.0], &device_2))
        .register(Tensor::<1>::from_floats([3.0], &device_1))
        .execute()
        .try_into()
        .unwrap();

    assert_eq!(first.iter::<f32>().collect::<Vec<_>>(), [1.0]);
    assert_eq!(second.iter::<f32>().collect::<Vec<_>>(), [2.0]);
    assert_eq!(third.iter::<f32>().collect::<Vec<_>>(), [3.0]);

    rt.shutdown_background();
}

#[test]
fn a_tensor_quantizes_and_dequantizes_on_the_server() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();

    let floats = Tensor::<1>::from_floats([5.0, 0.0, 4.0, -12.7], &device);
    let quantized = floats.clone().quantize_dynamic(&int8_scheme(&device));

    let expected = TensorData::quantized(
        vec![50i8, 0, 40, -127],
        [4],
        int8_scheme(&device),
        &[0.1],
        None,
    );
    quantized.to_data().assert_eq(&expected, false);
    quantized
        .dequantize()
        .into_data()
        .assert_approx_eq::<f32>(&floats.into_data(), Tolerance::absolute(1e-1));

    rt.shutdown_background();
}

#[test]
fn a_quantized_tensor_stays_quantized_through_a_transpose() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();

    let floats = Tensor::<2>::from_floats([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &device);
    let transposed = floats
        .clone()
        .quantize_dynamic(&int8_scheme(&device))
        .transpose();

    let data = transposed.to_data();
    assert!(
        matches!(data.dtype(), DType::QFloat(_)),
        "{:?}",
        data.dtype()
    );
    transposed
        .dequantize()
        .into_data()
        .assert_approx_eq::<f32>(&floats.transpose().into_data(), Tolerance::absolute(1e-1));

    rt.shutdown_background();
}

#[test]
fn quantized_operands_multiply_on_the_server() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();
    let scheme = int8_scheme(&device);

    let lhs = Tensor::<2>::from_floats([[1.0, 2.0], [3.0, 4.0]], &device).quantize_dynamic(&scheme);
    let rhs = Tensor::<2>::from_floats([[2.0, 0.0], [1.0, 2.0]], &device).quantize_dynamic(&scheme);

    lhs.matmul(rhs).into_data().assert_approx_eq::<f32>(
        &TensorData::from([[4.0, 4.0], [10.0, 8.0]]),
        Tolerance::relative(2e-2),
    );

    rt.shutdown_background();
}

#[test]
fn a_float_and_a_quantized_operand_multiply_into_the_float_dtype() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();

    let floats = Tensor::<2>::from_floats([[1.0, 2.0], [3.0, 4.0]], &device);
    let quantized = Tensor::<2>::from_floats([[2.0, 0.0], [1.0, 2.0]], &device)
        .quantize_dynamic(&int8_scheme(&device));

    for (product, expected) in [
        (
            floats.clone().matmul(quantized.clone()),
            [[4.0, 4.0], [10.0, 8.0]],
        ),
        (quantized.matmul(floats), [[2.0, 4.0], [7.0, 10.0]]),
    ] {
        assert_eq!(product.dtype(), DType::F32);
        let data = product.into_data();
        assert_eq!(data.dtype(), DType::F32);
        data.assert_approx_eq::<f32>(&TensorData::from(expected), Tolerance::relative(2e-2));
    }

    rt.shutdown_background();
}

#[test]
fn a_quantized_tensor_moves_between_devices_of_one_server_and_back() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()]),
    );
    let device_0 = Device::remote_options(&host).init().unwrap();
    let device_1 = Device::remote_options(&host)
        .device_index(1)
        .init()
        .unwrap();
    let local = Device::flex();

    for scheme in wire_schemes(&device_0) {
        let expected = Tensor::<2>::from_data(wire_floats(), &local)
            .quantize_dynamic(&scheme)
            .into_data();

        let moved = Tensor::<2>::from_data(expected.clone(), &device_0).to_device(&device_1);
        assert_same_bytes(&moved.clone().into_data(), &expected);
        assert_same_bytes(&moved.to_device(&device_0).into_data(), &expected);
    }

    rt.shutdown_background();
}

#[test]
fn an_all_reduce_over_one_servers_devices_reaches_every_member() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let (probe, mut events) = TelemetryProbe::channel(4096);
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()])
            .with_telemetry(probe),
    );
    let devices = [0, 1].map(|index| {
        Device::remote_options(&host)
            .device_index(index)
            .init()
            .unwrap()
    });
    let members = [[1.0, -2.5], [3.5, 4.0]]
        .iter()
        .zip(&devices)
        .map(|(values, device)| Tensor::<1>::from_floats(*values, device).into_dispatch())
        .collect();

    let reduced = with_deadlock_watchdog(HANG_LIMIT, move || {
        Dispatch::float_all_reduce(members, ReduceOperation::Mean)
            .into_iter()
            .map(|tensor| Tensor::<1>::from_dispatch(tensor).into_data())
            .collect::<Vec<_>>()
    });

    for data in reduced {
        data.assert_eq(&TensorData::from([2.25f32, 0.75]), false);
    }
    assert_eq!(all_reduce_parts_run_by(&mut events), 2);
    rt.shutdown_background();
}

// One gradient sync server per backend type per process, so the tests that start one take turns.
#[test]
#[serial]
fn ddp_over_one_servers_devices_averages_the_gradients() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let (probe, mut events) = TelemetryProbe::channel(4096);
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()])
            .with_telemetry(probe),
    );
    let devices: Vec<Device> = (0..2)
        .map(|index| {
            Device::remote_options(&host)
                .device_index(index)
                .init()
                .unwrap()
                .autodiff()
        })
        .collect();

    for gradient in ddp_averaged_gradients(devices) {
        gradient.assert_eq(&TensorData::from([2.0f32, 1.5]), false);
    }
    assert_eq!(all_reduce_parts_run_by(&mut events), 2);
    rt.shutdown_background();
}

#[test]
#[serial]
fn ddp_over_a_repeated_device_averages_the_gradients() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap().autodiff();

    for gradient in ddp_averaged_gradients(vec![device.clone(), device]) {
        gradient.assert_eq(&TensorData::from([2.0f32, 1.5]), false);
    }
    rt.shutdown_background();
}

/// Each member's gradient of `sum(weights * input)`, which is its own input until DDP averages it,
/// for the inputs `[1, -2]` and `[3, 5]`.
fn ddp_averaged_gradients(devices: Vec<Device>) -> Vec<TensorData> {
    let config = DistributedConfig {
        all_reduce_op: ReduceOperation::Mean,
    };
    let _context = DistributedContext::init(devices.clone(), config);
    let param = ParamId::new();

    with_deadlock_watchdog(HANG_LIMIT, move || {
        std::thread::scope(|scope| {
            let peers: Vec<_> = devices
                .iter()
                .zip([[1.0, -2.0], [3.0, 5.0]])
                .map(|(device, input)| {
                    scope.spawn(move || {
                        let weights = Tensor::<1>::from_floats([0.5, 0.5], device)
                            .require_grad()
                            .set_distributed(param);
                        let input = Tensor::<1>::from_floats(input, device);
                        let gradients = (weights.clone() * input).sum().backward();
                        weights.grad(&gradients).unwrap().into_data()
                    })
                })
                .collect();
            peers
                .into_iter()
                .map(|peer| peer.join().unwrap())
                .collect::<Vec<_>>()
        })
    })
}

#[test]
#[serial]
fn ddp_releases_no_device_until_every_backward_ended() {
    const ROUNDS: usize = 20;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()]),
    );
    let devices: Vec<Device> = (0..2)
        .map(|index| {
            Device::remote_options(&host)
                .device_index(index)
                .init()
                .unwrap()
                .autodiff()
        })
        .collect();
    let config = DistributedConfig {
        all_reduce_op: ReduceOperation::Mean,
    };
    let _context = DistributedContext::init(devices.clone(), config);
    let param = ParamId::new();

    let gradients = with_deadlock_watchdog(CONCURRENT_LIMIT, move || {
        std::thread::scope(|scope| {
            let peers: Vec<_> = devices
                .iter()
                .enumerate()
                .map(|(index, device)| {
                    scope.spawn(move || {
                        let weights = Tensor::<1>::from_floats([0.5, 0.5], device).require_grad();
                        let rounds: Vec<_> = (0..ROUNDS)
                            .map(|_| {
                                // Backward runs the deepest steps first. Device 1's weights end a
                                // long chain, so its gradient goes out before the chain's own
                                // steps, while device 0 is done and starts its next round.
                                let input = match index {
                                    1 => {
                                        let leaf = Tensor::<1>::from_floats([1.0, 1.0], device)
                                            .require_grad();
                                        (0..200).fold(leaf, |chain, _| chain * 1.0)
                                    }
                                    _ => Tensor::<1>::from_floats([3.0, 2.0], device),
                                };
                                let marked = weights.clone().set_distributed(param);
                                let loss = (marked.clone() * input).sum();
                                marked.grad(&loss.backward()).unwrap()
                            })
                            .collect();
                        rounds
                            .into_iter()
                            .map(|gradient| gradient.into_data())
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            peers
                .into_iter()
                .flat_map(|peer| peer.join().unwrap())
                .collect::<Vec<_>>()
        })
    });

    for gradient in gradients {
        gradient.assert_eq(&TensorData::from([2.0f32, 1.5]), false);
    }
    rt.shutdown_background();
}

#[test]
#[serial]
fn a_second_ddp_context_on_one_backend_is_refused() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()]),
    );
    let devices: Vec<Device> = (0..2)
        .map(|index| {
            Device::remote_options(&host)
                .device_index(index)
                .init()
                .unwrap()
                .autodiff()
        })
        .collect();
    let config = DistributedConfig {
        all_reduce_op: ReduceOperation::Mean,
    };
    let _first = DistributedContext::init(devices.clone(), config.clone());

    let second = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        DistributedContext::init(devices, config)
    }));

    assert!(second.is_err());
    rt.shutdown_background();
}

/// A backward on server device `index`, alone, while devices 0 and 1 of three form a DDP group,
/// with its weights marked as `mark` when given. It returns its own gradient, unsynced.
fn lone_backward_beside_a_ddp_group(index: usize, mark: Option<ParamId>) -> TensorData {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default(); 3]));
    let devices: Vec<Device> = (0..3)
        .map(|index| {
            Device::remote_options(&host)
                .device_index(index)
                .init()
                .unwrap()
                .autodiff()
        })
        .collect();
    let config = DistributedConfig {
        all_reduce_op: ReduceOperation::Mean,
    };
    let _context = DistributedContext::init(devices[..2].to_vec(), config);
    let device = devices[index].clone();

    let gradient = with_deadlock_watchdog(HANG_LIMIT, move || {
        let weights = Tensor::<1>::from_floats([0.5, 0.5], &device).require_grad();
        let weights = match mark {
            Some(param) => weights.set_distributed(param),
            None => weights,
        };
        let input = Tensor::<1>::from_floats([1.0, -2.0], &device);
        let gradients = (weights.clone() * input).sum().backward();
        weights.grad(&gradients).unwrap().into_data()
    });
    rt.shutdown_background();
    gradient
}

#[test]
#[serial]
fn a_backward_outside_the_ddp_group_is_left_unsynced() {
    let gradient = lone_backward_beside_a_ddp_group(2, Some(ParamId::new()));

    gradient.assert_eq(&TensorData::from([1.0f32, -2.0]), false);
}

#[test]
#[serial]
fn a_backward_without_distributed_params_on_a_ddp_device_does_not_wait() {
    let gradient = lone_backward_beside_a_ddp_group(0, None);

    gradient.assert_eq(&TensorData::from([1.0f32, -2.0]), false);
}

/// Both directions cross the same DDP group boundary. Reusing the parameter ID in the
/// final round also detects a gradient left queued by the outside loss.
#[test]
#[serial]
fn ddp_backward_across_the_group_boundary_keeps_local_gradients() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default(); 3]));
    let device = |index| {
        Device::remote_options(&host)
            .device_index(index)
            .init()
            .unwrap()
            .autodiff()
    };
    let member = device(0);
    let peer = device(1);
    let outside = device(2);
    let _context = DistributedContext::init(
        vec![member.clone(), peer.clone()],
        DistributedConfig {
            all_reduce_op: ReduceOperation::Mean,
        },
    );

    with_deadlock_watchdog(HANG_LIMIT, move || {
        let param = ParamId::new();
        let check_gradient = |source: &Device, loss_device: &Device, value: f32, expected: f32| {
            let x = Tensor::<1>::from_floats([value], source)
                .require_grad()
                .set_distributed(param);
            let loss = (x.clone() * x.clone()).to_device(loss_device);
            let grad = x.grad(&loss.backward()).expect("parameter gradient");
            assert_eq!(&grad.device(), source);
            grad.into_data()
                .assert_eq(&TensorData::from([expected]), true);
        };
        check_gradient(&member, &outside, 2.0, 4.0);
        std::thread::scope(|scope| {
            // One participating rank has only an outside parameter. Its peer reduces alone.
            scope.spawn(|| check_gradient(&outside, &member, 3.0, 6.0));
            check_gradient(&peer, &peer, 5.0, 10.0);
        });
        std::thread::scope(|scope| {
            // Both ranks now contribute to the same parameter. The mean of 4 and 10 is 7.
            scope.spawn(|| check_gradient(&member, &member, 2.0, 7.0));
            check_gradient(&peer, &peer, 5.0, 7.0);
        });
    });
    rt.shutdown_background();
}

/// Rounds enough for parts sent to several sessions to interleave between concurrent calls.
const CONCURRENT_ROUNDS: usize = 300;

/// All-reduce over `devices` and read every member's result, `CONCURRENT_ROUNDS` times.
fn all_reduce_rounds(devices: &[Device]) {
    for _ in 0..CONCURRENT_ROUNDS {
        let members = devices
            .iter()
            .map(|device| Tensor::<1>::from_floats([1.0, 2.0], device).into_dispatch())
            .collect();
        for reduced in Dispatch::float_all_reduce(members, ReduceOperation::Sum) {
            let _ = Tensor::<1>::from_dispatch(reduced).into_data();
        }
    }
}

/// Move a tensor from `home` to `away` and back, `CONCURRENT_ROUNDS` times.
fn to_device_rounds(home: &Device, away: &Device) {
    for _ in 0..CONCURRENT_ROUNDS {
        let tensor = Tensor::<1>::from_floats([1.0, 2.0], home).to_device(away) * 2.0;
        let _ = tensor.to_device(home).into_data();
    }
}

#[test]
fn concurrent_all_reduces_over_one_servers_devices_finish() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()]),
    );
    let devices = [0, 1].map(|index| {
        Device::remote_options(&host)
            .device_index(index)
            .init()
            .unwrap()
    });

    with_deadlock_watchdog(CONCURRENT_LIMIT, move || {
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| all_reduce_rounds(&devices));
            }
        });
    });
    rt.shutdown_background();
}

#[test]
fn an_all_reduce_beside_to_device_swaps_finishes() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()]),
    );
    let devices = [0, 1].map(|index| {
        Device::remote_options(&host)
            .device_index(index)
            .init()
            .unwrap()
    });

    with_deadlock_watchdog(CONCURRENT_LIMIT, move || {
        let [first, second] = &devices;
        std::thread::scope(|scope| {
            scope.spawn(|| all_reduce_rounds(&devices));
            scope.spawn(|| all_reduce_rounds(&devices));
            scope.spawn(|| to_device_rounds(first, second));
            scope.spawn(|| to_device_rounds(second, first));
        });
    });
    rt.shutdown_background();
}

/// The all-reduce parts the server ran itself, which an emulated all-reduce never sends.
fn all_reduce_parts_run_by(events: &mut TelemetrySubscription) -> usize {
    let mut seen = Vec::new();
    events.drain_into(&mut seen);
    seen.iter()
        .filter(|event| {
            matches!(
                event.as_ref(),
                TelemetryEvent::Op {
                    kind: OpClass::Distributed,
                    ..
                }
            )
        })
        .count()
}

#[test]
fn quantized_data_crosses_the_wire_byte_for_byte() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();
    let local = Device::flex();

    for scheme in wire_schemes(&device) {
        let quantized = Tensor::<2>::from_data(wire_floats(), &local).quantize_dynamic(&scheme);
        let expected = quantized.clone().into_data();

        let quantized_remotely = Tensor::<2>::from_data(wire_floats(), &device)
            .quantize_dynamic(&scheme)
            .into_data();
        assert_same_bytes(&quantized_remotely, &expected);

        let uploaded = Tensor::<2>::from_data(expected.clone(), &device);
        assert_same_bytes(&uploaded.clone().into_data(), &expected);
        uploaded
            .dequantize()
            .into_data()
            .assert_eq(&quantized.dequantize().into_data(), true);
    }

    rt.shutdown_background();
}

#[test]
fn quantized_data_moves_between_servers_byte_for_byte() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host_1 = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let host_2 = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device_1 = Device::remote_options(&host_1).init().unwrap();
    let device_2 = Device::remote_options(&host_2).init().unwrap();
    let local = Device::flex();

    for scheme in wire_schemes(&device_1) {
        let expected = Tensor::<2>::from_data(wire_floats(), &local)
            .quantize_dynamic(&scheme)
            .into_data();

        let moved = Tensor::<2>::from_data(expected.clone(), &device_1).to_device(&device_2);

        assert_same_bytes(&moved.into_data(), &expected);
    }

    rt.shutdown_background();
}

#[test]
fn a_block_quantized_transpose_reads_and_moves_as_it_does_locally() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host_1 = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let host_2 = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device_1 = Device::remote_options(&host_1).init().unwrap();
    let device_2 = Device::remote_options(&host_2).init().unwrap();
    let scheme = int8_scheme(&device_1).with_levels([BlockScale::per_block([32], ScaleDtype::F32)]);

    let expected = Tensor::<2>::from_data(wire_floats(), &Device::flex())
        .quantize_dynamic(&scheme)
        .transpose()
        .into_data();
    let transposed = Tensor::<2>::from_data(wire_floats(), &device_1)
        .quantize_dynamic(&scheme)
        .transpose();

    assert_same_bytes(&transposed.clone().into_data(), &expected);
    assert_same_bytes(&transposed.to_device(&device_2).into_data(), &expected);

    rt.shutdown_background();
}

/// A device query is answered by the handler last registered under its id; an id with none, or
/// a handler that panics, is an error, and the session goes on serving.
#[test]
fn a_device_query_is_answered_by_its_handler() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default()])
            .with_device_query("properties", |_| b"replaced".to_vec())
            .with_device_query("properties", |device| format!("{device:?}").into_bytes())
            .with_device_query("panics", |_| panic!("no properties here")),
    );

    let device = Device::remote_options(&host).init().unwrap();
    let DispatchDevice::Remote(remote) = device.as_dispatch() else {
        panic!("a remote device dispatches to the remote backend")
    };

    let properties = remote.query("properties").unwrap();
    let flex: <Flex as burn_backend::BackendTypes>::Device = Default::default();
    assert_eq!(properties, format!("{flex:?}").into_bytes());
    assert!(matches!(
        remote.query("missing"),
        Err(DeviceQueryError::Unknown { id }) if id.as_str() == "missing"
    ));
    assert!(matches!(
        remote.query("panics"),
        Err(DeviceQueryError::Panicked { reason, .. }) if reason == "no properties here"
    ));
    let doubled = Tensor::<1>::from_floats([1.0, 2.0], &device) * 2.0;
    assert_eq!(doubled.try_into_vec_as::<f32>().unwrap(), vec![2.0, 4.0]);

    rt.shutdown_background();
}

/// A prune is answered by the server's backend: one that keeps no environment
/// says so in its own words, which only the round trip to it can carry back.
#[test]
fn a_prune_is_answered_by_the_servers_backend() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();
    let id = EnvironmentId {
        storage: 0,
        name: "pruned".into(),
        location: String::new(),
    };

    let answer =
        Dispatch::environment_prune(device.as_dispatch(), id.clone(), PruneOptions::default());

    // The server's backend's answer, not the client's own default.
    let backends_own =
        <Flex as Backend>::environment_prune(&Default::default(), id, PruneOptions::default());
    assert_eq!(format!("{answer:?}"), format!("{backends_own:?}"));
    assert!(
        matches!(answer, Err(EnvironmentError::Unsupported { .. })),
        "{answer:?}"
    );
    rt.shutdown_background();
}

/// A summary is answered by the server's backend, as a prune is: one that
/// keeps no environment says so in its own words.
#[test]
fn a_summary_is_answered_by_the_servers_backend() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();
    let id = EnvironmentId {
        storage: 0,
        name: "counted".into(),
        location: String::new(),
    };

    let answer = Dispatch::environment_summary(device.as_dispatch(), id.clone());

    // The server's backend's answer, not the client's own default.
    let backends_own = <Flex as Backend>::environment_summary(&Default::default(), id);
    assert_eq!(format!("{answer:?}"), format!("{backends_own:?}"));
    assert!(
        matches!(answer, Err(EnvironmentError::Unsupported { .. })),
        "{answer:?}"
    );
    rt.shutdown_background();
}

/// The server's backend has no device clock, so it opens no profiling window and the client
/// measures between two syncs instead.
#[test]
fn test_profile_over_websocket() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();

    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));

    let device = Device::remote_options(&host).init().unwrap();
    let (sum, duration) = device
        .profile(|| {
            Tensor::<1>::ones([1024], &device)
                .sum()
                .into_scalar::<f32>()
        })
        .expect("a window the server cannot open is measured between syncs");

    assert_eq!(sum, 1024.0);
    let ticks = burn_std::future::block_on(duration.resolve())
        .expect("a system-time window always carries a measurement");
    assert!(ticks.duration() > std::time::Duration::ZERO);

    rt.shutdown_background();
}

/// A single server hosting multiple devices: two indices on the same address resolve to
/// two distinct sessions (distinct interpreters/runner threads). Moving a tensor between
/// them exercises the multi-device path within one host.
#[test]
fn test_multi_device_single_server() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();

    // One server, two devices.
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()]),
    );

    let device_0 = Device::remote_options(&host).init().unwrap();
    let device_1 = Device::remote_options(&host)
        .device_index(1)
        .init()
        .unwrap();

    // Distinct indices on the same address must be distinct devices.
    assert_ne!(device_0, device_1);

    let input_shape = [1, 28, 28];
    let input = Tensor::<3>::random(input_shape, Distribution::Default, &device_0);
    let numbers_expected: Vec<f32> = input.to_data().try_into_vec().unwrap();

    // Move tensor to the second device on the same host and back.
    let input = input.to_device(&device_1);
    let numbers: Vec<f32> = input.to_data().try_into_vec().unwrap();
    assert_eq!(numbers, numbers_expected);

    let input = input.to_device(&device_0);
    let numbers: Vec<f32> = input.into_data().try_into_vec().unwrap();
    assert_eq!(numbers, numbers_expected);

    rt.shutdown_background();
}

/// Two threads, each pinned to a device, move tensors to the other device and back at once, so
/// two same-host transfers are in flight together and need distinct transfer ids.
#[test]
fn test_multi_device_concurrent_to_device_deadlock() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();

    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![Default::default(), Default::default()]),
    );

    with_deadlock_watchdog(std::time::Duration::from_secs(30), move || {
        let device0 = Device::remote_options(&host).init().unwrap();
        let device1 = Device::remote_options(&host)
            .device_index(1)
            .init()
            .unwrap();

        let run = |home: Device, away: Device| {
            move || {
                for _ in 0..100 {
                    let t = Tensor::<2>::random([8, 8], Distribution::Default, &home);
                    // home -> away, op there, away -> home.
                    let t = t.to_device(&away);
                    let t = t * 2.0;
                    let t = t.to_device(&home);
                    let _ = t.sum().into_data();
                }
            }
        };

        let h0 = std::thread::spawn(run(device0.clone(), device1.clone()));
        let h1 = std::thread::spawn(run(device1, device0));
        h0.join().unwrap();
        h1.join().unwrap();
    });

    rt.shutdown_background();
}

/// `RemoteHost::devices` lists every device the server hosts, by connecting once and reading the
/// device count off the init handshake.
#[test]
fn test_enumerate_remote_devices() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();

    // One server hosting three devices.
    let host = serve(
        &rt,
        BackendServer::<Flex>::new(vec![
            Default::default(),
            Default::default(),
            Default::default(),
        ]),
    );

    let devices = Device::enumerate(DeviceType::Remote(host.clone())).into_vec();
    assert_eq!(host.devices().unwrap().into_vec(), devices);

    // The server reports its three devices, in index order.
    assert_eq!(devices.len(), 3);
    assert_eq!(devices[0], Device::remote_options(&host).init().unwrap());
    assert_eq!(
        devices[1],
        Device::remote_options(&host)
            .device_index(1)
            .init()
            .unwrap()
    );
    assert_eq!(
        devices[2],
        Device::remote_options(&host)
            .device_index(2)
            .init()
            .unwrap()
    );

    // Distinct indices are distinct devices.
    assert_ne!(devices[0], devices[1]);
    assert_ne!(devices[1], devices[2]);

    // The enumerated devices are usable: run an op on the last one.
    let input = Tensor::<2>::from_floats([[1.0, 2.0], [3.0, 4.0]], &devices[2]);
    let numbers: Vec<f32> = (input * 2.0).into_data().try_into_vec().unwrap();
    assert_eq!(numbers, vec![2.0, 4.0, 6.0, 8.0]);

    rt.shutdown_background();
}

/// Run `body` on a worker thread and report whether it finished within `timeout`.
///
/// Unlike [`with_deadlock_watchdog`], a panic inside `body` counts as finished: a failure that
/// surfaces is what these tests want, only a hang fails them.
fn finishes_within(timeout: std::time::Duration, body: impl FnOnce() + Send + 'static) -> bool {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
        let _ = tx.send(());
    });
    rx.recv_timeout(timeout).is_ok()
}

#[test]
fn test_server_down_does_not_hang_client() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();

    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));

    let device = Device::remote_options(&host).init().unwrap();

    // One successful round-trip so the sockets are actually up and the demux task is running.
    let input = Tensor::<2>::from_floats([[1.0, 2.0], [3.0, 4.0]], &device);
    let warmup: Vec<f32> = (input * 2.0).into_data().try_into_vec().unwrap();
    assert_eq!(warmup, vec![2.0, 4.0, 6.0, 8.0]);

    // Kill the server: dropping its runtime closes the listener and both client sockets.
    rt.shutdown_timeout(std::time::Duration::from_millis(100));
    // Let the client's response-demux observe the closed stream and fail pending callers.
    std::thread::sleep(std::time::Duration::from_millis(500));

    // A read now has no server to answer it. It must error out (which `to_data` surfaces as a
    // panic), not hang.
    let finished = finishes_within(std::time::Duration::from_secs(10), move || {
        let t = Tensor::<2>::from_floats([[5.0, 6.0], [7.0, 8.0]], &device);
        let _ = (t * 2.0).to_data();
    });
    assert!(
        finished,
        "client hung waiting for a response after the server went down"
    );
}

#[test]
fn dropping_the_serving_future_ends_its_live_sessions() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let host = host_of(&listener);
    let server = rt.spawn(
        BackendServer::<Flex>::new(vec![Default::default()])
            .serve_async(WebSocketTransport::from_listener(listener)),
    );

    let device = Device::remote_options(&host).init().unwrap();
    let doubled = Tensor::<1>::from_floats([1.0, 2.0], &device) * 2.0;
    assert_eq!(doubled.try_into_vec_as::<f32>().unwrap(), vec![2.0, 4.0]);

    server.abort();
    assert!(rt.block_on(server).unwrap_err().is_cancelled());

    with_deadlock_watchdog(HANG_LIMIT, move || {
        let read = (Tensor::<1>::from_floats([3.0], &device) * 2.0).try_into_data();
        assert!(read.is_err(), "a session outlived its server: {read:?}");
    });
    rt.shutdown_background();
}

/// Once its session ended, a device's flush, sync and read report it poisoned, and why,
/// and work queued in between neither panics nor reaches anything. What the device supports,
/// learned on the handshake, is still known.
#[test]
fn an_ended_session_is_reported_by_flush_sync_and_read() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let host = host_of(&listener);
    let server = rt.spawn(
        BackendServer::<Flex>::new(vec![Default::default()])
            .serve_async(WebSocketTransport::from_listener(listener)),
    );
    let device = Device::remote_options(&host).init().unwrap();
    device.sync().unwrap();

    server.abort();
    assert!(rt.block_on(server).unwrap_err().is_cancelled());

    with_deadlock_watchdog(HANG_LIMIT, move || {
        // The sync is what learns the session ended; every later call reports it again.
        assert!(device.sync().is_err());
        let doubled = Tensor::<1>::from_floats([3.0], &device) * 2.0;
        for error in [
            device.flush().unwrap_err(),
            device.sync().unwrap_err(),
            doubled.try_into_data().unwrap_err(),
        ] {
            assert!(error.is_device_poisoned(), "{error}");
            assert!(error.to_string().contains("session ended"), "{error}");
        }
        assert!(device.supports_dtype(DType::F32));
    });
    rt.shutdown_background();
}

#[test]
fn a_device_whose_server_restarted_is_replaced_by_a_new_one() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let (host, old) = restarted_server(&rt);

    let new = with_deadlock_watchdog(HANG_LIMIT, move || {
        Device::remote_options(&host).init().unwrap()
    });
    assert_ne!(new, old);
    let doubled = Tensor::<1>::from_floats([3.0], &new) * 2.0;
    assert_eq!(doubled.try_into_vec_as::<f32>().unwrap(), vec![6.0]);

    // A move to or from the ended device is not sent: the moved tensor reports that end.
    for (from, to) in [(&old, &new), (&new, &old)] {
        let moved = Tensor::<1>::from_floats([1.0], from).to_device(to);
        let error = with_deadlock_watchdog(HANG_LIMIT, move || moved.try_into_data())
            .expect_err("a tensor moved across a device whose session ended");
        assert!(error.to_string().contains("session ended"), "{error}");
    }
    // The new device still runs work after a move from the ended one was failed on it.
    let doubled = Tensor::<1>::from_floats([4.0], &new) * 2.0;
    assert_eq!(doubled.try_into_vec_as::<f32>().unwrap(), vec![8.0]);

    rt.shutdown_background();
}

fn loopback_transport() -> WebSocketTransport {
    WebSocketTransport::from_listener(std::net::TcpListener::bind("127.0.0.1:0").unwrap())
}

#[test]
fn a_remote_server_with_no_devices_refuses_to_serve() {
    let error =
        serve_error(RemoteServer::new(Vec::<Device>::new()).serve_async(loopback_transport()));
    assert!(matches!(error, ServeError::NoDevices), "{error:?}");
}

#[test]
fn a_remote_device_cannot_be_served() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let remote = Device::remote_options(&host).init().unwrap();

    let error = serve_error(RemoteServer::new([remote]).serve_async(loopback_transport()));
    assert!(
        matches!(error, ServeError::UnsupportedDevice { .. }),
        "{error:?}"
    );
    rt.shutdown_background();
}

#[test]
fn a_remote_server_serves_its_devices() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let host = host_of(&listener);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.spawn(
        RemoteServer::new([Device::flex()])
            .serve_async(WebSocketTransport::from_listener(listener)),
    );

    let device = Device::remote_options(&host).init().unwrap();
    let doubled = Tensor::<1>::from_floats([1.0, 2.0], &device) * 2.0;
    assert_eq!(doubled.try_into_vec_as::<f32>().unwrap(), vec![2.0, 4.0]);
    rt.shutdown_background();
}

/// Sends the process `SIGTERM`, which only the server under test is listening for.
#[cfg(unix)]
#[test]
fn a_blocking_serve_returns_once_the_process_is_told_to_stop() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let host = host_of(&listener);
    let (stopped, result) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let served =
            RemoteServer::new([Device::flex()]).serve(WebSocketTransport::from_listener(listener));
        let _ = stopped.send(served);
    });

    // A session that opens means the server is up, and its signal handlers are installed.
    let device = Device::remote_options(&host).init().unwrap();
    let doubled = Tensor::<1>::from_floats([1.0], &device) * 2.0;
    assert_eq!(doubled.try_into_vec_as::<f32>().unwrap(), vec![2.0]);

    let status = std::process::Command::new("kill")
        .args(["-TERM", &std::process::id().to_string()])
        .status()
        .unwrap();
    assert!(status.success());

    let served = result
        .recv_timeout(HANG_LIMIT)
        .expect("the server kept serving after SIGTERM");
    assert!(served.is_ok(), "{served:?}");
}

#[test]
fn serving_on_a_taken_port_is_a_bind_error() {
    // The server binds every interface, and only that same address is refused on every OS.
    let taken = std::net::TcpListener::bind("0.0.0.0:0").unwrap();
    let port = taken.local_addr().unwrap().port();

    let error = serve_error(
        BackendServer::<Flex>::new(vec![Default::default()])
            .serve_async(WebSocketTransport::new(port)),
    );
    assert!(matches!(error, ServeError::Bind { .. }), "{error:?}");
}

#[test]
fn a_blocking_serve_on_a_taken_port_returns_a_bind_error() {
    let taken = std::net::TcpListener::bind("0.0.0.0:0").unwrap();
    let port = taken.local_addr().unwrap().port();

    let error = RemoteServer::new([Device::flex()])
        .serve(WebSocketTransport::new(port))
        .unwrap_err();
    assert!(matches!(error, ServeError::Bind { .. }), "{error:?}");
}

#[test]
fn a_server_with_no_devices_refuses_to_serve() {
    let error =
        serve_error(BackendServer::<Flex>::new(Vec::new()).serve_async(loopback_transport()));
    assert!(matches!(error, ServeError::NoDevices), "{error:?}");
}

/// The tensor crosses backends as `TensorData`: local to remote, an op there, then back.
#[test]
fn test_to_device_local_to_remote() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();

    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));

    let local = Device::flex();
    let remote = Device::remote_options(&host).init().unwrap();

    // Create on local, move to remote.
    let input = Tensor::<2>::from_floats([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &local);
    let on_remote = input.clone().to_device(&remote);

    // Run an op while on the remote.
    let doubled = on_remote * 2.0;

    // Move back to local and verify.
    let back = doubled.to_device(&local);
    let numbers: Vec<f32> = back.into_data().try_into_vec().unwrap();
    assert_eq!(numbers, vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);

    rt.shutdown_background();
}

#[test]
fn a_tensor_many_frames_long_is_uploaded_and_read_back() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .build()
        .unwrap();
    let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
    let device = Device::remote_options(&host).init().unwrap();
    let values: Vec<f32> = (0..MANY_FRAMES_LONG).map(|i| i as f32).collect();

    let tensor = Tensor::<1>::from_data(TensorData::new(values.clone(), [values.len()]), &device);
    let doubled = (tensor * 2.0).try_into_vec_as::<f32>().unwrap();

    let expected: Vec<f32> = values.iter().map(|value| value * 2.0).collect();
    assert_eq!(doubled, expected);
    rt.shutdown_background();
}

mod bool_transfer {
    use super::*;
    use burn_backend::{TensorMetadata, ops::BoolTensorOps};
    use burn_tensor::{BoolStore, DeviceConfig};

    fn assert_bool_transfer_storage(mut source: Device, target: Device) {
        source
            .configure(DeviceConfig::default().bool_dtype(BoolStore::U8))
            .unwrap();
        let dtype = DType::Bool(BoolStore::U8);
        assert!(target.supports_dtype(dtype));
        assert_eq!(target.settings().bool_dtype, BoolStore::Native);
        // A cast through the target's Native default would normalize these bytes.
        let data = TensorData::from_bytes_vec(vec![2, 0, 255], [3], dtype);

        let moved = Tensor::<1, Bool>::from_data(data.clone(), &source).to_device(&target);

        assert_eq!(moved.dtype(), dtype);
        moved.into_data().assert_eq(&data, true);

        // Request storage different from each destination's default, including through fusion.
        let tensor = Dispatch::bool_from_data(data, target.as_dispatch());
        let moved = Dispatch::bool_to_device(tensor, source.as_dispatch(), BoolStore::Native);
        assert_eq!(moved.dtype(), DType::Bool(BoolStore::Native));
        burn_backend::read_sync(Dispatch::bool_into_data(moved.clone()))
            .unwrap()
            .assert_eq(&TensorData::from([true, false, true]), true);

        let returned = Dispatch::bool_to_device(moved, target.as_dispatch(), BoolStore::U8);
        assert_eq!(returned.dtype(), dtype);
        let returned = burn_backend::read_sync(Dispatch::bool_into_data(returned)).unwrap();
        assert_eq!(returned.as_slice::<u8>().unwrap(), &[1, 0, 1]);
    }

    #[test]
    fn bool_move_preserves_or_converts_storage_on_same_server() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default(); 2]));
        let source = Device::remote_options(&host)
            .device_index(0)
            .init()
            .unwrap();
        let target = Device::remote_options(&host)
            .device_index(1)
            .init()
            .unwrap();

        assert_bool_transfer_storage(source, target);

        rt.shutdown_background();
    }

    #[test]
    fn bool_move_preserves_or_converts_storage_between_servers() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let source_host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
        let target_host = serve(&rt, BackendServer::<Flex>::new(vec![Default::default()]));
        let source = Device::remote_options(&source_host).init().unwrap();
        let target = Device::remote_options(&target_host).init().unwrap();

        assert_bool_transfer_storage(source, target);

        rt.shutdown_background();
    }
}
