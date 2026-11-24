//! In-process communication between two sessions hosted by the same server.
//!
//! Whenever sessions on the **same** server (same address, different device index) need to
//! hand device-resident data to each other, there is no reason to round-trip through the host:
//! both sessions' [`TensorInterpreter`](burn_router::TensorInterpreter)s live in the same
//! process, so the source can hand its primitive straight to the target, which moves it onto
//! its own device with the inner backend's `to_device`. This is the same-host counterpart of the
//! cross-server tensor transfer, which moves data *between* servers over the network.
//!
//! It backs cross-device `to_device` and the all-reduce over devices of one server.
//!
//! The source session exposes a primitive under a [`LocalTransferId`] and the target session
//! takes it. Either may arrive first, since the source op and the target op travel on separate
//! connections with no cross-connection ordering.

use crate::shared::{
    LocalAllReducePart, LocalCollectiveId, LocalTransferId, SessionId, TransferCapability,
};
use burn_backend::{
    distributed::ReduceOperation,
    tensor::{Device, FloatTensor},
};
use burn_ir::{HandleKind, IrBackend, TensorError};
use burn_std::id::StreamId;
use std::{
    collections::{HashMap, HashSet},
    pin::pin,
};
use tokio::sync::{Mutex, MutexGuard, Notify, oneshot};

/// What a source session exposes for a same-host transfer: the primitive, or the failure that
/// claimed it, for the target to claim its copy with.
pub type Exposed<B> = Result<HandleKind<B>, TensorError>;

/// Rendezvous for same-host communication between the sessions of this server.
///
/// Transfer ids and capabilities are unique, and each transfer is exposed once and taken by one
/// taker.
pub struct LocalCommService<B: IrBackend> {
    transfers: TransferParker<B>,
    all_reduces: AllReduceGatherer<B>,
    links: LinkGranter<B>,
}

impl<B: IrBackend> LocalCommService<B> {
    /// A rendezvous for the sessions of a server hosting `hosted_device_count` devices, which
    /// bound the members of an all-reduce: each is a distinct one.
    pub fn with_hosted_device_count(hosted_device_count: usize) -> Self {
        Self {
            transfers: TransferParker::new(),
            all_reduces: AllReduceGatherer::with_hosted_device_count(hosted_device_count),
            links: LinkGranter::new(),
        }
    }

    /// Wakes any session already waiting for `transfer_id`. `source` lets
    /// [`purge_session`](Self::purge_session) drop the tensor if its target never takes it.
    pub async fn expose(
        &self,
        source: SessionId,
        transfer_id: LocalTransferId,
        tensor: Exposed<B>,
    ) {
        self.transfers.park(source, transfer_id, tensor).await;
    }

    /// Waits until `transfer_id` is exposed, with no bound, even when the source session is
    /// purged before the take.
    pub async fn take(&self, transfer_id: LocalTransferId) -> Exposed<B> {
        self.transfers.take(transfer_id).await
    }

    /// This member's result of its all-reduce, once every member has handed over its tensor. The
    /// last to arrive runs it on `stream_id`; until then the others wait, as NCCL's members do.
    /// It relies on every other member arriving, failing or having its session abandoned.
    ///
    /// # Errors
    ///
    /// When the part names more members than this server hosts devices, or a member past them;
    /// when it does not fit its all-reduce's members, which fails it for every member; when it
    /// already failed; for every other member when it panics in the last one; and when the
    /// session of any of its members closes.
    pub async fn all_reduce(
        &self,
        part: &LocalAllReducePart,
        tensor: FloatTensor<B>,
        stream_id: StreamId,
    ) -> Result<FloatTensor<B>, String> {
        self.all_reduces.gather(part, tensor, stream_id).await
    }

    /// Fail this part's all-reduce for every member, those still to come as they arrive, when this
    /// one cannot take part. A part that does not fit is ignored.
    pub async fn fail(&self, part: &LocalAllReducePart, reason: &str) {
        self.all_reduces.fail(part, reason).await;
    }

    /// Fail every all-reduce with a member in `session`, closed or stopped by a panic, whose other
    /// members would otherwise wait for it for good, and refuse every later part that names it.
    pub async fn abandon_session(&self, session: SessionId) {
        self.all_reduces.abandon_session(session).await;
    }

    /// Drop every transfer and link grant `session` left untaken.
    pub async fn purge_session(&self, session: SessionId) {
        self.transfers.purge_session(session).await;
        self.links.purge_session(session).await;
    }

    /// Grant `session`'s device to the link probe of whichever session presents `capability`:
    /// a probe reaches a device only through a session its client opened there.
    pub async fn grant_link(
        &self,
        session: SessionId,
        capability: TransferCapability,
        device: Device<B>,
    ) {
        self.links.grant(session, capability, device).await;
    }

    /// The device granted under `capability`, once.
    pub async fn take_link(&self, capability: TransferCapability) -> Option<Device<B>> {
        self.links.take(capability).await
    }

    #[cfg(all(test, not(target_family = "wasm")))]
    pub async fn parks_no_transfer(&self) -> bool {
        self.transfers.parks_nothing().await
    }
}

/// Holds each exposed primitive until its target takes it.
struct TransferParker<B: IrBackend> {
    /// Keyed by transfer: removed by its target's take, or by its source's purge.
    parked: Mutex<HashMap<LocalTransferId, ParkedTransfer<B>>>,
    /// Wakes takers whenever a primitive is parked.
    parked_notify: Notify,
}

impl<B: IrBackend> TransferParker<B> {
    pub fn new() -> Self {
        Self {
            parked: Mutex::new(HashMap::new()),
            parked_notify: Notify::new(),
        }
    }

    pub async fn park(&self, source: SessionId, transfer_id: LocalTransferId, tensor: Exposed<B>) {
        self.parked
            .lock()
            .await
            .insert(transfer_id, ParkedTransfer { source, tensor });
        self.parked_notify.notify_waiters();
    }

    pub async fn take(&self, transfer_id: LocalTransferId) -> Exposed<B> {
        self.lock_once_parked(transfer_id)
            .await
            .remove(&transfer_id)
            .expect("the transfer stays parked while its lock is held")
            .tensor
    }

    pub async fn purge_session(&self, session: SessionId) {
        self.parked
            .lock()
            .await
            .retain(|_, parked| parked.source != session);
    }

    #[cfg(all(test, not(target_family = "wasm")))]
    pub async fn parks_nothing(&self) -> bool {
        self.parked.lock().await.is_empty()
    }
}

impl<B: IrBackend> TransferParker<B> {
    /// The parked transfers, locked once `transfer_id` is among them.
    async fn lock_once_parked(
        &self,
        transfer_id: LocalTransferId,
    ) -> MutexGuard<'_, HashMap<LocalTransferId, ParkedTransfer<B>>> {
        // Enabled before each check, so a park between the check and the wait still wakes it.
        let mut notified = pin!(self.parked_notify.notified());
        notified.as_mut().enable();
        let mut parked = self.parked.lock().await;
        while !parked.contains_key(&transfer_id) {
            drop(parked);
            notified.as_mut().await;
            notified.set(self.parked_notify.notified());
            notified.as_mut().enable();
            parked = self.parked.lock().await;
        }
        parked
    }
}

/// A primitive waiting for its target, with the session that exposed it.
struct ParkedTransfer<B: IrBackend> {
    pub source: SessionId,
    pub tensor: Exposed<B>,
}

/// Gathers the members of this server's all-reduces.
struct AllReduceGatherer<B: IrBackend> {
    hosted_device_count: usize,
    tracker: Mutex<CollectiveTracker<B>>,
}

impl<B: IrBackend> AllReduceGatherer<B> {
    pub fn with_hosted_device_count(hosted_device_count: usize) -> Self {
        Self {
            hosted_device_count,
            tracker: Mutex::new(CollectiveTracker::new()),
        }
    }

    pub async fn gather(
        &self,
        part: &LocalAllReducePart,
        tensor: FloatTensor<B>,
        stream_id: StreamId,
    ) -> Result<FloatTensor<B>, String> {
        self.fits(part)?;
        let (result_sender, result_receiver) = oneshot::channel();
        let member = ArrivedMember {
            tensor,
            result_sender,
        };
        let complete = self.tracker.lock().await.track_arrival(part, member)?;
        if let Some(arrived) = complete {
            Self::reduce(arrived, part.op, stream_id);
        }
        result_receiver.await.unwrap_or_else(|_| {
            Err(format!(
                "all-reduce {:?} failed in its last member",
                part.collective
            ))
        })
    }

    pub async fn fail(&self, part: &LocalAllReducePart, reason: &str) {
        if self.fits(part).is_err() {
            return;
        }
        self.tracker.lock().await.fail(part.collective, reason);
    }

    pub async fn abandon_session(&self, session: SessionId) {
        self.tracker.lock().await.abandon_session(session);
    }
}

impl<B: IrBackend> AllReduceGatherer<B> {
    fn fits(&self, part: &LocalAllReducePart) -> Result<(), String> {
        let members = part.members();
        if (part.member as usize) < members && members <= self.hosted_device_count {
            return Ok(());
        }
        Err(format!(
            "member {} of {members} does not fit an all-reduce over the {} devices of this server",
            part.member, self.hosted_device_count
        ))
    }

    /// Run the all-reduce over every member and hand each its result.
    fn reduce(arrived: Vec<ArrivedMember<B>>, op: ReduceOperation, stream_id: StreamId) {
        let (tensors, result_senders): (Vec<_>, Vec<_>) = arrived
            .into_iter()
            .map(|member| (member.tensor, member.result_sender))
            .unzip();
        let reduced = stream_id.executes(|| B::float_all_reduce(tensors, op));
        for (result_sender, tensor) in result_senders.into_iter().zip(reduced) {
            let _ = result_sender.send(Ok(tensor));
        }
    }
}

/// Tracks the all-reduces of this server's sessions while they gather their members, and those
/// that failed.
struct CollectiveTracker<B: IrBackend> {
    /// Keyed by collective, until its last member arrives or it fails.
    gathering: HashMap<LocalCollectiveId, Gathering<B>>,
    /// Keyed by collective, for the server's lifetime: a member still to come can arrive at any
    /// time.
    failed: HashMap<LocalCollectiveId, String>,
    /// Membership of each part's sessions, for the server's lifetime: a part naming a closed
    /// session can arrive at any time.
    closed_sessions: HashSet<SessionId>,
}

impl<B: IrBackend> CollectiveTracker<B> {
    pub fn new() -> Self {
        Self {
            gathering: HashMap::new(),
            failed: HashMap::new(),
            closed_sessions: HashSet::new(),
        }
    }

    /// Every member, in member order, once the last arrives; nothing while some are still to come.
    pub fn track_arrival(
        &mut self,
        part: &LocalAllReducePart,
        member: ArrivedMember<B>,
    ) -> Result<Option<Vec<ArrivedMember<B>>>, String> {
        let collective = part.collective;
        if let Some(error) = self.failed.get(&collective) {
            return Err(error.clone());
        }
        if let Some(closed) = part
            .sessions
            .iter()
            .find(|session| self.closed_sessions.contains(session))
        {
            return Err(format!(
                "all-reduce {collective:?} lost a member: {closed} closed"
            ));
        }
        let gathering = self
            .gathering
            .entry(collective)
            .or_insert_with(|| Gathering::new(part.sessions.clone()));
        if let Some(error) = gathering.misfit(part) {
            self.fail(collective, &error);
            return Err(error);
        }
        gathering.arrived[part.member as usize] = Some(member);
        if !gathering.is_complete() {
            return Ok(None);
        }
        Ok(self
            .gathering
            .remove(&collective)
            .map(|gathering| gathering.arrived.into_iter().flatten().collect()))
    }

    pub fn fail(&mut self, collective: LocalCollectiveId, reason: &str) {
        self.fail_gathering(collective, reason);
        self.failed
            .entry(collective)
            .or_insert_with(|| reason.to_string());
    }

    /// Records none of `session`'s all-reduces as failed: later parts are refused by their closed
    /// session instead.
    pub fn abandon_session(&mut self, session: SessionId) {
        self.closed_sessions.insert(session);
        while let Some(collective) = self.gathering_with_session(session) {
            let error = format!("all-reduce {collective:?} lost a member: {session} closed");
            self.fail_gathering(collective, &error);
        }
    }
}

impl<B: IrBackend> CollectiveTracker<B> {
    /// Stop gathering `collective`, sending `error` to each of its members waiting.
    fn fail_gathering(&mut self, collective: LocalCollectiveId, error: &str) {
        let Some(gathering) = self.gathering.remove(&collective) else {
            return;
        };
        for member in gathering.arrived.into_iter().flatten() {
            let _ = member.result_sender.send(Err(error.to_string()));
        }
    }

    fn gathering_with_session(&self, session: SessionId) -> Option<LocalCollectiveId> {
        self.gathering
            .iter()
            .find(|(_, gathering)| gathering.sessions.contains(&session))
            .map(|(collective, _)| *collective)
    }
}

/// The members of one all-reduce that have arrived, with its members' sessions.
struct Gathering<B: IrBackend> {
    /// Membership of a closing session, and equality with each later part's sessions.
    pub sessions: Vec<SessionId>,
    /// Position by member index, read in member order once every member has arrived.
    pub arrived: Vec<Option<ArrivedMember<B>>>,
}

impl<B: IrBackend> Gathering<B> {
    pub fn new(sessions: Vec<SessionId>) -> Self {
        let arrived = sessions.iter().map(|_| None).collect();
        Self { sessions, arrived }
    }

    /// Why `part` does not fit this all-reduce, if it does not.
    pub fn misfit(&self, part: &LocalAllReducePart) -> Option<String> {
        let (member, collective) = (part.member, part.collective);
        if self.sessions != part.sessions {
            return Some(format!(
                "member {member} of all-reduce {collective:?} names other members"
            ));
        }
        let arrived = self
            .arrived
            .get(member as usize)
            .expect("the member is below the part's member count");
        if arrived.is_some() {
            return Some(format!(
                "member {member} of all-reduce {collective:?} arrived twice"
            ));
        }
        None
    }

    pub fn is_complete(&self) -> bool {
        self.arrived.iter().all(Option::is_some)
    }
}

/// A member that has handed its tensor to an all-reduce, waiting for its result.
struct ArrivedMember<B: IrBackend> {
    pub tensor: FloatTensor<B>,
    pub result_sender: oneshot::Sender<Result<FloatTensor<B>, String>>,
}

/// Holds the devices sessions granted to a same-server link probe, until the probe takes one.
struct LinkGranter<B: IrBackend> {
    /// Keyed by the capability the probing client holds.
    grants: Mutex<HashMap<TransferCapability, LinkGrant<B>>>,
}

impl<B: IrBackend> LinkGranter<B> {
    pub fn new() -> Self {
        Self {
            grants: Mutex::new(HashMap::new()),
        }
    }

    pub async fn grant(
        &self,
        granter: SessionId,
        capability: TransferCapability,
        device: Device<B>,
    ) {
        self.grants
            .lock()
            .await
            .insert(capability, LinkGrant { granter, device });
    }

    pub async fn take(&self, capability: TransferCapability) -> Option<Device<B>> {
        let grant = self.grants.lock().await.remove(&capability)?;
        Some(grant.device)
    }

    pub async fn purge_session(&self, session: SessionId) {
        self.grants
            .lock()
            .await
            .retain(|_, grant| grant.granter != session);
    }
}

/// A device granted to a link probe, with the session that granted it.
struct LinkGrant<B: IrBackend> {
    pub granter: SessionId,
    pub device: Device<B>,
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use burn_backend::{DType, ExecutionError, Shape, TensorData, ops::FloatTensorOps};
    use burn_flex::Flex;
    use burn_ir::{TensorId, TensorIr};
    use std::{future::Future, pin::Pin, task::Poll, time::Duration};

    type Reduced<'a> = Pin<Box<dyn Future<Output = Result<FloatTensor<Flex>, String>> + 'a>>;

    fn part(
        collective: LocalCollectiveId,
        member: u32,
        sessions: &[SessionId],
    ) -> LocalAllReducePart {
        LocalAllReducePart {
            tensor: TensorIr::uninit(TensorId::new(member as u64), Shape::new([2]), DType::F32),
            out: TensorId::new(10 + member as u64),
            collective,
            member,
            sessions: sessions.to_vec(),
            op: ReduceOperation::Sum,
        }
    }

    fn sessions(members: usize) -> Vec<SessionId> {
        (0..members).map(|_| SessionId::new()).collect()
    }

    fn tensor(values: [f32; 2]) -> FloatTensor<Flex> {
        Flex::float_from_data(TensorData::from(values), &Default::default())
    }

    fn failure(reason: &str) -> Exposed<Flex> {
        Err(TensorError::new(ExecutionError::with_context(
            reason.to_string(),
        )))
    }

    /// Whether `future` is still waiting after one poll.
    async fn is_waiting<F: Future + ?Sized>(mut future: Pin<&mut F>) -> bool {
        std::future::poll_fn(|cx| Poll::Ready(future.as_mut().poll(cx).is_pending())).await
    }

    async fn within_deadline<F: Future>(future: F, stuck: &str) -> F::Output {
        tokio::time::timeout(Duration::from_secs(10), future)
            .await
            .expect(stuck)
    }

    /// The all-reduce of `collective`'s first member, already waiting for the others.
    async fn first_member_waiting<'a>(
        comm: &'a LocalCommService<Flex>,
        collective: LocalCollectiveId,
        members: &[SessionId],
    ) -> Reduced<'a> {
        let first_part = part(collective, 0, members);
        let mut first: Reduced<'a> = Box::pin(async move {
            comm.all_reduce(&first_part, tensor([1.0, 2.0]), StreamId::current())
                .await
        });
        assert!(is_waiting(first.as_mut()).await);
        first
    }

    async fn gathers_no_all_reduce(comm: &LocalCommService<Flex>) -> bool {
        comm.all_reduces.tracker.lock().await.gathering.is_empty()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_take_waits_for_its_transfer_to_be_exposed() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let transfer_id = LocalTransferId::from(0);
        let mut taken = pin!(comm.take(transfer_id));
        assert!(is_waiting(taken.as_mut()).await);

        comm.expose(SessionId::new(), transfer_id, failure("exposed"))
            .await;

        let taken = within_deadline(taken, "the take was left waiting").await;
        assert!(taken.is_err());
    }

    #[tokio::test]
    async fn a_closed_sessions_exposed_tensor_is_purged() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let (source, other) = (SessionId::new(), SessionId::new());
        comm.expose(source, LocalTransferId::from(0), failure("exposed"))
            .await;
        comm.expose(other, LocalTransferId::from(1), failure("exposed"))
            .await;

        comm.purge_session(source).await;

        let _ = within_deadline(
            comm.take(LocalTransferId::from(1)),
            "the other session's transfer was purged",
        )
        .await;
        assert!(comm.parks_no_transfer().await);
    }

    #[tokio::test]
    async fn a_link_grant_is_taken_once() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let capability = TransferCapability::random();

        comm.grant_link(SessionId::new(), capability, Default::default())
            .await;

        assert!(comm.take_link(capability).await.is_some());
        assert!(comm.take_link(capability).await.is_none());
    }

    #[tokio::test]
    async fn a_closed_sessions_link_grant_is_purged() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let (session, capability) = (SessionId::new(), TransferCapability::random());
        let other = TransferCapability::random();
        comm.grant_link(session, capability, Default::default())
            .await;
        comm.grant_link(SessionId::new(), other, Default::default())
            .await;

        comm.purge_session(session).await;

        assert!(comm.take_link(capability).await.is_none());
        assert!(comm.take_link(other).await.is_some());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn every_member_receives_the_reduction_once_the_last_arrives() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let collective = LocalCollectiveId::random();
        let members = sessions(2);
        let first = first_member_waiting(&comm, collective, &members).await;

        let second = comm
            .all_reduce(
                &part(collective, 1, &members),
                tensor([3.5, 4.0]),
                StreamId::current(),
            )
            .await
            .unwrap();
        let first = within_deadline(first, "the waiting member was left waiting")
            .await
            .unwrap();

        for reduced in [first, second] {
            Flex::float_into_data(reduced)
                .await
                .unwrap()
                .assert_eq(&TensorData::from([4.5f32, 6.0]), false);
        }
    }

    #[tokio::test]
    async fn a_member_outside_its_all_reduce_is_refused() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);

        for (member, members) in [(2, sessions(2)), (0, sessions(3))] {
            let refused = comm
                .all_reduce(
                    &part(LocalCollectiveId::random(), member, &members),
                    tensor([1.0, 2.0]),
                    StreamId::current(),
                )
                .await;

            assert!(refused.is_err());
        }
        assert!(gathers_no_all_reduce(&comm).await);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_member_arriving_twice_fails_the_member_waiting() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let collective = LocalCollectiveId::random();
        let members = sessions(2);
        let first = first_member_waiting(&comm, collective, &members).await;

        let duplicate = comm
            .all_reduce(
                &part(collective, 0, &members),
                tensor([3.0, 4.0]),
                StreamId::current(),
            )
            .await;
        let first = within_deadline(first, "the waiting member was left waiting").await;

        assert!(duplicate.is_err());
        assert!(first.is_err());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_part_naming_other_members_fails_the_member_waiting() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let collective = LocalCollectiveId::random();
        let (members, strangers) = (sessions(2), sessions(2));
        let first = first_member_waiting(&comm, collective, &members).await;

        let stranger = comm
            .all_reduce(
                &part(collective, 1, &strangers),
                tensor([3.0, 4.0]),
                StreamId::current(),
            )
            .await;
        let first = within_deadline(first, "the waiting member was left waiting").await;

        assert!(stranger.is_err());
        assert!(first.is_err());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_member_arriving_after_a_duplicate_failed_its_all_reduce_is_refused() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let collective = LocalCollectiveId::random();
        let members = sessions(2);
        let _first = first_member_waiting(&comm, collective, &members).await;
        let _ = comm
            .all_reduce(
                &part(collective, 0, &members),
                tensor([3.0, 4.0]),
                StreamId::current(),
            )
            .await;

        let late = within_deadline(
            comm.all_reduce(
                &part(collective, 1, &members),
                tensor([5.0, 6.0]),
                StreamId::current(),
            ),
            "a member arriving after the failure was left waiting",
        )
        .await;

        assert!(late.is_err());
    }

    #[tokio::test]
    async fn a_member_arriving_after_a_reported_failure_is_refused() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let collective = LocalCollectiveId::random();
        let members = sessions(2);
        comm.fail(
            &part(collective, 1, &members),
            "its input was never produced",
        )
        .await;

        let late = within_deadline(
            comm.all_reduce(
                &part(collective, 0, &members),
                tensor([1.0, 2.0]),
                StreamId::current(),
            ),
            "a member arriving after the failure was left waiting",
        )
        .await;

        assert!(late.is_err());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_member_that_cannot_take_part_fails_the_one_waiting() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let collective = LocalCollectiveId::random();
        let members = sessions(2);
        let first = first_member_waiting(&comm, collective, &members).await;

        comm.fail(
            &part(collective, 1, &members),
            "its input was never produced",
        )
        .await;
        let first = within_deadline(first, "the waiting member was left waiting").await;

        assert!(first.is_err());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_failure_of_a_part_that_does_not_fit_is_ignored() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let collective = LocalCollectiveId::random();
        let members = sessions(2);
        let mut first = first_member_waiting(&comm, collective, &members).await;

        comm.fail(&part(collective, 2, &members), "a member past the others")
            .await;

        assert!(is_waiting(first.as_mut()).await);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_closing_session_fails_every_all_reduce_it_is_part_of() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let members = sessions(2);
        let first = first_member_waiting(&comm, LocalCollectiveId::random(), &members).await;
        let second = first_member_waiting(&comm, LocalCollectiveId::random(), &members).await;

        comm.abandon_session(members[1]).await;
        let first = within_deadline(first, "the first all-reduce was left waiting").await;
        let second = within_deadline(second, "the second all-reduce was left waiting").await;

        assert!(first.is_err());
        assert!(second.is_err());
        assert!(gathers_no_all_reduce(&comm).await);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_session_outside_an_all_reduce_that_closes_leaves_it_gathering() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let collective = LocalCollectiveId::random();
        let members = sessions(2);
        let mut first = first_member_waiting(&comm, collective, &members).await;

        comm.abandon_session(SessionId::new()).await;

        assert!(is_waiting(first.as_mut()).await);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_part_naming_a_session_closed_mid_gathering_is_refused() {
        let comm = LocalCommService::<Flex>::with_hosted_device_count(2);
        let collective = LocalCollectiveId::random();
        let members = sessions(2);
        let _first = first_member_waiting(&comm, collective, &members).await;
        comm.abandon_session(members[1]).await;

        let late = within_deadline(
            comm.all_reduce(
                &part(collective, 1, &members),
                tensor([3.0, 4.0]),
                StreamId::current(),
            ),
            "the closed session's own part was left waiting",
        )
        .await;

        assert!(late.is_err());
    }
}
