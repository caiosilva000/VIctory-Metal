//! Cycle 55 (C55-TRANSPORT-RESILIENCE): a Wire v3 reconnect is a *new session*,
//! a lost session is one named terminal state instead of a reconnect per frame,
//! and a refused transport never reports a registration as a success.
//!
//! Deterministic and CPU-only: a loopback fake host implements the wire's own
//! session rules (numbering from `1`, a per-session list ledger) and the tests
//! drive the real [`WireV3Client`] through it. No title, no GPU, no host process.
//!
//! Evidence reproduced by these tests: boot `c55-boot175long` presented frame
//! 2340, then a submit timed out, the one reconnect succeeded, and the re-sent
//! frame carried the old session's number — `METAL_HOST_ERROR sequence=11838
//! reason=submission sequence mismatch: expected 1, got 11838` — after which
//! every frame reconnected and failed with `wire v3 client is not connected`.
//!
//! Every assertion prints a greppable `c55transport verdict:` line.

use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use victory_gpu::native_metal::client::{
    KIND_ACK, KIND_AUTH, KIND_REGISTER, KIND_SAMPLER_REG, KIND_SUBMISSION_V3, KIND_TEXTURE_REG,
    SESSION_LOST_RECONNECT, SessionState, WireV3Client,
};
use victory_gpu::native_metal::queue::{
    E_FAIL, NativeQueueError, V3Sink, native_queue_install_client, native_queue_reset,
    native_session_terminal_reason, register_texture_with_reason, submit_recorded_batch,
    texture_registered,
};
use victory_gpu::native_metal::sampler::{SamplerStateDesc, sampler_handle};
use victory_gpu::native_metal::telemetry::{self, submit_refusals};
use victory_metal::wire::ListIdentity;
use victory_metal::wire_v3::{CommandV3, Present, SubmissionV3, decode_submission_v3};

/// The fixed header of a `V3RQ` request envelope.
const V3_REQUEST_HEADER_LEN: usize = 16;
/// Transport envelope: one kind byte and a `u32` payload length.
const ENVELOPE_LEN: usize = 5;
const SECRET: [u8; 32] = [0x5a; 32];
const TEST_TIMEOUT: Duration = Duration::from_secs(5);
/// An unmappable fence-page path, so the test never reads a leaked share dir.
const NO_FENCE_PAGE: &str = "/nonexistent/victory-c55/gpu-fence.v1.page";
/// The guest sequence the boot died on (a process-wide counter, not a session
/// number). The session must renumber it to `1`.
const GUEST_SEQUENCE: u32 = 11_838;
const LIST_ID: u64 = 0x1234;

fn verdict(text: String) {
    println!("c55transport verdict: {text}");
}

/// Serialises the tests that install a client in the process-global queue.
fn serialized() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|failure| failure.into_inner())
}

/// Removes the endpoint environment, so no test dials a developer's host.
fn clear_endpoint_env() {
    for name in [
        "VICTORY_METAL_ENDPOINT",
        "VICTORY_METAL_SECRET",
        "VICTORY_METAL_PORT",
        "VICTORY_BACKEND",
        "VICTORY_METAL_FENCE_PAGE",
        "VICTORY_METAL_SHARE_DIR",
    ] {
        // SAFETY: the test file serialises its own access to the environment
        // and no other thread in this binary reads these variables.
        unsafe { std::env::remove_var(name) };
    }
}

fn submission(sequence: u32) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: Some(ListIdentity {
            list_id: LIST_ID,
            list_generation: 1,
        }),
        commands: vec![CommandV3::Present(Present {
            surface_id: 7,
            sync_interval: 0,
        })],
    }
}

fn encoded(sequence: u32) -> Vec<u8> {
    victory_metal::wire_v3::encode_submission_v3(&submission(sequence))
        .expect("the canonical v3 codec encodes the test frame")
}

fn read_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut envelope = [0u8; ENVELOPE_LEN];
    stream.read_exact(&mut envelope).expect("frame header");
    let length = u32::from_le_bytes(envelope[1..].try_into().expect("four bytes")) as usize;
    let mut payload = vec![0u8; length];
    stream.read_exact(&mut payload).expect("frame payload");
    (envelope[0], payload)
}

fn write_frame(stream: &mut TcpStream, kind: u8, payload: &[u8]) {
    let length = u32::try_from(payload.len()).expect("payload fits u32");
    stream.write_all(&[kind]).expect("kind byte");
    stream.write_all(&length.to_le_bytes()).expect("length");
    stream.write_all(payload).expect("payload");
    stream.flush().expect("flush");
}

fn accept_authenticated(listener: &TcpListener) -> TcpStream {
    let (mut stream, _) = listener.accept().expect("accept the guest");
    stream
        .set_read_timeout(Some(TEST_TIMEOUT))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(TEST_TIMEOUT))
        .expect("write timeout");
    let (kind, payload) = read_frame(&mut stream);
    assert_eq!(kind, KIND_AUTH, "the first frame authenticates");
    assert_eq!(payload, SECRET, "the guest sends the configured secret");
    write_frame(&mut stream, KIND_ACK, &[0]);
    stream
}

/// The session number and inner frame a kind 5 request carries.
fn carried_request(payload: &[u8]) -> (u32, SubmissionV3) {
    assert_eq!(&payload[..4], b"V3RQ", "the request starts with V3RQ");
    let envelope_sequence = u32::from_le_bytes([payload[6], payload[7], payload[8], payload[9]]);
    let inner = decode_submission_v3(&payload[V3_REQUEST_HEADER_LEN..])
        .expect("the host decodes the carried frame");
    assert_eq!(
        envelope_sequence, inner.sequence,
        "both sequence fields carry the session's number"
    );
    (envelope_sequence, inner)
}

/// One loopback host for one test, bound to port 0.
struct TestHost {
    port: u16,
    handle: Option<JoinHandle<()>>,
}

impl TestHost {
    fn spawn<F>(handler: F) -> Self
    where
        F: FnOnce(TcpListener) + Send + 'static,
    {
        let listener =
            TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).expect("bind loopback");
        let port = listener.local_addr().expect("listener address").port();
        let handle = thread::spawn(move || handler(listener));
        Self {
            port,
            handle: Some(handle),
        }
    }

    fn endpoint(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn client(&self) -> WireV3Client {
        WireV3Client::connect_with_fence_page(
            &self.endpoint(),
            &SECRET,
            TEST_TIMEOUT,
            Some(std::path::PathBuf::from(NO_FENCE_PAGE)),
        )
        .expect("the fake host accepts the session")
    }
}

impl Drop for TestHost {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// A new connection is a new host session: its first submission is sequence
/// `1`, the per-session ledger refuses a duplicate once, and the same list
/// executes again in the next session.
#[test]
fn a_new_connection_is_a_new_session_with_its_own_ledger() {
    let (report_sender, report_receiver) = mpsc::channel::<(u32, u32, u32)>();
    let host = TestHost::spawn(move |listener| {
        // Session 1: one execution, then the duplicate is refused by the
        // ledger, then the host abandons the session.
        let mut first = accept_authenticated(&listener);
        let (kind, payload) = read_frame(&mut first);
        assert_eq!(kind, KIND_SUBMISSION_V3);
        let (sequence, carried) = carried_request(&payload);
        assert_eq!(
            sequence, 1,
            "the guest's {GUEST_SEQUENCE} is the session's first submission"
        );
        assert_eq!(carried.list.map(|list| list.list_id), Some(LIST_ID));
        let mut executions = 1u32;
        write_frame(
            &mut first,
            KIND_SUBMISSION_V3,
            &victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                sequence,
                status: victory_metal::wire::ReplyStatus::Ok,
            })
            .expect("reply encodes"),
        );
        // The same encoded frame again: the client must not launder it into a
        // new submission, so the host's ledger answers AlreadyExecuted.
        let (kind, payload) = read_frame(&mut first);
        assert_eq!(kind, KIND_SUBMISSION_V3);
        let (duplicate, _) = carried_request(&payload);
        assert_eq!(
            duplicate, 1,
            "a duplicate keeps the session number it was first sent with"
        );
        write_frame(
            &mut first,
            KIND_SUBMISSION_V3,
            &victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                sequence: duplicate,
                status: victory_metal::wire::ReplyStatus::AlreadyExecuted,
            })
            .expect("reply encodes"),
        );
        // Abandon the session without a close frame: the client's next send
        // fails and takes its one reconnect.
        first
            .shutdown(std::net::Shutdown::Both)
            .expect("shutdown session 1");

        // Session 2: a fresh ledger, so the same list executes once again.
        let mut second = accept_authenticated(&listener);
        let (kind, payload) = read_frame(&mut second);
        assert_eq!(kind, KIND_SUBMISSION_V3);
        let (sequence, carried) = carried_request(&payload);
        assert_eq!(sequence, 1, "the new session numbers from 1 again");
        assert_eq!(carried.list.map(|list| list.list_id), Some(LIST_ID));
        executions += 1;
        write_frame(
            &mut second,
            KIND_SUBMISSION_V3,
            &victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                sequence,
                status: victory_metal::wire::ReplyStatus::Ok,
            })
            .expect("reply encodes"),
        );
        // Hold the session open until the client drops it. The report goes
        // first: the channel buffers it, so the test never waits on this read.
        report_sender
            .send((1, 1, executions))
            .expect("report the sessions");
        let mut byte = [0u8; 1];
        let _ = second.read(&mut byte);
    });

    let mut client = host.client();
    assert_eq!(client.session_state(), SessionState::Live);

    let frame = encoded(GUEST_SEQUENCE);
    assert_eq!(
        client.send(&frame),
        Ok(victory_metal::wire::ReplyStatus::Ok)
    );
    assert_eq!(
        client.last_wire_sequence(),
        Some(1),
        "the session stamped its first number"
    );
    // A genuine duplicate: same bytes, same session. The client keeps the
    // session number, so the host refuses it exactly once.
    assert_eq!(
        client.send(&frame),
        Ok(victory_metal::wire::ReplyStatus::AlreadyExecuted),
        "a duplicate in one session is refused, not renumbered into a new submission"
    );
    // The next frame finds the abandoned session, reconnects once and is the
    // new session's first submission.
    assert_eq!(
        client.send(&encoded(GUEST_SEQUENCE + 1)),
        Ok(victory_metal::wire::ReplyStatus::Ok)
    );
    assert_eq!(client.reconnects(), 1, "exactly one reconnect");
    assert_eq!(
        client.session_epoch(),
        2,
        "the reconnect opened a new session"
    );
    assert_eq!(client.session_state(), SessionState::Live);

    let (first_sequence, duplicate_sequence, executions) = report_receiver
        .recv_timeout(TEST_TIMEOUT)
        .expect("the host reports its sessions");
    assert_eq!(
        (first_sequence, duplicate_sequence, executions),
        (1, 1, 2),
        "session 1's first = 1, the duplicate kept 1, and each session executed the list once"
    );
    verdict("new connection = new session, sequence 1, per-session ledger".to_string());
}

/// The registrations a session needs are replayed on the new connection, with
/// the exact payloads the first session sent, before its first submission.
#[test]
fn a_reconnect_replays_the_registrations_before_the_first_submission() {
    let descriptor = SamplerStateDesc::NEAREST_CLAMP;
    let sampler = sampler_handle(&descriptor).expect("a sampler handle");
    let texture = 0x2000u64;
    let allocation = 5u64;
    let (report_sender, report_receiver) =
        mpsc::channel::<(Vec<(u8, Vec<u8>)>, Vec<(u8, Vec<u8>)>)>();
    let host = TestHost::spawn(move |listener| {
        let mut first = accept_authenticated(&listener);
        let mut session_one = Vec::new();
        for _ in 0..3 {
            let (kind, payload) = read_frame(&mut first);
            assert!(
                matches!(kind, KIND_REGISTER | KIND_TEXTURE_REG | KIND_SAMPLER_REG),
                "unexpected registration kind {kind}"
            );
            write_frame(&mut first, KIND_ACK, &[0]);
            session_one.push((kind, payload));
        }
        let (kind, payload) = read_frame(&mut first);
        assert_eq!(kind, KIND_SUBMISSION_V3);
        let (sequence, _) = carried_request(&payload);
        assert_eq!(sequence, 1);
        write_frame(
            &mut first,
            KIND_SUBMISSION_V3,
            &victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                sequence,
                status: victory_metal::wire::ReplyStatus::Ok,
            })
            .expect("reply encodes"),
        );
        first
            .shutdown(std::net::Shutdown::Both)
            .expect("shutdown session 1");

        let mut second = accept_authenticated(&listener);
        let mut session_two = Vec::new();
        for _ in 0..3 {
            let (kind, payload) = read_frame(&mut second);
            assert!(
                matches!(kind, KIND_REGISTER | KIND_TEXTURE_REG | KIND_SAMPLER_REG),
                "the new session replayed a registration first, got kind {kind}"
            );
            write_frame(&mut second, KIND_ACK, &[0]);
            session_two.push((kind, payload));
        }
        let (kind, payload) = read_frame(&mut second);
        assert_eq!(kind, KIND_SUBMISSION_V3);
        let (sequence, _) = carried_request(&payload);
        assert_eq!(sequence, 1, "the replayed session starts at sequence 1");
        write_frame(
            &mut second,
            KIND_SUBMISSION_V3,
            &victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                sequence,
                status: victory_metal::wire::ReplyStatus::Ok,
            })
            .expect("reply encodes"),
        );
        report_sender
            .send((session_one, session_two))
            .expect("report the registrations");
        let mut byte = [0u8; 1];
        let _ = second.read(&mut byte);
    });

    let mut client = host.client();
    assert!(
        client
            .register_allocation(allocation, 8192)
            .expect("the session registers the allocation")
    );
    assert!(
        client
            .register_texture(texture, 1, 1, 0, 1, 1, 64, 64, 1, 1, 1)
            .expect("the session registers the texture")
    );
    assert!(
        client
            .register_sampler(sampler, &descriptor)
            .expect("the session registers the sampler")
    );
    assert_eq!(
        client.send(&encoded(GUEST_SEQUENCE)),
        Ok(victory_metal::wire::ReplyStatus::Ok)
    );
    // The session is abandoned; the next frame reconnects, replays the three
    // registrations and is sent as the new session's first submission.
    assert_eq!(
        client.send(&encoded(GUEST_SEQUENCE + 1)),
        Ok(victory_metal::wire::ReplyStatus::Ok)
    );
    assert_eq!(client.reconnects(), 1);
    assert_eq!(client.session_epoch(), 2);
    assert_eq!(
        client.replayed_registrations(),
        3,
        "every registration the session needs was replayed"
    );
    let (session_one, session_two) = report_receiver
        .recv_timeout(TEST_TIMEOUT)
        .expect("the host reports its registrations");
    assert_eq!(
        session_one, session_two,
        "the replay sends exactly the frames the first session sent"
    );
    verdict(
        "reconnect replays allocation, texture and sampler before the first submit".to_string(),
    );
}

/// A refused transport is a terminal session, and a resource registration must
/// refuse with a concrete `HRESULT` instead of reporting success (a null object
/// with `S_OK` is what the guest's null write came from). The terminal refusal
/// is counted once, not once per frame.
#[test]
fn a_refused_transport_is_terminal_and_never_a_silent_success() {
    let _serial = serialized();
    clear_endpoint_env();
    let (extra_sender, extra_receiver) = mpsc::channel::<usize>();
    let host = TestHost::spawn(move |listener| {
        let mut first = accept_authenticated(&listener);
        let (kind, _payload) = read_frame(&mut first);
        assert_eq!(kind, KIND_SUBMISSION_V3);
        first
            .shutdown(std::net::Shutdown::Both)
            .expect("shutdown session 1");
        // The one reconnect is refused at authentication, deterministically.
        let (mut second, _) = listener.accept().expect("the one reconnect");
        second
            .set_read_timeout(Some(TEST_TIMEOUT))
            .expect("read timeout");
        let (kind, _payload) = read_frame(&mut second);
        assert_eq!(kind, KIND_AUTH);
        write_frame(&mut second, KIND_ACK, &[1]);
        // Anything after that would be the per-frame reconnect this change
        // removes.
        let _ = listener.set_nonblocking(true);
        thread::sleep(Duration::from_millis(200));
        let mut extra = 0usize;
        while let Ok((stream, _)) = listener.accept() {
            extra += 1;
            drop(stream);
        }
        extra_sender.send(extra).expect("report extra connections");
    });

    native_queue_reset();
    let mut client = host.client();
    let before_losses = telemetry::session_losses();
    let error = client
        .send(&encoded(GUEST_SEQUENCE))
        .expect_err("a refused reconnect ends the session");
    let NativeQueueError::Transport(message) = &error else {
        panic!("expected a transport error, got {error:?}");
    };
    assert!(
        message.contains(SESSION_LOST_RECONNECT),
        "the terminal reason is named: {message}"
    );
    assert_eq!(
        client.session_state(),
        SessionState::Lost {
            reason: SESSION_LOST_RECONNECT
        }
    );
    assert_eq!(
        client.reconnects(),
        0,
        "the refused reconnect does not count"
    );
    assert_eq!(
        telemetry::session_losses(),
        before_losses + 1,
        "the terminal state is published once"
    );

    // Install the lost session and prove the guest-side registration wrapper
    // cannot answer "registered" for it.
    native_queue_install_client(client);
    assert_eq!(
        native_session_terminal_reason(),
        Some(SESSION_LOST_RECONNECT),
        "the queue can observe the named terminal state"
    );
    assert!(
        !texture_registered(0x3000),
        "a lost session has registered nothing"
    );
    let registrations_before = telemetry::registration_failures();
    let refusal = register_texture_with_reason(0x3000, 1, 1, 0, 1, 1, 64, 64, 1, 1, 1)
        .expect_err("a registration on a lost session is an explicit failure");
    let NativeQueueError::Transport(reason) = &refusal else {
        panic!("expected the terminal transport error, got {refusal:?}");
    };
    assert!(
        reason.contains(SESSION_LOST_RECONNECT),
        "the registration names the terminal state: {reason}"
    );
    assert_eq!(
        refusal.hresult(),
        E_FAIL,
        "the wrapper hands the title a concrete failure HRESULT, never a null object with S_OK"
    );
    assert_eq!(
        telemetry::registration_failures(),
        registrations_before + 1,
        "the degraded registration is counted"
    );

    // Two batches on the lost session: both fail explicitly, and the terminal
    // refusal is counted once (not once per frame).
    let refused_before = telemetry::global()
        .named_submit_refusal_histogram()
        .get(submit_refusals::SESSION_LOST)
        .copied()
        .unwrap_or(0);
    for _ in 0..2 {
        let batch = submission(GUEST_SEQUENCE + 1);
        let error = submit_recorded_batch(std::slice::from_ref(&batch), 0)
            .expect_err("a lost session refuses every batch explicitly");
        assert_eq!(error.hresult(), E_FAIL, "the title sees E_FAIL every frame");
    }
    assert_eq!(
        telemetry::global()
            .named_submit_refusal_histogram()
            .get(submit_refusals::SESSION_LOST)
            .copied()
            .unwrap_or(0),
        refused_before + 1,
        "the terminal refusal is counted once for the session"
    );
    assert_eq!(
        extra_receiver
            .recv_timeout(TEST_TIMEOUT)
            .expect("extra connection count"),
        0,
        "a terminal session never dials the host again"
    );
    native_queue_reset();
    assert_eq!(
        native_session_terminal_reason(),
        None,
        "a reset queue holds no terminal session"
    );
    verdict("lost session: one named state, E_FAIL registrations, one counted refusal".to_string());
}
