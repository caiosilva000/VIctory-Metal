//! Cycle 54e (C54-LEDGER-CONTINUATION) CPU proofs: every continuation of one
//! streamed command list is executed exactly once and in order, and a genuine
//! replay is still refused.
//!
//! The host decides "already executed" in two places, both keyed by the wire
//! list identity **alone** (Boot #171 refused 49 submissions with
//! `list 92 generation 104 was already executed`):
//!
//! * `victory_metal::cmdlist::ListLedger::begin` refuses an identity that is in
//!   flight or completed with *any* sequence — the
//!   `executed_identities.contains(&identity_key)` check — so a continuation
//!   that reused its recording's identity was read as a replay of part 0;
//! * `victory_metal::macos::device::DeviceState::list_was_executed` keeps the
//!   same `(list_id, list_generation)` set behind the executor.
//!
//! The fix is producer-side: a continuation carries a virtual list id derived
//! from the recorded one and its part index
//! (`victory_gpu::native_metal::producer::logical_list_identity` decodes it
//! back). These tests drive the real ledger through the exact claim path
//! `ipc_host::execute_or_refuse_v3` uses — `begin`, execute, `complete` — and
//! prove the result. No socket, title or GPU is involved: only a scene-path
//! boot can show the live `ledger` refusal count fall to zero.

use victory_gpu::native_metal::producer::{
    logical_list_identity, DepthTarget, MetalProducer, RenderTarget, ResourceId, VertexBufferView,
};
use victory_metal::cmdlist::{ListLedger, RingError};
use victory_metal::wire::ListIdentity;
use victory_metal::wire_v3::{CommandV3, PrimitiveTopology, SubmissionV3, MAX_COMMANDS_V3};

fn resource(allocation_id: u64) -> ResourceId {
    ResourceId::new(allocation_id, 1).expect("a test resource identity")
}

/// A producer ready to draw one pass with full fixed-function and vertex state.
fn draw_producer(list_id: u64, generation: u32) -> MetalProducer {
    let mut producer = MetalProducer::new(list_id, generation).expect("producer");
    producer
        .set_render_targets(
            &[RenderTarget::cleared(resource(0x1000), [0.0, 0.0, 0.0, 1.0])],
            Some(DepthTarget::new(resource(0x3000))),
        )
        .expect("render targets");
    producer
        .set_viewport(0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0)
        .expect("viewport");
    producer
        .set_scissor_edges(0, 0, 1920, 1080)
        .expect("scissor");
    producer
        .set_topology(PrimitiveTopology::TriangleList)
        .expect("topology");
    producer.set_pipeline(0x900).expect("graphics pipeline");
    producer
        .set_vertex_buffers_at(
            0,
            &[VertexBufferView {
                address: 0x10_0000,
                size: 4096,
                stride: 32,
            }],
        )
        .expect("vertex buffer");
    producer
        .set_blend_factor([0.0, 0.0, 0.0, 1.0])
        .expect("blend factor");
    producer.set_stencil_ref(3).expect("stencil ref");
    producer
}

/// One `DrawInstanced`'s `vertex_count_per_instance`, in recorded order.
fn draw_widths(submissions: &[SubmissionV3]) -> Vec<u32> {
    submissions
        .iter()
        .flat_map(|submission| submission.commands.iter())
        .filter_map(|command| match command {
            CommandV3::DrawInstanced(draw) => Some(draw.vertex_count_per_instance),
            _ => None,
        })
        .collect()
}

/// A host model of `ipc_host::execute_or_refuse_v3`: the sequence must be the
/// next expected one (so no submission can be reordered or interleaved), the
/// ledger must admit the list identity, and an admitted submission executes its
/// draws exactly once.
#[derive(Default)]
struct LedgerHost {
    ledger: ListLedger,
    next_sequence: u32,
    draws: u64,
    accepted: Vec<ListIdentity>,
    refusals: Vec<(u32, RingError)>,
}

enum Outcome {
    Executed,
    Refused(RingError),
}

impl LedgerHost {
    fn new() -> Self {
        // The host's first session sequence is 1; the ledger refuses 0.
        Self {
            next_sequence: 1,
            ..Self::default()
        }
    }

    /// Delivers one submission, with the host's own next session sequence.
    fn deliver(&mut self, submission: &SubmissionV3) -> Outcome {
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        let Some(identity) = submission.list else {
            // A submission without a list identity is not ledger-guarded.
            self.draws += draw_count(submission);
            return Outcome::Executed;
        };
        match self.ledger.begin(identity, sequence) {
            Ok(()) => {
                self.draws += draw_count(submission);
                self.ledger.complete(identity, sequence);
                self.accepted.push(identity);
                Outcome::Executed
            }
            Err(error) => {
                self.refusals.push((sequence, error));
                Outcome::Refused(error)
            }
        }
    }

    /// Delivers a whole batch in recorded order and returns each outcome.
    fn deliver_all(&mut self, submissions: &[SubmissionV3]) -> Vec<Outcome> {
        submissions.iter().map(|s| self.deliver(s)).collect()
    }
}

fn draw_count(submission: &SubmissionV3) -> u64 {
    submission
        .commands
        .iter()
        .filter(|command| matches!(command, CommandV3::DrawInstanced(_)))
        .count() as u64
}

/// The rule, proved directly: the ledger keys an executed list by
/// `(list_id, generation)` and refuses it again even under a fresh sequence.
/// This is why a continuation cannot reuse its recording's identity — and the
/// refusal Boot #171 counted 49 times.
#[test]
fn a_reused_recording_identity_is_refused_even_with_a_new_sequence() {
    let mut producer = draw_producer(92, 104);
    producer.draw(3, 1, 0, 0).expect("draw");
    let submission = producer.flush().expect("flush");

    let mut host = LedgerHost::new();
    assert!(
        matches!(host.deliver(&submission), Outcome::Executed),
        "the recording's own submission executes"
    );
    assert_eq!(host.draws, 1);

    // The same recording delivered again: a new session sequence (which is how
    // Boot #171 delivered its continuations), the identical list identity.
    match host.deliver(&submission) {
        Outcome::Refused(error) => assert_eq!(
            error,
            RingError::AlreadyExecuted,
            "the identity-only rule is what refuses a reuse"
        ),
        Outcome::Executed => panic!("a reused recording identity must not execute twice"),
    }
    assert_eq!(host.draws, 1, "the refused replay ran nothing");
    assert_eq!(host.refusals.len(), 1, "the refusal is counted once");
}

/// One logical list split into N submissions: every part is accepted, in order,
/// and each of its draws executes exactly once.
#[test]
fn every_continuation_is_accepted_in_order_and_executes_once() {
    const DRAWS: u32 = 5_000;

    let mut producer = draw_producer(0x54_E1, 1);
    for index in 0..DRAWS {
        // Distinct widths make the order observable, not just the count.
        producer
            .draw(1 + index % 7, 1, 0, 0)
            .unwrap_or_else(|error| panic!("draw {index} was refused: {error}"));
    }
    let submissions = producer.flush_all().expect("flush_all");
    assert!(
        submissions.len() > 1,
        "a {DRAWS}-draw list must be streamed into several submissions, got {}",
        submissions.len()
    );
    for (index, submission) in submissions.iter().enumerate() {
        assert!(
            submission.commands.len() <= MAX_COMMANDS_V3,
            "submission {index} carries {} commands, over the wire bound",
            submission.commands.len()
        );
    }

    // The boot's symptom first: every part is admitted by the ledger, in order.
    let identities: Vec<ListIdentity> = submissions
        .iter()
        .map(|submission| submission.list.expect("a streamed list names an identity"))
        .collect();
    let mut host = LedgerHost::new();
    let outcomes = host.deliver_all(&submissions);
    let refused = outcomes
        .iter()
        .filter(|outcome| matches!(outcome, Outcome::Refused(_)))
        .count();
    assert_eq!(refused, 0, "no continuation may be refused as a replay");
    assert_eq!(
        host.accepted, identities,
        "every submission executes once, in recorded order"
    );
    assert_eq!(
        host.draws, u64::from(DRAWS),
        "every draw executes exactly once across the split"
    );

    // And the rule behind it: every part names its own identity, and all of
    // them decode back to the one recorded list.
    let recorded = producer.identity();
    for (part, identity) in identities.iter().enumerate() {
        let (logical, decoded_part) = logical_list_identity(*identity);
        assert_eq!(
            (logical, decoded_part),
            (recorded, part as u32),
            "submission {part} must decode to the recorded list and its part"
        );
    }
    let mut distinct = identities.clone();
    distinct.sort_by_key(|identity| (identity.list_id, identity.list_generation));
    distinct.dedup();
    assert_eq!(
        distinct.len(),
        identities.len(),
        "two submissions of one recording share a wire identity"
    );

    // The executed draws are the recorded draws, in the recorded order: a split
    // never reorders, repeats or drops one.
    let expected: Vec<u32> = (0..DRAWS).map(|index| 1 + index % 7).collect();
    assert_eq!(draw_widths(&submissions), expected);

    // A genuine replay of one continuation is still refused: same identity,
    // fresh sequence, exactly one refusal and nothing executed.
    let replayed = &submissions[submissions.len() / 2];
    let draws_before = host.draws;
    match host.deliver(&replayed) {
        Outcome::Refused(error) => assert_eq!(error, RingError::AlreadyExecuted),
        Outcome::Executed => panic!("a replayed continuation must not execute again"),
    }
    assert_eq!(host.draws, draws_before, "the refusal ran nothing");
    assert_eq!(
        host.refusals.len(),
        1,
        "one replayed submission is refused once, not once per part"
    );

    // Replaying the whole batch is refused part by part and executes nothing:
    // the ledger is not weakened into accepting duplicates.
    let draws_before = host.draws;
    let refused = host
        .deliver_all(&submissions)
        .into_iter()
        .filter(|outcome| matches!(outcome, Outcome::Refused(RingError::AlreadyExecuted)))
        .count();
    assert_eq!(
        refused,
        submissions.len(),
        "every part of a replayed stream names an identity it already executed"
    );
    assert_eq!(host.draws, draws_before, "a replayed stream runs nothing");
}

/// The unsplit control: a list that fits one submission produces the same
/// "every draw exactly once" counter through the same claim path.
#[test]
fn an_unsplit_control_reaches_the_same_draw_counter() {
    const DRAWS: u32 = 400;

    let mut producer = draw_producer(0x54_E2, 1);
    for _ in 0..DRAWS {
        producer.draw(3, 1, 0, 0).expect("draw");
    }
    let submissions = producer.flush_all().expect("flush_all");
    assert_eq!(
        submissions.len(),
        1,
        "the control list must fit one submission"
    );
    assert_eq!(
        submissions[0].list,
        Some(producer.identity()),
        "an unsplit list keeps its recorded identity, byte for byte"
    );

    let mut host = LedgerHost::new();
    host.deliver_all(&submissions);
    assert_eq!(host.draws, u64::from(DRAWS));
    assert!(host.refusals.is_empty());
}

/// The virtual identity of a continuation is a pure function of the recording
/// and the part index, so a re-recording of the same generation reproduces it
/// and stays refused.
#[test]
fn a_rerecorded_generation_keeps_the_same_virtual_identities() {
    const DRAWS: u32 = 5_000;
    let mut producer = draw_producer(0x54_E3, 9);

    let record = |producer: &mut MetalProducer| {
        for _ in 0..DRAWS {
            producer.draw(3, 1, 0, 0).expect("draw");
        }
        producer.flush_all().expect("flush_all")
    };

    let first = record(&mut producer);
    assert!(first.len() > 1, "the recording must stream");
    let second = record(&mut producer);
    assert_eq!(
        first.iter().map(|s| s.list).collect::<Vec<_>>(),
        second.iter().map(|s| s.list).collect::<Vec<_>>(),
        "a second recording of the same generation must reuse its identities"
    );

    let mut host = LedgerHost::new();
    host.deliver_all(&first);
    let draws = host.draws;
    host.deliver_all(&second);
    assert_eq!(
        host.draws, draws,
        "re-executing the same recording generation runs nothing"
    );
    assert_eq!(
        host.refusals.len(),
        first.len(),
        "each re-recorded part is refused by its reused identity"
    );
}
