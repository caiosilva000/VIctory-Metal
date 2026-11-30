//! Cycle 42: a refused PSO is a fail-safe object, and its commands are
//! counted and skipped instead of naming a host pipeline id that was never
//! registered.
//!
//! Deterministic and CPU-only: no title, no title assets, no GPU and no
//! converter. The companion in-module tests in `pipeline.rs` cover the COM
//! object itself (creation is `S_OK` with a non-null pointer even for a
//! description that cannot translate, and the refusal state is counted once);
//! this file drives the producer the list uses, with the same `RefusedStage`
//! state `SetPipelineState` installs when registration refuses.
//!
//! Every assertion prints a greppable `c42failsafe verdict:` line.

use victory_gpu::native_metal::producer::{MetalProducer, ProducerError, RefusedStage};
use victory_gpu::native_metal::telemetry::{compute_dispatch_counts, draws_refused_count};
use victory_metal::wire_v3::CommandV3;

fn verdict(text: String) {
    println!("c42failsafe verdict: {text}");
}

fn is_compute_command(command: &CommandV3) -> bool {
    matches!(
        command,
        CommandV3::SetComputePipeline(_) | CommandV3::Dispatch3d(_) | CommandV3::Dispatch1d(_)
    )
}

fn is_draw_command(command: &CommandV3) -> bool {
    matches!(
        command,
        CommandV3::SetGraphicsPipeline(_)
            | CommandV3::SetMeshPipeline(_)
            | CommandV3::DrawInstanced(_)
            | CommandV3::DrawIndexedInstanced(_)
            | CommandV3::DispatchMesh(_)
    )
}

/// A compute PSO the host refused: the dispatch is refused by name, the
/// compute-dispatch census moves by exactly one attempt and one refusal, and
/// no command names a pipeline id.
#[test]
fn refused_compute_pso_skips_the_dispatch_and_counts_it_once() {
    let (attempted, encoded, refused) = compute_dispatch_counts();
    let mut producer = MetalProducer::new(0xC42_0001, 1).expect("a producer");

    // Bind a real id first: the refused PSO must clear it, otherwise the
    // dispatch would silently run with the previous, registered pipeline.
    producer
        .set_compute_threadgroup_size([8, 1, 1])
        .expect("a threadgroup size");
    producer
        .set_compute_pipeline(0xC42_1001)
        .expect("the first pipeline binds");
    producer.set_pipeline_refused(RefusedStage::Compute);

    let error = producer
        .dispatch(1, 1, 1)
        .expect_err("a refused compute PSO cannot dispatch");
    assert!(
        matches!(error, ProducerError::MissingPipeline { stage: "compute" }),
        "c42failsafe verdict: refused compute dispatch class was {error:?}, expected missing-pipeline"
    );
    let (attempted_after, encoded_after, refused_after) = compute_dispatch_counts();
    assert_eq!(
        (
            attempted_after - attempted,
            encoded_after - encoded,
            refused_after - refused
        ),
        (1, 0, 1),
        "c42failsafe verdict: compute_dispatch delta must be attempted=1 encoded=0 refused=1"
    );
    let submission = producer.flush().expect("the list flushes");
    assert!(
        submission
            .commands
            .iter()
            .all(|command| !is_compute_command(command)),
        "c42failsafe verdict: a refused compute PSO encoded a compute command: {:?}",
        submission.commands
    );
    verdict(format!(
        "compute refused: attempted +{}, encoded +{}, refused +{}; commands={}",
        attempted_after - attempted,
        encoded_after - encoded,
        refused_after - refused,
        submission.commands.len()
    ));
}

/// A graphics PSO the host refused: the draw is refused by name, the
/// draw-refusal counter moves by exactly one, and no draw or pipeline command
/// is encoded.
#[test]
fn refused_graphics_pso_skips_the_draw_and_counts_it_once() {
    let before = draws_refused_count();
    let mut producer = MetalProducer::new(0xC42_0002, 1).expect("a producer");

    // A registered graphics pipeline first: the refusal must drop it.
    producer
        .set_pipeline(0xC42_2001)
        .expect("the first pipeline binds");
    producer.set_pipeline_refused(RefusedStage::Graphics);

    let error = producer
        .draw(3, 1, 0, 0)
        .expect_err("a refused graphics PSO cannot draw");
    assert!(
        matches!(error, ProducerError::MissingPipeline { stage: "graphics" }),
        "c42failsafe verdict: refused draw class was {error:?}, expected missing-pipeline"
    );
    let after = draws_refused_count();
    assert_eq!(
        after - before,
        1,
        "c42failsafe verdict: draws_refused must move by exactly one"
    );
    let submission = producer.flush().expect("the list flushes");
    assert!(
        submission
            .commands
            .iter()
            .all(|command| !is_draw_command(command)),
        "c42failsafe verdict: a refused graphics PSO encoded a draw: {:?}",
        submission.commands
    );
    verdict(format!(
        "graphics refused: draws_refused +{}; commands={}",
        after - before,
        submission.commands.len()
    ));
}

/// Negative control: a pipeline that genuinely registered still binds and
/// encodes, and neither refusal counter moves.
#[test]
fn a_registered_pipeline_still_encodes_and_is_not_refused() {
    let (attempted, encoded, refused) = compute_dispatch_counts();
    let draws_refused = draws_refused_count();
    let mut producer = MetalProducer::new(0xC42_0003, 1).expect("a producer");

    producer
        .set_compute_threadgroup_size([4, 2, 1])
        .expect("a threadgroup size");
    producer
        .set_compute_pipeline(0xC42_3001)
        .expect("a registered pipeline binds");
    producer
        .dispatch(2, 1, 1)
        .expect("a registered compute pipeline dispatches");

    let (attempted_after, encoded_after, refused_after) = compute_dispatch_counts();
    assert_eq!(
        (
            attempted_after - attempted,
            encoded_after - encoded,
            refused_after - refused
        ),
        (1, 1, 0),
        "c42failsafe verdict: a registered dispatch must be attempted=1 encoded=1 refused=0"
    );
    assert_eq!(
        draws_refused_count(),
        draws_refused,
        "c42failsafe verdict: a registered dispatch must not move draws_refused"
    );
    let submission = producer.flush().expect("the list flushes");
    assert!(
        submission.commands.iter().any(|command| {
            matches!(command, CommandV3::SetComputePipeline(reference) if reference.pipeline_id == 0xC42_3001)
        }),
        "c42failsafe verdict: the registered id must be the one encoded: {:?}",
        submission.commands
    );
    assert!(
        submission
            .commands
            .iter()
            .any(|command| matches!(command, CommandV3::Dispatch3d(_))),
        "c42failsafe verdict: a registered pipeline must encode its dispatch"
    );
    verdict(format!(
        "registered control: attempted +{}, encoded +{}, refused +{}, draws_refused +{}",
        attempted_after - attempted,
        encoded_after - encoded,
        refused_after - refused,
        draws_refused_count() - draws_refused
    ));
}
