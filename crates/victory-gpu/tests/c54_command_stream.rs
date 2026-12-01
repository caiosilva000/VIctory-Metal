//! Cycle 54 (C54-COMMAND-STREAM) CPU proofs: a command list longer than the
//! wire's `MAX_COMMANDS_V3` bound is streamed into several submissions instead
//! of being refused, and the split is invisible to the device.
//!
//! These are CPU proofs only: no socket, title or GPU is involved. A title boot
//! is the only thing that can show the live `capacity` refusal count fall.

use victory_gpu::native_metal::producer::{
    DepthTarget, MetalProducer, RenderTarget, ResourceId, VertexBufferView,
};
use victory_metal::wire_v3::{
    CommandV3, PrimitiveTopology, RootBufferView, SubmissionV3, MAX_COMMANDS_V3,
    OP_SET_GRAPHICS_PIPELINE, OP_SET_PRIMITIVE_TOPOLOGY, OP_SET_SCISSOR, OP_SET_VERTEX_BUFFERS,
    OP_SET_VIEWPORT,
};

fn resource(allocation_id: u64) -> ResourceId {
    ResourceId::new(allocation_id, 1).expect("a test resource identity")
}

/// A producer ready to dispatch: a compute pipeline and a threadgroup size.
fn dispatch_producer(list_id: u64) -> MetalProducer {
    let mut producer = MetalProducer::new(list_id, 1).expect("producer");
    producer.set_compute_pipeline(0x700).expect("compute pipeline");
    producer
        .set_compute_threadgroup_size([64, 1, 1])
        .expect("threadgroup size");
    producer
}

/// A producer ready to draw one pass with full fixed-function and vertex state.
fn draw_producer(list_id: u64) -> MetalProducer {
    let mut producer = MetalProducer::new(list_id, 1).expect("producer");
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

/// The dispatch group counts of every `Dispatch3d` in order.
fn dispatch_sequence(submissions: &[SubmissionV3]) -> Vec<[u32; 3]> {
    submissions
        .iter()
        .flat_map(|submission| submission.commands.iter())
        .filter_map(|command| match command {
            CommandV3::Dispatch3d(dispatch) => Some(dispatch.group_counts),
            _ => None,
        })
        .collect()
}

#[test]
fn a_long_dispatch_list_is_streamed_into_ordered_submissions() {
    const DISPATCHES: u32 = 5_000;

    let mut producer = dispatch_producer(0x54_0001);
    for index in 1..=DISPATCHES {
        producer
            .dispatch(index, 1, 1)
            .unwrap_or_else(|error| panic!("dispatch {index} was refused: {error}"));
    }

    let submissions = producer.flush_all().expect("flush_all");
    assert!(
        submissions.len() > 1,
        "a {DISPATCHES}-dispatch list must be streamed into several submissions, got {}",
        submissions.len()
    );

    // Every submission is wire-valid and within the frozen bound.
    for (index, submission) in submissions.iter().enumerate() {
        assert!(!submission.commands.is_empty(), "submission {index} is empty");
        assert!(
            submission.commands.len() <= MAX_COMMANDS_V3,
            "submission {index} carries {} commands, over the wire bound",
            submission.commands.len()
        );
        let mut probe = submission.clone();
        probe.sequence = 1;
        MetalProducer::encode(&probe)
            .unwrap_or_else(|error| panic!("submission {index} does not encode: {error}"));
    }

    // The work is in exactly the recorded order: dispatch i carries x = i.
    let expected: Vec<[u32; 3]> = (1..=DISPATCHES).map(|index| [index, 1, 1]).collect();
    assert_eq!(
        dispatch_sequence(&submissions),
        expected,
        "the streamed dispatch order differs from the recorded order"
    );

    // The carried compute pipeline is at the head of every continuation: before
    // its first dispatch.
    for (index, submission) in submissions.iter().enumerate() {
        let Some(first_dispatch) = submission
            .commands
            .iter()
            .position(|command| matches!(command, CommandV3::Dispatch3d(_)))
        else {
            continue;
        };
        let pipeline = submission
            .commands
            .iter()
            .position(|command| matches!(command, CommandV3::SetComputePipeline(_)));
        let pipeline = pipeline.unwrap_or_else(|| {
            panic!("submission {index} dispatches without re-emitting SetComputePipeline")
        });
        assert!(
            pipeline < first_dispatch,
            "submission {index} re-emits the compute pipeline after its first dispatch"
        );
    }
}

#[test]
fn carried_compute_bindings_appear_in_every_continuation() {
    const DISPATCHES: u32 = 3_000;

    let mut producer = dispatch_producer(0x54_0002);
    producer
        .set_compute_root_buffer_view(RootBufferView {
            slot: 0,
            allocation_id: 0x4000,
            generation: 1,
            offset: 0,
            length: 256,
        })
        .expect("compute root view");
    for _ in 0..DISPATCHES {
        producer.dispatch(1, 1, 1).expect("dispatch");
    }

    let submissions = producer.flush_all().expect("flush_all");
    assert!(submissions.len() > 1, "the list must be streamed");

    for (index, submission) in submissions.iter().enumerate() {
        let Some(first_dispatch) = submission
            .commands
            .iter()
            .position(|command| matches!(command, CommandV3::Dispatch3d(_)))
        else {
            panic!("submission {index} carries no dispatch");
        };
        let view = submission
            .commands
            .iter()
            .position(|command| matches!(command, CommandV3::SetRootBufferView(_)));
        let view = view.unwrap_or_else(|| {
            panic!("submission {index} dispatches without re-emitting its root view")
        });
        assert!(
            view < first_dispatch,
            "submission {index} re-emits its root view after the first dispatch"
        );
    }
}

#[test]
fn a_draw_list_splits_at_pass_boundaries_and_preserves_the_pass() {
    const DRAWS: u32 = 5_000;

    let mut producer = draw_producer(0x54_0003);
    for _ in 0..DRAWS {
        producer.draw(3, 1, 0, 0).expect("draw");
    }

    let submissions = producer.flush_all().expect("flush_all");
    assert!(
        submissions.len() > 1,
        "a {DRAWS}-draw list must be streamed into several submissions, got {}",
        submissions.len()
    );

    let mut total_draws = 0usize;
    for (index, submission) in submissions.iter().enumerate() {
        assert!(
            submission.commands.len() <= MAX_COMMANDS_V3,
            "submission {index} carries {} commands, over the wire bound",
            submission.commands.len()
        );
        let mut probe = submission.clone();
        probe.sequence = 1;
        MetalProducer::encode(&probe)
            .unwrap_or_else(|error| panic!("submission {index} does not encode: {error}"));

        let begins: Vec<&victory_metal::wire_v3::BeginRenderPass> = submission
            .commands
            .iter()
            .filter_map(|command| match command {
                CommandV3::BeginRenderPass(pass) => Some(pass),
                _ => None,
            })
            .collect();
        let ends = submission
            .commands
            .iter()
            .filter(|command| matches!(command, CommandV3::EndRenderPass))
            .count();
        assert_eq!(
            begins.len(),
            ends,
            "submission {index} has unbalanced pass delimiters: {:?}",
            submission
                .commands
                .iter()
                .map(CommandV3::opcode)
                .collect::<Vec<_>>()
        );
        assert!(
            begins.len() <= 1,
            "submission {index} opens more than one pass: the split is at a pass boundary"
        );

        let draws = submission
            .commands
            .iter()
            .filter(|command| matches!(command, CommandV3::DrawInstanced(_)))
            .count();
        total_draws += draws;
        if draws == 0 {
            continue;
        }

        // A split closes and reopens the pass; the continuation re-emits the
        // state the sealed submission had already emitted.
        let first_draw = submission
            .commands
            .iter()
            .position(|command| matches!(command, CommandV3::DrawInstanced(_)))
            .expect("the draw is present");
        for required in [
            OP_SET_GRAPHICS_PIPELINE,
            OP_SET_VERTEX_BUFFERS,
            OP_SET_VIEWPORT,
            OP_SET_SCISSOR,
            OP_SET_PRIMITIVE_TOPOLOGY,
        ] {
            let position = submission
                .commands
                .iter()
                .position(|command| command.opcode() == required)
                .unwrap_or_else(|| {
                    panic!("submission {index} is missing carried state opcode {required}")
                });
            assert!(
                position < first_draw,
                "submission {index} emits state {required} after its first draw"
            );
        }

        // The first pass of the whole list clears; every continuation loads the
        // contents the sealed submission stored, never clears them again.
        let begin = begins[0];
        let clear = begin
            .colors
            .iter()
            .any(|color| color.load == victory_metal::wire_v3::LoadOp::Clear);
        if index == 0 {
            assert!(clear, "the first pass must clear its target");
        } else {
            assert!(
                !clear,
                "submission {index} must reopen the pass with LoadOp::Load"
            );
            assert!(
                begin.colors.iter().all(|color| color.load
                    == victory_metal::wire_v3::LoadOp::Load),
                "a continuation must load every colour attachment"
            );
            if let Some(depth) = begin.depth_stencil {
                assert_eq!(
                    depth.depth_load,
                    victory_metal::wire_v3::LoadOp::Load,
                    "a continuation must load the depth attachment it stored"
                );
                assert_eq!(
                    depth.stencil_load,
                    victory_metal::wire_v3::LoadOp::Load,
                    "a continuation must load the stencil attachment it stored"
                );
            }
        }
    }
    assert_eq!(total_draws, DRAWS as usize, "no draw is lost or duplicated");
}
