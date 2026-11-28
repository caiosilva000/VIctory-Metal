//! ADR-057 guest proofs: every submission carries a `VRAB` root-argument plan,
//! including one that writes no root constant, and the encoded plan round-trips
//! through the host decoder.
//!
//! These are CPU proofs; the queue is driven through a recording [`V3Sink`], so
//! no socket, title or GPU is involved.

use victory_gpu::native_metal::bindings;
use victory_gpu::native_metal::producer::{MetalProducer, RootSignatureStage};
use victory_gpu::native_metal::queue::{NativeQueue, NativeQueueError, V3Sink};
use victory_metal::root_arguments::{decode_root_plan, PlanArgumentKind};
use victory_metal::wire::ReplyStatus;
use victory_shader::emit::USER_DATA_SPACE;

/// A sink that records the frame and the plan section it was handed.
#[derive(Debug, Default)]
struct RecordingSink {
    frames: Vec<Vec<u8>>,
    plans: Vec<Option<Vec<u8>>>,
}

impl V3Sink for RecordingSink {
    fn send(&mut self, bytes: &[u8]) -> Result<ReplyStatus, NativeQueueError> {
        self.frames.push(bytes.to_vec());
        self.plans.push(None);
        Ok(ReplyStatus::Ok)
    }

    fn send_with_plan(
        &mut self,
        bytes: &[u8],
        plan: Option<&[u8]>,
    ) -> Result<ReplyStatus, NativeQueueError> {
        self.frames.push(bytes.to_vec());
        self.plans.push(plan.map(<[u8]>::to_vec));
        Ok(ReplyStatus::Ok)
    }
}

/// One compute submission that dispatches but never calls
/// `SetComputeRoot32BitConstants`.
fn dispatch_without_root_constants(list_id: u64) -> MetalProducer {
    let mut producer = MetalProducer::new(list_id, 1).expect("a list generation");
    // The selected pipeline declares a four-dword constants block. No
    // `Set*Root32BitConstants` follows, so the plan can only be non-empty if
    // the declaration itself is carried.
    producer.declare_root_constant_block(
        RootSignatureStage::Compute,
        0,
        USER_DATA_SPACE as u16,
        4,
    );
    producer
        .set_compute_pipeline(0x700)
        .expect("compute pipeline");
    producer
        .set_compute_threadgroup_size([64, 1, 1])
        .expect("threadgroup size");
    producer.dispatch(1, 1, 1).expect("dispatch");
    producer
}

/// A batch with no root-constant op still carries a non-empty plan for a
/// pipeline declaring root arguments, and the encoded plan decodes through the
/// host's `VRAB` reader.
#[test]
fn a_batch_without_root_constant_ops_still_carries_its_declared_plan() {
    let producer = dispatch_without_root_constants(11);
    let plan = producer.plan_for_submission();
    assert!(
        !plan.is_empty(),
        "the declared constants block must reach the plan"
    );
    let constants = plan
        .iter()
        .find(|argument| argument.kind == bindings::RootArgumentKind::Constants)
        .expect("the declared block is a constants entry");
    assert_eq!(constants.root_parameter, 0);
    assert_eq!(constants.space, USER_DATA_SPACE as u16);
    assert_eq!(constants.size, 16, "four dwords");

    let encoded =
        bindings::encode_root_arguments(&plan).expect("the guest plan encodes");
    let decoded = decode_root_plan(&encoded).expect("the host decoder accepts it");
    assert_eq!(decoded.len(), 1);
    assert_eq!(
        decoded.entry(0).map(|entry| entry.kind),
        Some(PlanArgumentKind::Constants)
    );
    assert_eq!(decoded.entry(0).map(|entry| entry.space), Some(USER_DATA_SPACE as u16));
}

/// The queue attaches a plan section to every frame, including an empty plan
/// (the versioned header alone) and a submission with no root-constant op.
#[test]
fn every_frame_carries_a_plan_section() {
    let producer = dispatch_without_root_constants(12);
    let plan = producer.plan_for_submission();
    let mut producer = producer;
    let submission = producer.flush().expect("the dispatch flushes");

    let mut queue = NativeQueue::new(RecordingSink::default());
    queue
        .submit_with_root_arguments(std::slice::from_ref(&submission), &[plan.as_slice()])
        .expect("the declared plan carries");
    let planned = queue.sink().plans[0]
        .as_ref()
        .expect("a plan section rode with the frame");
    assert!(!planned.is_empty(), "the declared plan is not the header alone");
    let decoded = decode_root_plan(planned).expect("the host decoder accepts the plan");
    assert_eq!(decoded.entry(0).map(|entry| entry.kind), Some(PlanArgumentKind::Constants));

    // A submission that passes no plan at all still carries the versioned
    // header, which the host decodes as "plan present, no entries".
    queue
        .submit_with_root_arguments(std::slice::from_ref(&submission), &[&[]])
        .expect("an empty plan carries");
    let empty = queue.sink().plans[1]
        .as_ref()
        .expect("the empty plan section is carried");
    assert_eq!(empty.len(), 7, "the empty plan is the seven-byte header");
    assert!(
        decode_root_plan(empty)
            .expect("the empty plan decodes")
            .is_empty()
    );

    // Both frames are still canonical v3 submissions; the plan never enters
    // the frame bytes.
    for frame in &queue.sink().frames {
        let decoded = victory_metal::wire_v3::decode_submission_v3(frame)
            .expect("the frame is still a v3 submission");
        assert_eq!(decoded.commands.len(), submission.commands.len());
    }
}

/// ADR-060: a graphics `SetGraphicsRoot32BitConstants` recorded before a draw
/// is forwarded as a `SetRootConstants` command at that draw instead of being
/// dropped, and the emitted bytes are exactly the title's.
///
/// This is the producer half of the guest audit. The D3D12 vtable
/// (`list::graphics_constant(s)`) calls this method directly and the native
/// telemetry counter next to it; a draw that encodes with no such command means
/// the title never made the call, not that the producer discarded it.
#[test]
fn a_graphics_root_constant_reaches_the_encoded_draw() {
    use victory_gpu::native_metal::producer::{RenderTarget, ResourceId};
    use victory_metal::wire_v3::{
        CommandV3, LoadOp, PrimitiveTopology, StoreOp,
    };

    let mut producer = MetalProducer::new(21, 1).expect("a list generation");
    let target = RenderTarget {
        resource: ResourceId::new(0x1000, 1).expect("target identity"),
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: [0.0; 4],
    };
    producer
        .set_render_targets(&[target], None)
        .expect("render target");
    producer
        .set_viewport(0.0, 0.0, 64.0, 64.0, 0.0, 1.0)
        .expect("viewport");
    producer.set_scissor_edges(0, 0, 64, 64).expect("scissor");
    producer
        .set_topology(PrimitiveTopology::TriangleList)
        .expect("topology");
    producer
        .declare_root_constant_block(
            RootSignatureStage::Graphics,
            0,
            USER_DATA_SPACE as u16,
            4,
        );
    producer.set_pipeline(0x800).expect("graphics pipeline");
    producer
        .set_graphics_root_constants(0, &[9, 8, 7, 6], 0)
        .expect("root constants recorded");
    producer.draw(3, 1, 0, 0).expect("draw records");

    let emitted = producer
        .commands()
        .iter()
        .find_map(|command| match command {
            CommandV3::SetRootConstants(constants) => Some(constants.clone()),
            _ => None,
        })
        .expect("the title's constants reach the wire at the draw");
    assert_eq!(emitted.slot, 0);
    let expected: Vec<u8> = [9u32, 8, 7, 6]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert_eq!(emitted.bytes, expected);

    // The plan names the same translated identity, so the host can resolve the
    // wire slot through the title's root-argument plan as well.
    let plan = producer.plan_for_submission();
    assert!(
        plan.iter().any(|argument| argument.kind
            == bindings::RootArgumentKind::Constants
            && argument.root_parameter == 0),
        "the recorded constants are in the plan"
    );
}

// ------------------------------------------------------------ packing proofs

use bindings::ConstantsSlot;

/// Two title root-constant slots pack into the one translated
/// `USER_DATA_SPACE` block at their declared dwords, a later slot never
/// clobbers an earlier one, and a partial `dest` update changes only its own
/// words.
#[test]
fn multi_slot_constants_pack_at_the_declared_user_data_dwords() {
    use victory_gpu::native_metal::producer::{RenderTarget, ResourceId};
    use victory_metal::wire_v3::{CommandV3, LoadOp, PrimitiveTopology, StoreOp};

    let mut producer = MetalProducer::new(31, 1).expect("a list generation");
    let target = RenderTarget {
        resource: ResourceId::new(0x1001, 1).expect("target identity"),
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: [0.0; 4],
    };
    producer
        .set_render_targets(&[target], None)
        .expect("render target");
    producer
        .set_viewport(0.0, 0.0, 64.0, 64.0, 0.0, 1.0)
        .expect("viewport");
    producer.set_scissor_edges(0, 0, 64, 64).expect("scissor");
    producer
        .set_topology(PrimitiveTopology::TriangleList)
        .expect("topology");
    // The console layout: slot 0 fills user-data dwords 0..4, slot 1 dwords
    // 4..6.
    producer.declare_root_constant_layout(
        RootSignatureStage::Graphics,
        &[ConstantsSlot::new(0, 0, 4), ConstantsSlot::new(1, 4, 2)],
    );
    producer.set_pipeline(0x801).expect("graphics pipeline");
    producer
        .set_graphics_root_constants(0, &[0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444], 0)
        .expect("slot 0");
    producer
        .set_graphics_root_constants(1, &[0xaaaa_aaaa, 0xbbbb_bbbb], 0)
        .expect("slot 1");
    // A partial update at dword 2 of slot 0 must keep dwords 0, 1 and 3.
    producer
        .set_graphics_root_constants(0, &[0x9999_9999], 2)
        .expect("partial slot 0");
    producer.draw(3, 1, 0, 0).expect("draw");

    let emitted: Vec<_> = producer
        .commands()
        .iter()
        .filter_map(|command| match command {
            CommandV3::SetRootConstants(constants) => Some(constants.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        emitted.len(),
        1,
        "the submission carries the packed block once, not one command per slot"
    );
    assert_eq!(emitted[0].slot, 0, "keyed by the lowest title slot");
    let expected: Vec<u8> = [
        0x1111_1111u32,
        0x2222_2222,
        0x9999_9999,
        0x4444_4444,
        0xaaaa_aaaa,
        0xbbbb_bbbb,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    assert_eq!(emitted[0].bytes, expected);

    let plan = producer.plan_for_submission();
    let constants: Vec<_> = plan
        .iter()
        .filter(|argument| argument.kind == bindings::RootArgumentKind::Constants)
        .collect();
    assert_eq!(constants.len(), 2, "one entry per title slot set");
    for (argument, slot) in constants.iter().zip([0u16, 1]) {
        assert_eq!(argument.root_parameter, slot);
        assert_eq!(argument.space, USER_DATA_SPACE as u16);
        assert_eq!(argument.register, 0);
        assert_eq!(argument.offset, 0, "the whole block starts at dword 0");
        assert_eq!(argument.size, 24, "six dwords");
    }
}

/// A compute dispatch carries the same packed block before the dispatch.
#[test]
fn compute_constants_pack_before_the_dispatch() {
    use victory_metal::wire_v3::CommandV3;

    let mut producer = MetalProducer::new(32, 1).expect("a list generation");
    producer.declare_root_constant_layout(
        RootSignatureStage::Compute,
        &[ConstantsSlot::new(0, 0, 4), ConstantsSlot::new(1, 4, 2)],
    );
    producer.set_compute_pipeline(0x701).expect("compute pipeline");
    producer
        .set_compute_threadgroup_size([8, 8, 1])
        .expect("threadgroup");
    producer
        .set_compute_root_constants(0, &[1, 2, 3, 4], 0)
        .expect("slot 0");
    producer
        .set_compute_root_constants(1, &[5, 6], 0)
        .expect("slot 1");
    producer.dispatch(1, 1, 1).expect("dispatch");

    let constants_at = producer
        .commands()
        .iter()
        .position(|command| matches!(command, CommandV3::SetRootConstants(_)))
        .expect("the dispatch preamble carries the constants");
    let dispatch_at = producer
        .commands()
        .iter()
        .position(|command| matches!(command, CommandV3::Dispatch3d(_)))
        .expect("the dispatch is recorded");
    assert!(
        constants_at < dispatch_at,
        "constants precede the work that reads them"
    );
    let CommandV3::SetRootConstants(constants) = &producer.commands()[constants_at] else {
        unreachable!();
    };
    let expected: Vec<u8> = [1u32, 2, 3, 4, 5, 6]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert_eq!(constants.bytes, expected);
}

/// The plan's constants entry names the one translated constants parameter a
/// `victory_shader::emit` root signature declares at `b0`/space 0, and its
/// size covers exactly the block the translated shader reads.
#[test]
fn the_plan_entry_resolves_against_a_translated_root_signature() {
    use victory_shader::emit::{ParameterKind, translated_root_signature};
    use victory_shader::{HwStage, RootType};

    let host = victory_shader::emit::HostShader {
        stage: HwStage::Vs,
        dxil: Vec::new(),
        user_data: vec![
            victory_shader::emit::UserData {
                index: 0,
                slot: 0,
                root: RootType::Constants,
                dword: 0,
            },
            victory_shader::emit::UserData {
                index: 1,
                slot: 0,
                root: RootType::Constants,
                dword: 1,
            },
            victory_shader::emit::UserData {
                index: 2,
                slot: 0,
                root: RootType::Constants,
                dword: 2,
            },
            victory_shader::emit::UserData {
                index: 3,
                slot: 0,
                root: RootType::Constants,
                dword: 3,
            },
            victory_shader::emit::UserData {
                index: 4,
                slot: 1,
                root: RootType::Constants,
                dword: 0,
            },
            victory_shader::emit::UserData {
                index: 5,
                slot: 1,
                root: RootType::Constants,
                dword: 1,
            },
            victory_shader::emit::UserData {
                index: 6,
                slot: 1,
                root: RootType::Constants,
                dword: 2,
            },
            victory_shader::emit::UserData {
                index: 7,
                slot: 1,
                root: RootType::Constants,
                dword: 3,
            },
        ],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_srv_bytes: Vec::new(),
        memory: false,
        memory_writes: false,
        view_addresses: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
    };
    let signature = translated_root_signature(&host).expect("the translated signature");
    let constants: Vec<_> = signature
        .parameters()
        .iter()
        .filter(|parameter| parameter.kind == ParameterKind::Constants { values: 8 })
        .collect();
    assert_eq!(
        constants.len(),
        1,
        "the stage declares exactly one constants parameter"
    );
    assert_eq!(constants[0].register, 0);
    assert_eq!(constants[0].space, USER_DATA_SPACE);

    let mut producer = MetalProducer::new(33, 1).expect("a list generation");
    producer.declare_root_constant_layout(
        RootSignatureStage::Graphics,
        &[ConstantsSlot::new(0, 0, 4), ConstantsSlot::new(1, 4, 4)],
    );
    producer
        .set_graphics_root_constants(0, &[0x11, 0x22, 0x33, 0x44], 0)
        .expect("slot 0");
    producer
        .set_graphics_root_constants(1, &[0xaa, 0xbb, 0xcc, 0xdd], 0)
        .expect("slot 1");
    let plan = producer.plan_for_submission();
    let entry = plan
        .iter()
        .find(|argument| {
            argument.kind == bindings::RootArgumentKind::Constants
                && argument.root_parameter == 1
        })
        .expect("slot 1 has a plan entry");
    let translated = &constants[0];
    assert_eq!(
        (entry.space, entry.register),
        (translated.space as u16, translated.register as u16)
    );
    let ParameterKind::Constants { values } = &translated.kind else {
        unreachable!("selected as a constants parameter");
    };
    assert_eq!(
        entry.size,
        values * 4,
        "the entry's bytes are exactly the translated parameter's block"
    );
    assert_eq!(entry.offset, 0);
}

/// A write past the declared dwords of a title slot is still refused by name.
#[test]
fn a_write_past_the_declared_slot_block_is_refused_by_name() {
    let mut producer = MetalProducer::new(34, 1).expect("a list generation");
    producer.declare_root_constant_layout(
        RootSignatureStage::Graphics,
        &[ConstantsSlot::new(1, 4, 2)],
    );
    let error = producer
        .set_graphics_root_constants(1, &[1], 2)
        .expect_err("dword 2 is past the declared two");
    assert_eq!(
        error.operation(),
        Some("Set*Root32BitConstants: the write is past the declared root-constant block")
    );
}
