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
        view_format: 0,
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
        view_format: 0,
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

// ------------------------------------------------- declaration identities
//
// A plan entry names the declaration the translated root signature makes, not
// the title's descriptor placement: a root view and a descriptor table are
// declared at the title's root-parameter index, and the stage's one constants
// block is declared at `(USER_DATA_SPACE, 0)` with the title slot's dword
// offset. The host resolves a plan entry by exactly that
// `(space, register, kind)` identity, so these proofs drive the host's own
// `RootParameterMap` / `PipelineAbi` with the guest plan.

/// A graphics plan with one entry of every kind the wire carries: constants at
/// title slot 0, a root view at 1, a table at 2 and a sampler table at 3.
///
/// The tables' wire base registers (`5` and `6`) deliberately differ from
/// their title slots, so a plan that recorded the descriptor placement instead
/// of the declaration is visible.
#[cfg(target_os = "macos")]
fn mixed_graphics_plan() -> Vec<bindings::RootArgument> {
    use victory_metal::wire::BufferBinding;
    use victory_metal::wire_v3::{
        DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, RootBufferView,
    };

    let mut producer = MetalProducer::new(41, 1).expect("a list generation");
    producer.declare_root_constant_layout(
        RootSignatureStage::Graphics,
        &[ConstantsSlot::new(0, 0, 4)],
    );
    producer
        .set_graphics_root_constants(0, &[1, 2, 3, 4], 0)
        .expect("title slot 0 is a constants block");
    producer
        .set_graphics_root_buffer_view(RootBufferView {
            slot: 1,
            allocation_id: 0x30_0000,
            generation: 1,
            offset: 0,
            length: 64,
        })
        .expect("title slot 1 is a root view");
    producer
        .set_graphics_descriptor_table(DescriptorTableV3 {
            set: 2,
            base_register: 5,
            kind: DescriptorKind::Cbv,
            bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: 0x40_0000,
                generation: 1,
                offset: 0,
                length: 256,
            })],
        })
        .expect("title slot 2 is a table");
    producer
        .set_graphics_descriptor_table(DescriptorTableV3 {
            set: 3,
            base_register: 6,
            kind: DescriptorKind::Sampler,
            bindings: vec![DescriptorTableEntryV3::Texture(0x2100)],
        })
        .expect("title slot 3 is a sampler table");
    producer.plan_for_submission()
}

/// A root signature serialized in the versioned (`RTS0`) shape the translator
/// writes, declaring one parameter of each kind at the documented identity:
/// constants at `(USER_DATA_SPACE, 0)`, a root CBV at `(ROOT_CBV_SPACE, 1)`,
/// a CBV/SRV/UAV table at `(ROOT_CBV_SPACE, 2)` and a sampler table at
/// `(SAMPLER_SPACE, 3)`.
///
/// `victory_shader::emit` never declares a table (a translated shader indexes
/// the heaps directly), so this is the only way to put a table declaration in
/// front of the host's parser. The parser is the host's own
/// `RootParameterMap::from_versioned_blob`, and a table's declared register is
/// its first range's.
#[cfg(target_os = "macos")]
fn declared_signature_blob() -> Vec<u8> {
    use victory_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE};

    const HEADER_BYTES: usize = 24;
    const PARAMETER_BYTES: usize = 12;
    const RECORD_BYTES: usize = 12;
    const TABLE_HEADER_BYTES: usize = 8;
    const RANGE_BYTES: usize = 24;

    let array = HEADER_BYTES;
    let constants = array + 4 * PARAMETER_BYTES;
    let cbv = constants + RECORD_BYTES;
    let table = cbv + RECORD_BYTES;
    let sampler_table = table + TABLE_HEADER_BYTES + RANGE_BYTES;
    let mut blob = vec![0u8; sampler_table + TABLE_HEADER_BYTES + RANGE_BYTES];
    let mut put = |at: usize, value: u32| {
        blob[at..at + 4].copy_from_slice(&value.to_le_bytes());
    };

    put(0, 2); // D3D_ROOT_SIGNATURE_VERSION_1_1
    put(4, 4); // parameters
    put(8, array as u32); // parameter array offset (bytes)

    // Parameter array: (type, visibility, record offset in bytes).
    for (index, (parameter_type, record)) in [
        (1u32, constants),
        (2, cbv), // D3D12_ROOT_PARAMETER_TYPE_CBV
        (0, table),
        (0, sampler_table),
    ]
    .into_iter()
    .enumerate()
    {
        let at = array + index * PARAMETER_BYTES;
        put(at, parameter_type);
        put(at + 8, record as u32);
    }

    // Root constants at (USER_DATA_SPACE, register 0), four dwords.
    put(constants, 0);
    put(constants + 4, USER_DATA_SPACE);
    put(constants + 8, 4);

    // A root CBV at (ROOT_CBV_SPACE, register 1).
    put(cbv, 1);
    put(cbv + 4, ROOT_CBV_SPACE);

    // A table whose first (only) range is SRV(t2) in ROOT_CBV_SPACE.
    put(table, 1);
    put(table + 4, (table + TABLE_HEADER_BYTES) as u32);
    let range = table + TABLE_HEADER_BYTES;
    put(range, 0); // D3D12_DESCRIPTOR_RANGE_TYPE_SRV
    put(range + 4, 4);
    put(range + 8, 2); // register = the title root-parameter index
    put(range + 12, ROOT_CBV_SPACE);
    put(range + 20, u32::MAX); // append

    // A table whose first (only) range is a sampler at SAMPLER_SPACE.
    put(sampler_table, 1);
    put(sampler_table + 4, (sampler_table + TABLE_HEADER_BYTES) as u32);
    let range = sampler_table + TABLE_HEADER_BYTES;
    put(range, 3); // D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER
    put(range + 4, 2);
    put(range + 8, 3);
    put(range + 12, SAMPLER_SPACE);
    put(range + 20, u32::MAX);

    blob
}

/// Every kind now records the declaration identity: the title's
/// root-parameter index as the register, the kind's translated space, and the
/// constants block at `(USER_DATA_SPACE, 0)` with its packed dword extents.
#[cfg(target_os = "macos")]
#[test]
fn a_mixed_plan_names_every_argument_by_its_declared_identity() {
    use victory_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE};

    let plan = mixed_graphics_plan();
    assert_eq!(plan.len(), 4, "one entry per title root parameter");
    let entry = |root_parameter: u16| {
        plan.iter()
            .find(|argument| argument.root_parameter == root_parameter)
            .copied()
            .unwrap_or_else(|| panic!("title slot {root_parameter} has no plan entry"))
    };

    let constants = entry(0);
    assert_eq!(
        (constants.space, constants.register),
        (USER_DATA_SPACE as u16, 0),
        "the one translated constants block is (space 0, register 0)"
    );
    assert_eq!(constants.kind, bindings::RootArgumentKind::Constants);
    assert_eq!((constants.offset, constants.size), (0, 16), "four dwords at 0");

    let view = entry(1);
    assert_eq!(
        (view.space, view.register),
        (ROOT_CBV_SPACE as u16, 1),
        "a root view is declared at the title root-parameter index"
    );
    assert_eq!(view.kind, bindings::RootArgumentKind::RootView);
    assert_eq!(view.size, 64, "the view's range length is unchanged");

    let table = entry(2);
    assert_eq!(
        (table.space, table.register),
        (ROOT_CBV_SPACE as u16, 2),
        "the declaration is the title index, not the wire base register 5"
    );
    assert_eq!(table.kind, bindings::RootArgumentKind::DescriptorTable);
    assert_eq!(table.size, 1, "entries are unchanged");

    let sampler = entry(3);
    assert_eq!(
        (sampler.space, sampler.register),
        (SAMPLER_SPACE as u16, 3),
        "the sampler table's declaration is the title index, not the wire base register 6"
    );
    assert_eq!(sampler.kind, bindings::RootArgumentKind::SamplerTable);
    assert_eq!(sampler.size, 1);
}

/// Every mixed-plan entry resolves through the host's root-parameter map at
/// exactly its declared `(space, register, kind)`, and each resolution lands on
/// the declaration of its own kind.
#[cfg(target_os = "macos")]
#[test]
fn every_mixed_plan_entry_resolves_at_its_declared_identity() {
    use victory_metal::macos::bindings::{
        DescriptorTableKind, RootParameterKind, RootParameterMap,
    };
    use victory_metal::macos::device::PipelineAbi;
    use victory_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE};

    let map = RootParameterMap::from_versioned_blob(&declared_signature_blob())
        .expect("the declared root signature parses");
    let abi = PipelineAbi {
        root_parameters: Some(map),
        ..PipelineAbi::default()
    };

    for argument in &mixed_graphics_plan() {
        // The executor resolves every descriptor-table set through the table
        // arm, sampler tables included.
        let kind = match argument.kind {
            bindings::RootArgumentKind::Constants => PlanArgumentKind::Constants,
            bindings::RootArgumentKind::RootView => PlanArgumentKind::RootView,
            bindings::RootArgumentKind::DescriptorTable
            | bindings::RootArgumentKind::SamplerTable => PlanArgumentKind::DescriptorTable,
        };
        assert!(
            abi.root_parameter_for_argument(argument.space, argument.register, kind)
                .is_some(),
            "title slot {} names (space {}, register {}) but the signature does not declare it",
            argument.root_parameter,
            argument.space,
            argument.register
        );
    }

    let constants = abi
        .root_parameter_for_argument(USER_DATA_SPACE as u16, 0, PlanArgumentKind::Constants)
        .expect("the constants block is declared at (space 0, register 0)");
    assert_eq!(constants.kind(), RootParameterKind::Constants);
    assert_eq!(constants.size(), 16, "the four-dword packed block");

    let table = abi
        .root_parameter_for_argument(ROOT_CBV_SPACE as u16, 2, PlanArgumentKind::DescriptorTable)
        .expect("the table is declared at (space 1, register 2)");
    assert_eq!(
        table.kind(),
        RootParameterKind::DescriptorTable(DescriptorTableKind::ShaderResourceView)
    );

    let sampler = abi
        .root_parameter_for_argument(SAMPLER_SPACE as u16, 3, PlanArgumentKind::DescriptorTable)
        .expect("the sampler table is declared at (space 0, register 3)");
    assert_eq!(
        sampler.kind(),
        RootParameterKind::DescriptorTable(DescriptorTableKind::Sampler)
    );
}

/// The translator's own serialized signature declares the constants block and
/// a root view at the identities the plan records, so a plan entry built from
/// a real translated stage resolves instead of being refused.
#[cfg(target_os = "macos")]
#[test]
fn the_translated_signature_declares_the_plan_identities() {
    use victory_metal::macos::bindings::{RootParameterKind, RootParameterMap};
    use victory_metal::macos::device::PipelineAbi;
    use victory_shader::emit::{translated_root_signature, HostShader, UserData};
    use victory_shader::emit::ROOT_CBV_SPACE;
    use victory_shader::{HwStage, RootType};

    // Title slot 0 is four constant dwords; title slot 1 is a root CBV.
    let host = HostShader {
        stage: HwStage::Vs,
        dxil: Vec::new(),
        user_data: (0..4)
            .map(|dword| UserData {
                index: dword,
                slot: 0,
                root: RootType::Constants,
                dword,
            })
            .collect(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: vec![1],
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
    let blob = signature
        .to_versioned_blob()
        .expect("the translated signature serializes");
    let map = RootParameterMap::from_versioned_blob(&blob).expect("the host parses it");
    let abi = PipelineAbi {
        root_parameters: Some(map),
        ..PipelineAbi::default()
    };

    let constants = abi
        .root_parameter_for_argument(USER_DATA_SPACE as u16, 0, PlanArgumentKind::Constants)
        .expect("the translated signature declares one constants block at (space 0, register 0)");
    assert_eq!(constants.kind(), RootParameterKind::Constants);
    assert_eq!(constants.size(), 16, "four dwords");

    let view = abi
        .root_parameter_for_argument(ROOT_CBV_SPACE as u16, 1, PlanArgumentKind::RootView)
        .expect("a translated root view's register is the title root-parameter index");
    assert_eq!(view.kind(), RootParameterKind::ConstantBufferView);
}

/// A plan entry at an identity the signature does not declare is still
/// unresolvable, so the naming change is not a refusal removal.
#[cfg(target_os = "macos")]
#[test]
fn a_plan_entry_at_an_undeclared_identity_is_still_refused() {
    use victory_metal::macos::bindings::RootParameterMap;
    use victory_metal::macos::device::PipelineAbi;
    use victory_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE};

    let map = RootParameterMap::from_versioned_blob(&declared_signature_blob())
        .expect("the declared root signature parses");
    let abi = PipelineAbi {
        root_parameters: Some(map),
        ..PipelineAbi::default()
    };

    // The title slot 2 table's wire base register is 5. A plan that kept that
    // descriptor placement finds no declared table, which the host counts and
    // refuses by name:
    // "descriptor table set names a table the bound pipeline does not declare"
    // (a signature that declares no table at all) or
    // "a wire root argument names a translated parameter the root signature
    // does not declare" (one that declares another table).
    assert!(
        abi.root_parameter_for_argument(
            ROOT_CBV_SPACE as u16,
            5,
            PlanArgumentKind::DescriptorTable
        )
        .is_none(),
        "a table keyed by its wire base register must stay unresolvable"
    );

    // A genuinely undeclared identity is refused, and the guest encoder keeps
    // its own exact reason for an argument the translated signature cannot
    // have.
    let entry = bindings::RootArgument::descriptor_table(
        2,
        ROOT_CBV_SPACE as u16,
        0,
        bindings::RootArgumentKind::SamplerTable,
        1,
    );
    let error = bindings::encode_root_arguments(&[entry])
        .expect_err("a sampler table outside the sampler space is not translatable");
    assert_eq!(
        error.to_string(),
        format!(
            "a sampler table is in space {ROOT_CBV_SPACE}, not the sampler space {SAMPLER_SPACE}"
        )
    );
}
