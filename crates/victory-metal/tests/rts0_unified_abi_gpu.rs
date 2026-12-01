//! Synthetic DXIL proof of stage-local RTS0, root views and resource heap slices.
//! The hardware harness wraps this binary in the exclusive GPU lock.
#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::compiler_pool::{CompileJob, CompiledShader, CompilerPool, PoolConfig};
use victory_metal::macos::bindings::{
    ReflectedStage, RootParameterKind, RootParameterMap, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{
    FunctionRole, PipelineStage, PipelineState, StageLibrary, TextureDesc, TextureDimension,
    TextureFormat, TextureUsage,
};
use victory_metal::macos::vertex_layout::{VertexAttribute, VertexFormat, VertexLayout};
use victory_metal::root_arguments::{PlanArgumentKind, RootParameterPlan, RootPlanEntry};
use victory_metal::wire::{BufferBinding, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology, RootBufferView,
    RootConstantsV3, ScissorRect, StoreOp, SubmissionV3, TRANSLATED_HEAP_SET,
    TRANSLATED_VERTEX_SLOT_BASE, TRANSLATED_VERTEX_SLOTS, UserDataStage, VertexBuffer,
    VertexBufferSet, Viewport, translated_heap_index, translated_heap_register,
};

const VERTEX: &str = r#"
cbuffer User : register(b0) { float4 transform; }

[RootSignature("RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT | CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), "
               "RootConstants(num32BitConstants=4, b0, visibility=SHADER_VISIBILITY_VERTEX)")]
float4 main(float2 pos : POSITION) : SV_Position {
    Texture2D<float4> tex = ResourceDescriptorHeap[HEAP_INDEX];
    ByteAddressBuffer data = ResourceDescriptorHeap[HEAP_INDEX + 2];
    uint len;
    data.GetDimensions(len);
    float ready = len == 16 ? asfloat(data.Load(0)) : 0;
    return float4(pos * transform.xy * tex.Load(int3(0, 0, 0)).r * ready + transform.zw, 0, 1);
}
"#;

const FRAGMENT: &str = r#"
cbuffer View : register(b1, space1) { float4 view; }
cbuffer User : register(b0) { uint index; float3 tint; }
SamplerState pointSampler : register(s0, space3);

[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), "
               "CBV(b1, space=1, visibility=SHADER_VISIBILITY_PIXEL), "
               "RootConstants(num32BitConstants=4, b0, visibility=SHADER_VISIBILITY_PIXEL), "
               "StaticSampler(s0, space=3, filter=FILTER_MIN_MAG_MIP_POINT, "
               "addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, "
               "addressW=TEXTURE_ADDRESS_CLAMP, visibility=SHADER_VISIBILITY_PIXEL)")]
float4 main() : SV_Target0 {
    Texture2D<float4> tex = ResourceDescriptorHeap[index];
    float4 pixel = tex.SampleLevel(pointSampler, float2(0.5, 0.5), 0);
    return float4(pixel.r * tint.x, view.g * tint.y, tint.z, pixel.a);
}
"#;

const EDGE: u32 = 32;
const PIPELINE: u64 = 33;
const SAMPLE: u64 = 101;
const TARGET: u64 = 102;
const VIEW: u64 = 103;
const TABLE_SLOT: u8 = 2;
const RGBA: [u8; 4] = [255, 255, 128, 255];

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("victory-c33-abi-{}", std::process::id()));
        std::fs::create_dir(&path).expect("create proof scratch directory");
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn compile_dxil(dir: &Path, dxc: &Path, compiler: &Path, profile: &str, hlsl: &str) -> Vec<u8> {
    let source = dir.join(format!("{profile}.hlsl"));
    let dxil = dir.join(format!("{profile}.dxil"));
    std::fs::write(&source, hlsl).expect("write synthetic HLSL");
    let result = Command::new(dxc)
        .arg("-T")
        .arg(profile)
        .args(["-E", "main", "-Fo"])
        .arg(&dxil)
        .arg(&source)
        .env("DXC_LIB", compiler)
        .output()
        .expect("launch the DXC helper");
    assert!(
        result.status.success(),
        "synthetic HLSL compilation failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    std::fs::read(dxil).expect("read synthetic DXIL")
}

fn convert(
    pool: &CompilerPool,
    id: u64,
    stage: u32,
    dxil: &[u8],
) -> (CompiledShader, RootSignatureLayout) {
    assert!(
        victory_shader::Container::parse(dxil)
            .unwrap()
            .part(victory_shader::FourCC(*b"RTS0"))
            .is_some(),
        "embedded RTS0"
    );
    let shader = pool
        .compile_with_reflection(&CompileJob {
            id,
            stage,
            entry: "main",
            dxil,
        })
        .expect("Metal Shader Converter compiles the embedded root signature");
    let reflection = std::str::from_utf8(&shader.reflection).expect("UTF-8 reflection");
    let layout = RootSignatureLayout::from_converter_reflection_json(reflection)
        .expect("valid converter offsets");
    (shader, layout)
}

fn attachment(handle: u64, clear_color: [f64; 4]) -> BeginRenderPass {
    BeginRenderPass {
        colors: vec![ColorAttachment {
            view_format: 0,
            allocation_id: handle,
            generation: 1,
            mip_level: 0,
            slice: 0,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear_color,
        }],
        depth_stencil: None,
    }
}

fn constants(stage: UserDataStage, words: [u32; 4]) -> CommandV3 {
    CommandV3::SetRootConstants(RootConstantsV3 {
        slot: stage as u16,
        bytes: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    })
}

#[repr(align(16384))]
struct Page([u8; 16384]);

#[test]
fn embedded_rts0_binds_distinct_stage_constants_root_view_and_fragment_texture() {
    let scratch = Scratch::new();
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("workspace root");
    let worker = std::env::var_os("VICTORY_IRCONVERTER_WORKER")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace.join("target/x86_64-apple-darwin/debug/victory-irconverter"));
    assert!(
        worker.is_file(),
        "build the x86_64 victory-irconverter worker"
    );
    let library = std::env::var_os("VICTORY_METAL_IRCONVERTER").map(PathBuf::from)
        .or_else(|| std::env::var_os("D3DMETAL_RES").map(|dir| PathBuf::from(dir).join("libmetalirconverter.dylib")))
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").expect("home")).join(
            "Library/Caches/victory-macos/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
        ));
    assert!(library.is_file(), "set VICTORY_METAL_IRCONVERTER");
    let compiler = std::env::var_os("DXC_LIB")
        .map(PathBuf::from)
        .unwrap_or_else(|| library.with_file_name("libdxcompiler.dylib"));
    let helper = std::env::var_os("VICTORY_HELPER_DXC")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let helper = scratch.0.join("dxc-helper");
            let status = Command::new(workspace.join("tools/macos/dxc-d3dmetal.sh"))
                .arg(&helper)
                .status()
                .expect("build DXC helper");
            assert!(status.success());
            helper
        });
    let heap_index = translated_heap_index(TABLE_SLOT, false);
    let vertex = VERTEX.replace("HEAP_INDEX", &heap_index.to_string());
    let vs = compile_dxil(&scratch.0, &helper, &compiler, "vs_6_6", &vertex);
    let ps = compile_dxil(&scratch.0, &helper, &compiler, "ps_6_6", FRAGMENT);

    // SAFETY: this executable contains one test and has not started workers.
    unsafe { std::env::set_var("VICTORY_METAL_IRCONVERTER", &library) };
    let pool = CompilerPool::new(
        PoolConfig {
            workers: 1,
            queue_depth: 2,
            job_timeout: Duration::from_secs(15),
            cache_dir: None,
            converter_version: "rts0-unified-abi".into(),
        },
        Some(worker),
    );
    let (vs_code, vs_layout) = convert(&pool, 1, 1, &vs);
    let (ps_code, ps_layout) = convert(&pool, 2, 2, &ps);
    assert_eq!(vs_layout.stage(), ReflectedStage::Vertex);
    assert_eq!(ps_layout.stage(), ReflectedStage::Fragment);
    let offsets: Vec<_> = [&vs_layout, &ps_layout]
        .iter()
        .map(|layout| {
            let constants: Vec<_> = layout
                .parameters()
                .iter()
                .filter(|p| p.kind() == RootParameterKind::Constants)
                .collect();
            assert_eq!(constants.len(), 1);
            assert_eq!(
                (
                    constants[0].space(),
                    constants[0].register(),
                    constants[0].size()
                ),
                (0, 0, 16)
            );
            assert_eq!(layout.argument_buffer_index(), 2);
            constants[0].argument_offset()
        })
        .collect();
    assert_eq!(offsets, [0, 8], "VS and PS have distinct reflected offsets");
    let ps_container = victory_shader::Container::parse(&ps).unwrap();
    let map = RootParameterMap::from_versioned_blob(
        ps_container
            .part(victory_shader::FourCC(*b"RTS0"))
            .unwrap()
            .data,
    )
    .expect("root view declaration");

    let mut page = Box::new(Page([0; 16384]));
    for (bytes, component) in page.0[..24]
        .chunks_exact_mut(4)
        .zip([0.0f32, 0.0, 0.0, 32.0, 32.0, 32.0])
    {
        bytes.copy_from_slice(&component.to_le_bytes());
    }
    page.0[256..260].copy_from_slice(&1.0f32.to_le_bytes());
    page.0[260..264].copy_from_slice(&1.0f32.to_le_bytes());
    let transport = DirectMetalTransport::new().expect("open Metal");
    // SAFETY: the aligned page stays alive until the GPU completes and unregister returns.
    let view_id =
        unsafe { transport.register_zerocopy(page.0.as_mut_ptr(), page.0.len()) }.unwrap();
    for handle in [SAMPLE, TARGET] {
        transport
            .register_registry_texture(
                handle,
                TextureDesc {
                    width: EDGE,
                    height: EDGE,
                    depth: 1,
                    mip_levels: 1,
                    sample_count: 1,
                    array_layers: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::color_attachment(),
                    label: None,
                },
            )
            .unwrap();
    }
    let mut state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        fragment_entry: Some("main".into()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    VertexLayout::from_attributes(vec![VertexAttribute {
        index: VertexLayout::from_dxil_container(&vs).unwrap().attributes()[0].index,
        format: VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap(),
        offset: 0,
        buffer_index: TRANSLATED_VERTEX_SLOT_BASE,
        stride: 8,
    }])
    .unwrap()
    .append_to(&mut state);
    transport
        .register_content_hashed_graphics_pipeline_stages(
            PIPELINE,
            &[
                StageLibrary {
                    role: FunctionRole::Vertex,
                    metallib: &vs_code.metallib,
                    entry: "main",
                },
                StageLibrary {
                    role: FunctionRole::Fragment,
                    metallib: &ps_code.metallib,
                    entry: "main",
                },
            ],
            &state,
            PipelineAbi::graphics(Some(vs_layout), Some(ps_layout)).with_root_parameters(map),
        )
        .expect("register converted graphics pipeline");
    let allocations = HashMap::from([
        ((SAMPLE, 1), VmBufferId(SAMPLE)),
        ((TARGET, 1), VmBufferId(TARGET)),
        ((VIEW, 1), view_id),
    ]);
    let plan = RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: 1,
        space: 1,
        kind: PlanArgumentKind::RootView,
        register: 1,
        offset: 0,
        size: 16,
    }])
    .unwrap();
    let mut submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(attachment(SAMPLE, [1.0, 0.0, 0.0, 1.0])),
            CommandV3::EndRenderPass,
            CommandV3::BeginRenderPass(attachment(TARGET, [0.0; 4])),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: PIPELINE,
            }),
            CommandV3::SetViewport(Viewport {
                x: 0.0,
                y: 0.0,
                width: EDGE.into(),
                height: EDGE.into(),
                near: 0.0,
                far: 1.0,
            }),
            CommandV3::SetScissor(ScissorRect {
                x: 0,
                y: 0,
                width: EDGE,
                height: EDGE,
            }),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::RectList),
            constants(
                UserDataStage::Vertex,
                [2.0 / 32.0f32, -2.0 / 32.0, -1.0, 1.0].map(f32::to_bits),
            ),
            constants(
                UserDataStage::Fragment,
                [
                    heap_index,
                    1.0f32.to_bits(),
                    1.0f32.to_bits(),
                    0.5f32.to_bits(),
                ],
            ),
            CommandV3::SetRootBufferView(RootBufferView {
                slot: 1,
                allocation_id: VIEW,
                generation: 1,
                offset: 256,
                length: 16,
            }),
            CommandV3::SetDescriptorTable(DescriptorTableV3 {
                set: TRANSLATED_HEAP_SET + u16::from(TABLE_SLOT),
                base_register: UserDataStage::Vertex.mask() | UserDataStage::Fragment.mask(),
                kind: DescriptorKind::Srv,
                bindings: vec![DescriptorTableEntryV3::Texture(SAMPLE)],
            }),
            CommandV3::SetDescriptorTable(DescriptorTableV3 {
                set: TRANSLATED_HEAP_SET + u16::from(TABLE_SLOT),
                base_register: translated_heap_register(UserDataStage::Vertex.mask(), 2),
                kind: DescriptorKind::Cbv,
                bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: VIEW,
                    generation: 1,
                    offset: 256,
                    length: 16,
                })],
            }),
            CommandV3::SetVertexBuffers(VertexBufferSet {
                start_slot: TRANSLATED_VERTEX_SLOTS,
                buffers: vec![VertexBuffer {
                    allocation_id: VIEW,
                    generation: 1,
                    offset: 0,
                    stride: 8,
                    length: 24,
                }],
            }),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ],
    };
    let reply = transport
        .submit_v3_with_root_plan(&submission, &allocations, Some(&plan))
        .unwrap();
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().unwrap();
    let pixels = transport.read_registered_texture_rgba8(TARGET).unwrap();
    assert_eq!(pixels.len(), (EDGE * EDGE) as usize);
    assert_eq!(pixels[0], RGBA);
    assert!(pixels.iter().all(|&pixel| pixel == RGBA));
    assert_eq!(transport.root_constants_applied_count(), 2);
    assert_eq!(transport.root_constants_dropped_undeclared_count(), 0);
    assert_eq!(transport.abi_refusal_count(), 0);

    // Suppressing the VS transform collapses the same draw to zero samples.
    submission.sequence = 2;
    submission.commands[7] = constants(UserDataStage::Vertex, [0; 4]);
    let reply = transport
        .submit_v3_with_root_plan(&submission, &allocations, Some(&plan))
        .unwrap();
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().unwrap();
    let negative = transport.read_registered_texture_rgba8(TARGET).unwrap();
    assert!(negative.iter().all(|&pixel| pixel == [0; 4]));
    assert_eq!(transport.abi_refusal_count(), 0);
    submission.sequence = 3;
    let CommandV3::SetRootBufferView(view) = &mut submission.commands[9] else {
        panic!("root view command is missing");
    };
    view.slot = 9;
    let wrong_view = RootParameterPlan::from_entries(vec![RootPlanEntry {
        root_parameter: 9,
        space: 1,
        kind: PlanArgumentKind::RootView,
        register: 9,
        offset: 0,
        size: 16,
    }])
    .unwrap();
    // Cycle 52: an undeclared planned view is D3D12 root state, so the host
    // holds it for a pipeline that declares it rather than refusing the batch;
    // no pipeline here declares it, so nothing replays it, no ABI refusal is
    // counted, and the draw still encodes.
    let replayed_before = victory_metal::macos::device::deferred_root_views_replayed();
    let reply = transport
        .submit_v3_with_root_plan(&submission, &allocations, Some(&wrong_view))
        .expect("an undeclared view waits for a declaring pipeline");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(transport.abi_refusal_count(), 0);
    assert_eq!(
        victory_metal::macos::device::deferred_root_views_replayed(),
        replayed_before,
        "a view nothing declares is never replayed"
    );
    transport.unregister_buffer(view_id).unwrap();
    eprintln!(
        "rts0 unified proof: pixels={} rgba={RGBA:?} offsets={offsets:?} applied=2 refusals=0 negative_pixels=0",
        pixels.len()
    );
}
