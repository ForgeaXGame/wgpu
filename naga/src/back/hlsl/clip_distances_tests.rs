use alloc::{format, string::String, vec::Vec};

fn translate_vertex(
    source: &str,
    model: super::ShaderModel,
    frag_entry: Option<&str>,
) -> String {
    let module = crate::front::wgsl::parse_str(source).expect("parse wgsl");
    let info = crate::valid::Validator::new(
        crate::valid::ValidationFlags::all(),
        super::supported_capabilities(),
    )
    .validate(&module)
    .expect("validate wgsl with HLSL supported_capabilities");
    let options = super::Options {
        shader_model: model,
        ..Default::default()
    };
    let pipeline_options = super::PipelineOptions {
        entry_point: Some((crate::ShaderStage::Vertex, String::from("vs_main"))),
    };
    let fragment = frag_entry.map(|name| super::FragmentEntryPoint::new(&module, name).unwrap());
    let mut output = String::new();
    super::Writer::new(&mut output, &options, &pipeline_options)
        .write(&module, &info, fragment.as_ref())
        .expect("emit hlsl");
    output
}

fn struct_lines(source: &str, name: &str) -> Vec<String> {
    let (_, body) = source
        .split_once(&format!("struct {name} {{"))
        .unwrap_or_else(|| panic!("missing struct {name} in:\n{source}"));
    body.split_once("};")
        .unwrap()
        .0
        .lines()
        .map(|l| String::from(l.trim()))
        .filter(|l| !l.is_empty())
        .collect()
}

#[test]
fn hlsl_supports_clip_distances_capability() {
    assert!(super::supported_capabilities().contains(crate::valid::Capabilities::CLIP_DISTANCES));
}

#[test]
fn hlsl_clip_distances_vsm_depth_only_n4_dynamic_and_compose() {
    let wgsl = r#"
enable clip_distances;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @builtin(clip_distances) clip_distances: array<f32, 4>,
};

fn build_out(p: vec4<f32>, c: array<f32, 4>) -> VsOut {
    return VsOut(p, c);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var clips: array<f32, 4>;
    clips[vid & 3u] = 1.0;
    clips[0] = 0.25;
    clips[1] = 0.5;
    clips[2] = 0.75;
    clips[3] = 1.0;
    return build_out(vec4<f32>(0.0, 0.0, 0.5, 1.0), clips);
}
"#;

    for model in [
        super::ShaderModel::V5_0,
        super::ShaderModel::V5_1,
        super::ShaderModel::V6_0,
        super::ShaderModel::V6_7,
    ] {
        let hlsl = translate_vertex(wgsl, model, None);
        // Internal struct must NOT emit invalid `float clip_distances[4] : SV_ClipDistance;`.
        let internal = struct_lines(&hlsl, "VsOut");
        assert!(
            internal.iter().any(|l| l == "float clip_distances[4];"),
            "VsOut must keep plain float[4] without semantic:\n{hlsl}"
        );
        assert!(
            !hlsl.contains(": SV_ClipDistance;"),
            "must never emit bare SV_ClipDistance on array member:\n{hlsl}"
        );
        // Entry-point output struct packs array<f32, 4> into float4 : SV_ClipDistance0.
        let ep_out = struct_lines(&hlsl, "VertexOutput_vs_main");
        assert_eq!(
            ep_out,
            [
                "float4 pos : SV_Position;",
                "float4 clip_distances : SV_ClipDistance0;",
            ],
            "unexpected VertexOutput_vs_main for {model:?}:\n{hlsl}"
        );
        assert!(
            hlsl.contains("float4(vsout_1.clip_distances[0], vsout_1.clip_distances[1], vsout_1.clip_distances[2], vsout_1.clip_distances[3])"),
            "return statement must pack all 4 clip distances:\n{hlsl}"
        );
    }
}

#[test]
fn hlsl_clip_distances_all_valid_lengths_1_through_8_and_fs_signature_order() {
    let expected: &[(u32, &[&str], &str)] = &[
        (
            1,
            &["float clip_distances : SV_ClipDistance0;"],
            "vsout.clip_distances[0]",
        ),
        (
            2,
            &["float2 clip_distances : SV_ClipDistance0;"],
            "float2(vsout.clip_distances[0], vsout.clip_distances[1])",
        ),
        (
            3,
            &["float3 clip_distances : SV_ClipDistance0;"],
            "float3(vsout.clip_distances[0], vsout.clip_distances[1], vsout.clip_distances[2])",
        ),
        (
            4,
            &["float4 clip_distances : SV_ClipDistance0;"],
            "float4(vsout.clip_distances[0], vsout.clip_distances[1], vsout.clip_distances[2], vsout.clip_distances[3])",
        ),
        (
            5,
            &[
                "float4 clip_distances : SV_ClipDistance0;",
                "float clip_distances_1 : SV_ClipDistance1;",
            ],
            "float4(vsout.clip_distances[0], vsout.clip_distances[1], vsout.clip_distances[2], vsout.clip_distances[3]), vsout.clip_distances[4]",
        ),
        (
            6,
            &[
                "float4 clip_distances : SV_ClipDistance0;",
                "float2 clip_distances_1 : SV_ClipDistance1;",
            ],
            "float4(vsout.clip_distances[0], vsout.clip_distances[1], vsout.clip_distances[2], vsout.clip_distances[3]), float2(vsout.clip_distances[4], vsout.clip_distances[5])",
        ),
        (
            7,
            &[
                "float4 clip_distances : SV_ClipDistance0;",
                "float3 clip_distances_1 : SV_ClipDistance1;",
            ],
            "float4(vsout.clip_distances[0], vsout.clip_distances[1], vsout.clip_distances[2], vsout.clip_distances[3]), float3(vsout.clip_distances[4], vsout.clip_distances[5], vsout.clip_distances[6])",
        ),
        (
            8,
            &[
                "float4 clip_distances : SV_ClipDistance0;",
                "float4 clip_distances_1 : SV_ClipDistance1;",
            ],
            "float4(vsout.clip_distances[0], vsout.clip_distances[1], vsout.clip_distances[2], vsout.clip_distances[3]), float4(vsout.clip_distances[4], vsout.clip_distances[5], vsout.clip_distances[6], vsout.clip_distances[7])",
        ),
    ];

    for &(n, exp_fields, exp_pack) in expected {
        let wgsl = format!(
            r#"
enable clip_distances;

struct VsOut {{
    @builtin(clip_distances) clip_distances: array<f32, {n}>,
    @location(0) uv: vec2<f32>,
    @builtin(position) pos: vec4<f32>,
}};

@vertex
fn vs_main() -> VsOut {{
    var out: VsOut;
    out.pos = vec4<f32>(0.0, 0.0, 0.5, 1.0);
    out.uv = vec2<f32>(0.25, 0.75);
    out.clip_distances[0] = 1.0;
    return out;
}}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {{
    return vec4<f32>(uv, 0.0, 1.0);
}}
"#
        );

        let hlsl = translate_vertex(&wgsl, super::ShaderModel::V6_7, Some("fs_main"));
        let ep_out = struct_lines(&hlsl, "VertexOutput_vs_main");
        let mut want = Vec::with_capacity(2 + exp_fields.len());
        want.push(String::from("float2 uv_1 : LOC0;"));
        want.push(String::from("float4 pos : SV_Position;"));
        for &f in exp_fields {
            want.push(String::from(f));
        }
        assert_eq!(ep_out, want, "N={n} interface mismatch:\n{hlsl}");
        assert!(
            hlsl.contains(exp_pack),
            "N={n} missing expected pack `{exp_pack}`:\n{hlsl}"
        );
    }
}
