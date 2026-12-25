use super::*;

fn translate(src: &str, elementwise: bool) -> String {
    let module = crate::front::wgsl::parse_str(src).unwrap();
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&module)
        .unwrap();
    let mut options = Options {
        version: Version::Embedded {
            version: 300,
            is_webgl: true,
        },
        ..Options::default()
    };
    options
        .writer_flags
        .set(WriterFlags::ELEMENTWISE_FLOAT_ARRAY_COMPOSE, elementwise);
    let pipeline = PipelineOptions {
        shader_stage: ShaderStage::Fragment,
        entry_point: "main".into(),
        multiview: None,
    };
    let mut output = String::new();
    Writer::new(
        &mut output,
        &module,
        &info,
        &options,
        &pipeline,
        proc::BoundsCheckPolicies::default(),
    )
    .unwrap()
    .write()
    .unwrap();
    output
}

#[test]
fn runtime_float_vec_array_uses_elementwise_init_when_enabled() {
    let src = "
        @group(0) @binding(0) var<uniform> u: vec4f;
        @fragment fn main(@builtin(position) p: vec4f) -> @location(0) vec4f {
            let positions = array<vec2f, 3>(
                u.xy - vec2f(0.5),
                u.xy + vec2f(0.5),
                u.xy + vec2f(2.5),
            );
            let idx = u32(p.x) % 3u;
            return vec4f(positions[idx], 0.0, 1.0);
        }";
    let baseline = translate(src, false);
    assert!(baseline.contains("vec2[3]("), "{baseline}");

    let elementwise = translate(src, true);
    assert!(!elementwise.contains("vec2[3]("), "{elementwise}");
    assert!(elementwise.contains("vec2 positions[3];"), "{elementwise}");
    assert!(elementwise.contains("positions[0] ="), "{elementwise}");
    assert!(elementwise.contains("positions[1] ="), "{elementwise}");
    assert!(elementwise.contains("positions[2] ="), "{elementwise}");
}

#[test]
fn inline_and_return_and_arg_and_struct_float_arrays_avoid_constructors() {
    let src = "
        struct Bundle {
            pts: array<vec2f, 3>,
            weight: f32,
        }
        fn pick(a: array<vec2f, 3>, idx: u32) -> vec2f {
            return a[idx];
        }
        fn make_arr(base: vec2f) -> array<vec2f, 3> {
            return array<vec2f, 3>(base, base + vec2f(1.0), base + vec2f(2.0));
        }
        @group(0) @binding(0) var<uniform> u: vec4f;
        @fragment fn main(@builtin(position) p: vec4f) -> @location(0) vec4f {
            let idx = u32(p.x) % 3u;
            let inline_val = array<f32, 3>(0.0, u.x, 1.0)[idx];
            let arg_val = pick(array<vec2f, 3>(u.xy, u.zw, u.xy + u.zw), idx);
            let ret_val = make_arr(u.xy)[idx];
            let s = Bundle(array<vec2f, 3>(u.xy, arg_val, ret_val), inline_val);
            var mutable_arr: array<mat2x2f, 2>;
            mutable_arr = array<mat2x2f, 2>(mat2x2f(u.x, 0.0, 0.0, u.y), mat2x2f(u.z, 0.0, 0.0, u.w));
            return vec4f(s.pts[idx] + mutable_arr[idx % 2u][0], s.weight, 1.0);
        }";
    let elementwise = translate(src, true);
    assert!(!elementwise.contains("float[3]("), "{elementwise}");
    assert!(!elementwise.contains("vec2[3]("), "{elementwise}");
    // Note: mutable_arr zero-initialization emits constant mat2[2](mat2(0.0), mat2(0.0)),
    // while runtime assignment must NOT emit a non-constant mat2[2](...) constructor.
    let runtime_mat2_ctors: Vec<_> = elementwise
        .lines()
        .filter(|line| line.contains("mat2[2](") && !line.contains("mat2(0.0)"))
        .collect();
    assert!(runtime_mat2_ctors.is_empty(), "{elementwise}");
}

#[test]
fn integer_and_const_arrays_keep_constructors() {
    let src = "
        const CONST_PTS: array<vec2f, 3> = array<vec2f, 3>(
            vec2f(0.1, 0.2),
            vec2f(0.3, 0.4),
            vec2f(0.5, 0.6),
        );
        @group(0) @binding(0) var<uniform> u: vec4i;
        @fragment fn main(@builtin(position) p: vec4f) -> @location(0) vec4f {
            let ints = array<i32, 3>(u.x, u.y, u.z);
            let idx = u32(p.x) % 3u;
            return vec4f(CONST_PTS[idx], f32(ints[idx]), 1.0);
        }";
    let elementwise = translate(src, true);
    assert!(
        elementwise.contains("const vec2 CONST_PTS[3] = vec2[3]("),
        "{elementwise}"
    );
    assert!(elementwise.contains("int[3]("), "{elementwise}");
}
