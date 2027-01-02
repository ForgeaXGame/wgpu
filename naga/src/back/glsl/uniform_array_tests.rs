use super::*;

fn array_shader(space: &str) -> String {
    alloc::format!(
        "struct Row {{ values: array<vec4u,8> }}
        @group(0) @binding(0) var<{space}> data: Row;
        @fragment fn main(@builtin(position) pixel: vec4f) -> @location(0) vec4u {{
            let snapshot = data.values;
            let index = u32(pixel.x) % 8u;
            return snapshot[index] + snapshot[1];
        }}"
    )
}

fn translate_with_version(src: &str, direct: bool, version: Version) -> String {
    let module = crate::front::wgsl::parse_str(src).unwrap();
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&module)
        .unwrap();
    let process = if direct {
        back::pipeline_constants::process_gles_overrides
    } else {
        back::pipeline_constants::process_overrides
    };
    let (module, info) = process(
        &module,
        &info,
        Some((ShaderStage::Fragment, "main")),
        &Default::default(),
    )
    .unwrap();
    let mut options = Options {
        version,
        ..Options::default()
    };
    options
        .writer_flags
        .set(WriterFlags::DIRECT_UNIFORM_ARRAY_LOADS, direct);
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

fn translate(src: &str, direct: bool) -> String {
    translate_with_version(
        src,
        direct,
        Version::Embedded {
            version: 320,
            is_webgl: false,
        },
    )
}

#[test]
fn uniform_array_values_stay_in_the_block_when_requested() {
    let ordinary = translate(&array_shader("uniform"), false);
    assert!(ordinary.contains("snapshot[8] ="), "{ordinary}");
    let optimized = translate(&array_shader("uniform"), true);
    assert!(!optimized.contains("snapshot[8] ="), "{optimized}");
    assert_eq!(optimized.matches(".values[").count(), 2, "{optimized}");
}

#[test]
fn storage_array_values_keep_their_snapshot() {
    let storage = translate(&array_shader("storage, read_write"), true);
    assert!(storage.contains("snapshot[8] ="), "{storage}");
}

#[test]
fn nested_calls_read_the_same_block_without_materializing_view_or_array() {
    let src = "
        struct ViewData { origin: vec4f, rows: array<vec4f, 8> }
        @group(0) @binding(0) var<uniform> view: ViewData;
        fn project(v: ViewData, index: u32) -> vec4f {
            let snapshot = v.rows;
            return v.origin + snapshot[index] + snapshot[3];
        }
        fn relay(p: vec4f, v: ViewData) -> vec4f {
            return project(v, u32(p.x) % 8u);
        }
        @fragment fn main(@builtin(position) p: vec4f) -> @location(0) vec4f {
            return relay(p, view);
        }";
    let baseline = translate(src, false);
    assert!(baseline.contains("ViewData v"), "{baseline}");
    let output = translate(src, true);
    assert!(!output.contains("ViewData v"), "{output}");
    assert!(!output.contains("snapshot[8] ="), "{output}");
    assert_eq!(output.matches(".rows[").count(), 2, "{output}");
    assert_eq!(output.matches(".origin").count(), 1, "{output}");
}

#[test]
fn nested_atmosphere_view_chain_and_sub_struct_forwarding() {
    let src = "
        struct AtmosphereMedium {
            rayleighScattering: vec4f,
            mieScattering: vec4f,
            scaleHeight: f32,
        }
        struct View {
            atmosphere: AtmosphereMedium,
            lightDir: vec3f,
            exposure: f32,
        }
        struct AtmosphereTableView {
            view: View,
            tableSize: vec4f,
        }
        @group(0) @binding(0) var<uniform> parameters: AtmosphereTableView;

        fn atmosphere_solar_transmittance(medium: AtmosphereMedium, mu: f32) -> vec3f {
            return medium.rayleighScattering.xyz * (mu * medium.scaleHeight)
                + medium.mieScattering.xyz;
        }
        fn atmosphere_observer(v: View, mu: f32) -> vec3f {
            return atmosphere_solar_transmittance(v.atmosphere, mu) * v.exposure + v.lightDir;
        }
        fn sample_scene(scene: AtmosphereTableView, mu: f32) -> vec3f {
            return atmosphere_observer(scene.view, mu)
                + scene.view.lightDir * scene.tableSize.x;
        }
        @fragment fn main(@builtin(position) p: vec4f) -> @location(0) vec4f {
            let a = sample_scene(parameters, p.x);
            let b = atmosphere_solar_transmittance(parameters.view.atmosphere, p.y);
            return vec4f(a + b, 1.0);
        }";

    let baseline = translate(src, false);
    assert!(baseline.contains("AtmosphereMedium medium"), "{baseline}");
    assert!(baseline.contains("View v"), "{baseline}");
    assert!(baseline.contains("AtmosphereTableView scene"), "{baseline}");

    for version in [
        Version::Embedded {
            version: 320,
            is_webgl: false,
        },
        Version::Embedded {
            version: 300,
            is_webgl: true,
        },
    ] {
        let output = translate_with_version(src, true, version);
        assert!(!output.contains("AtmosphereMedium medium,"), "{output}");
        assert!(!output.contains("View v,"), "{output}");
        assert!(!output.contains("AtmosphereTableView scene,"), "{output}");
        assert!(
            !output.contains("= _group_0_binding_0_fs.view;"),
            "{output}"
        );
        assert!(
            !output.contains("= _group_0_binding_0_fs.view.atmosphere;"),
            "{output}"
        );
        assert!(
            output.contains(".view.atmosphere.rayleighScattering"),
            "{output}"
        );
        assert!(output.contains(".view.atmosphere.scaleHeight"), "{output}");
        assert!(output.contains(".view.lightDir"), "{output}");
    }
}

#[test]
fn sky_sh_polynomial_array_and_sub_struct_direct_reads() {
    let src = "
        struct SkyShPolynomial {
            terms: array<vec4f, 9>,
        }
        struct SkylightUniforms {
            sh: SkyShPolynomial,
            intensity: f32,
        }
        @group(0) @binding(0) var<uniform> skylight: SkylightUniforms;

        fn eval_sh(sh: SkyShPolynomial, idx: u32) -> vec4f {
            let coeffs = sh.terms;
            return coeffs[0] + coeffs[idx];
        }
        fn eval_skylight(sky: SkylightUniforms, idx: u32) -> vec4f {
            return eval_sh(sky.sh, idx) * sky.intensity;
        }
        @fragment fn main(@builtin(position) p: vec4f) -> @location(0) vec4f {
            let idx = u32(p.x) % 9u;
            return eval_skylight(skylight, idx);
        }";

    let baseline = translate(src, false);
    assert!(baseline.contains("SkyShPolynomial sh"), "{baseline}");
    assert!(baseline.contains("SkylightUniforms sky"), "{baseline}");

    for version in [
        Version::Embedded {
            version: 320,
            is_webgl: false,
        },
        Version::Embedded {
            version: 300,
            is_webgl: true,
        },
    ] {
        let output = translate_with_version(src, true, version);
        assert!(!output.contains("SkyShPolynomial sh,"), "{output}");
        assert!(!output.contains("SkylightUniforms sky,"), "{output}");
        assert!(!output.contains("coeffs[9] ="), "{output}");
        assert_eq!(output.matches(".sh.terms[").count(), 2, "{output}");
        assert_eq!(output.matches(".intensity").count(), 1, "{output}");
    }
}

#[test]
fn nested_sub_struct_whole_value_return_still_eliminates_outer_param() {
    let src = "
        struct AtmosphereMedium { rayleigh: vec4f, scale: f32 }
        struct View { atmosphere: AtmosphereMedium, lightDir: vec3f }
        struct AtmosphereTableView { view: View, extra: vec4f }
        @group(0) @binding(0) var<uniform> parameters: AtmosphereTableView;

        fn copy_medium(scene: AtmosphereTableView) -> AtmosphereMedium {
            let m = scene.view.atmosphere;
            return m;
        }
        @fragment fn main() -> @location(0) vec4f {
            let m = copy_medium(parameters);
            return m.rayleigh * m.scale;
        }";
    let output = translate_with_version(
        src,
        true,
        Version::Embedded {
            version: 300,
            is_webgl: true,
        },
    );
    assert!(!output.contains("AtmosphereTableView scene"), "{output}");
    assert!(
        !output.contains("= _group_0_binding_0_fs.view;"),
        "{output}"
    );
    assert!(
        output.contains("AtmosphereMedium copy_medium()"),
        "{output}"
    );
    assert!(output.contains(".view.atmosphere"), "{output}");
}
