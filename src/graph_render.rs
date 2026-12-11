//! Renders graph scenes (see `graph.rs`) on the GPU and pipes frames to the encoder.

use crate::decoder::{ClipPool, PixFmt, VideoFrame, WindowSpec};
use crate::encoder::{EncoderKind, VideoEncoder};
use crate::fonts::FontStore;
use crate::gpu::GpuRenderer;
use crate::graph::{
    motion_field, Affine, DrawItem, DrawSource, Evaluator, Fit, FlatScene, GraphScene, Layer, LayerBlur, NodeKind,
    UvMode,
};
use crate::text::{rasterize_text, rounded_rect};
use crate::ui::UiRasterizer;
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use cosmic_text::SwashCache;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
struct Inst {
    m: [f32; 4],
    t: [f32; 4],
    rect: [f32; 4],
    uv: [f32; 4],
    color: [f32; 4],
    params: [f32; 4],
    cm: [f32; 4],
    ct: [f32; 4],
    cr: [f32; 4],
    /// Source (0 RGBA, 1 YUV limited, 2 YUV full), kr, kb, folded grade desaturate.
    ex: [f32; 4],
    /// Folded grade dim colour and amount.
    gd: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CompU {
    l: [f32; 4],
    tv: [f32; 4],
    params: [f32; 4],
    extra: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GradeU {
    params: [f32; 4],
    dim: [f32; 4],
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum TexKey {
    Node(usize),
    Image(String),
    Video(usize),
}

struct Tex {
    texture: wgpu::Texture,
    bind: wgpu::BindGroup,
    w: u32,
    h: u32,
    /// For text: where the texture sits in the node's local px.
    local: Option<[f32; 4]>,
    /// Planar video sampled directly: (1 limited / 2 full range, kr, kb). Zero for RGBA.
    yuv: [f32; 3],
}

struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// A video's decoded Y, U and V planes, converted to RGB on the GPU.
struct YuvPlanes {
    fmt: PixFmt,
    w: u32,
    h: u32,
    planes: [wgpu::Texture; 3],
    uniform: wgpu::Buffer,
    /// For the conversion pass (`fs_yuv`).
    bind: wgpu::BindGroup,
    /// For sampling the planes straight from `fs_inst`.
    direct: wgpu::BindGroup,
}

/// One readback buffer in the ring of frames in flight.
struct Slot {
    buf: wgpu::Buffer,
    ready: Arc<AtomicBool>,
    sub: Option<wgpu::SubmissionIndex>,
}

/// Frames in flight between submit and readback, so the GPU renders frame N+1 while the CPU
/// copies frame N out.
const RING: usize = 5;

pub struct RenderOptions {
    pub encoder: EncoderKind,
    pub motion_blur: bool,
    pub max_decoders: usize,
    pub json: bool,
}

/// Per-node and per-image usage worked out before rendering.
#[derive(Default)]
struct Usage {
    first: HashMap<TexKey, u32>,
    last: HashMap<TexKey, u32>,
    max_scale: HashMap<usize, f32>,
}

impl Usage {
    fn mark(&mut self, key: TexKey, f: u32) {
        self.first.entry(key.clone()).or_insert(f);
        self.last.insert(key, f);
    }
}

/// Instances `a..b` drawn with one texture and one fragment shader variant.
type Batch = (u32, u32, Option<TexKey>, u8);

/// Fragment shader variants (see `graph.wgsl`), one pipeline each.
const FS_VARIANTS: [&str; 7] = ["fs_solid", "fs_tex1", "fs_yuv1", "fs_tile1", "fs_texn", "fs_tilen", "fs_blur"];
const V_SOLID: u8 = 0;
const V_TEX1: u8 = 1;
const V_YUV1: u8 = 2;
const V_TILE1: u8 = 3;
const V_TEXN: u8 = 4;
const V_TILEN: u8 = 5;
const V_BLUR: u8 = 6;

enum Pass {
    /// Draw instance batches straight onto the canvas.
    Direct(Vec<Batch>),
    /// Draw into the layer target, then composite with a velocity blur.
    Blurred(Vec<Batch>, CompU),
    /// Average sub-frames, then composite.
    Accumulate(Vec<Vec<Batch>>),
    Grade(GradeU),
}

macro_rules! rp {
    ($view:expr, $load:expr) => {
        wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: $view,
                resolve_target: None,
                ops: wgpu::Operations { load: $load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        }
    };
}

struct GraphGpu<'g> {
    gpu: &'g GpuRenderer,
    w: u32,
    h: u32,
    inst_pipelines: Vec<wgpu::RenderPipeline>,
    comp_over: wgpu::RenderPipeline,
    comp_add: wgpu::RenderPipeline,
    grade_pipeline: wgpu::RenderPipeline,
    yuv_pipeline: wgpu::RenderPipeline,
    yuv_layout: wgpu::BindGroupLayout,
    nv12_pipeline: wgpu::RenderPipeline,
    /// (w / 4) x (h * 3 / 2) RGBA8 target holding the packed NV12 frame, when NV12 output is on.
    nv12: Option<(Target, [wgpu::BindGroup; 2])>,
    g0_layout: wgpu::BindGroupLayout,
    tex_layout: wgpu::BindGroupLayout,
    full_layout: wgpu::BindGroupLayout,
    samp_clamp: wgpu::Sampler,
    samp_repeat: wgpu::Sampler,
    globals: wgpu::Buffer,
    /// One instance buffer per ring slot, so writing frame N+1's instances never touches a
    /// buffer the GPU is still reading for frame N.
    inst_buf: Vec<wgpu::Buffer>,
    inst_cap: u64,
    g0: Vec<wgpu::BindGroup>,
    white: Tex,
    canvas: [Target; 2],
    layer: Target,
    accum: Target,
    /// Tight bytes per output row and output rows (RGBA or packed NV12).
    out_row: u32,
    out_rows: u32,
    padded_row: u32,
    ring: Vec<Slot>,
    pending: VecDeque<usize>,
    next_slot: usize,
}

impl<'g> GraphGpu<'g> {
    fn new(gpu: &'g GpuRenderer, w: u32, h: u32, nv12_out: bool) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("graph-shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("graph.wgsl").into()),
        });
        let sampler = |mode: wgpu::AddressMode| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: mode,
                address_mode_v: mode,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            })
        };
        let samp_clamp = sampler(wgpu::AddressMode::ClampToEdge);
        let samp_repeat = sampler(wgpu::AddressMode::Repeat);

        let g0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph-g0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph-tex"),
            entries: &[tex_entry(0), tex_entry(1), tex_entry(2), tex_entry(3)],
        });
        let full_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph-full"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let premul = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let pipeline = |label: &str, layouts: &[&wgpu::BindGroupLayout], vs: &str, fs: &str, blend: Option<wgpu::BlendState>| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: layouts,
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let inst_pipelines = FS_VARIANTS
            .iter()
            .map(|fs| pipeline(fs, &[&g0_layout, &tex_layout], "vs_inst", fs, Some(premul)))
            .collect();
        let comp_over = pipeline("graph-comp-over", &[&full_layout], "vs_full", "fs_composite", Some(premul));
        let comp_add = pipeline("graph-comp-add", &[&full_layout], "vs_full", "fs_composite", Some(additive));
        let grade_pipeline = pipeline("graph-grade", &[&full_layout], "vs_full", "fs_grade", None);
        let yuv_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph-yuv"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let yuv_pipeline = pipeline("graph-yuv", &[&yuv_layout], "vs_full", "fs_yuv", None);
        let nv12_pipeline = pipeline("graph-nv12", &[&full_layout], "vs_full", "fs_nv12", None);

        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph-globals"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue
            .write_buffer(&globals, 0, bytemuck::cast_slice(&[w as f32, h as f32, 0.0, 0.0]));
        let inst_cap = 4096u64;
        let inst_buf: Vec<wgpu::Buffer> = (0..RING).map(|_| Self::make_inst_buf(device, inst_cap)).collect();
        let g0 = inst_buf
            .iter()
            .map(|b| Self::make_g0(device, &g0_layout, &globals, b, &samp_clamp, &samp_repeat))
            .collect();

        let target = |label: &str| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            Target { texture, view }
        };
        let canvas = [target("canvas-a"), target("canvas-b")];
        let layer = target("layer");
        let accum = target("accum");

        let nv12_out = nv12_out && w % 4 == 0 && h % 2 == 0;
        let (out_row, out_rows) = if nv12_out { (w, h * 3 / 2) } else { (w * 4, h) };
        let padded_row = out_row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let ring = (0..RING)
            .map(|_| Slot {
                buf: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("graph-readback"),
                    size: padded_row as u64 * out_rows as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                ready: Arc::new(AtomicBool::new(false)),
                sub: None,
            })
            .collect();

        let white = upload_tex(gpu, &tex_layout, 1, 1, &[255, 255, 255, 255], None);
        let nv12 = nv12_out.then(|| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("nv12"),
                size: wgpu::Extent3d { width: w / 4, height: h * 3 / 2, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            let size: [f32; 4] = [w as f32, h as f32, 0.0, 0.0];
            let bind = |src: &Target| {
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("nv12-u"),
                    size: 16,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                gpu.queue.write_buffer(&buf, 0, bytemuck::cast_slice(&size));
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("nv12"),
                    layout: &full_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&src.view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&samp_clamp) },
                    ],
                })
            };
            let binds = [bind(&canvas[0]), bind(&canvas[1])];
            (Target { texture, view }, binds)
        });
        Self {
            gpu,
            w,
            h,
            inst_pipelines,
            comp_over,
            comp_add,
            grade_pipeline,
            yuv_pipeline,
            yuv_layout,
            nv12_pipeline,
            nv12,
            g0_layout,
            tex_layout,
            full_layout,
            samp_clamp,
            samp_repeat,
            globals,
            inst_buf,
            inst_cap,
            g0,
            white,
            canvas,
            layer,
            accum,
            out_row,
            out_rows,
            padded_row,
            ring,
            pending: VecDeque::new(),
            next_slot: 0,
        }
    }

    fn nv12_out(&self) -> bool {
        self.nv12.is_some()
    }

    /// Upload a planar video frame and make sure its RGB target texture exists. The conversion
    /// itself runs in the next `submit`.
    /// With `rgb`, the frame is converted into that RGBA texture by a pass in the next `submit`
    /// (needed for tiling). Without it, the returned texture samples the planes directly.
    fn upload_yuv(&self, frame: &VideoFrame, planes: &mut Option<YuvPlanes>, rgb: Option<&mut Option<Tex>>) -> Option<Tex> {
        let (w, h, fmt) = (frame.width, frame.height, frame.fmt);
        let (cw, ch) = match fmt {
            PixFmt::Yuv420 => (w / 2, h / 2),
            _ => (w, h),
        };
        let device = &self.gpu.device;
        let fresh = !matches!(planes, Some(p) if p.fmt == fmt && p.w == w && p.h == h);
        if fresh {
            let plane = |pw: u32, ph: u32| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("video-plane"),
                    size: wgpu::Extent3d { width: pw, height: ph, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                })
            };
            let textures = [plane(w, h), plane(cw, ch), plane(cw, ch)];
            let views: Vec<wgpu::TextureView> = textures.iter().map(|t| t.create_view(&Default::default())).collect();
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("yuv-u"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("yuv"),
                layout: &self.yuv_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[0]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[1]) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[2]) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.samp_clamp) },
                ],
            });
            let direct = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("yuv-direct"),
                layout: &self.tex_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&views[0]) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[0]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[1]) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[2]) },
                ],
            });
            *planes = Some(YuvPlanes { fmt, w, h, planes: textures, uniform, bind, direct });
        }
        let p = planes.as_ref().unwrap();
        let c = frame.color;
        self.gpu.queue.write_buffer(
            &p.uniform,
            0,
            bytemuck::cast_slice(&[c.kr, c.kb, if c.full_range { 1.0f32 } else { 0.0 }, 0.0]),
        );
        let ysize = (w * h) as usize;
        let csize = (cw * ch) as usize;
        let write = |t: &wgpu::Texture, pw: u32, ph: u32, data: &[u8]| {
            self.gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pw), rows_per_image: Some(ph) },
                wgpu::Extent3d { width: pw, height: ph, depth_or_array_layers: 1 },
            );
        };
        write(&p.planes[0], w, h, &frame.data[..ysize]);
        write(&p.planes[1], cw, ch, &frame.data[ysize..ysize + csize]);
        write(&p.planes[2], cw, ch, &frame.data[ysize + csize..ysize + 2 * csize]);

        let Some(rgb) = rgb else {
            return Some(Tex {
                texture: p.planes[0].clone(),
                bind: p.direct.clone(),
                w,
                h,
                local: None,
                yuv: [if c.full_range { 2.0 } else { 1.0 }, c.kr, c.kb],
            });
        };
        if !matches!(rgb, Some(t) if t.w == w && t.h == h) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("video-rgb"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.tex_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&view) },
                ],
            });
            *rgb = Some(Tex { texture, bind, w, h, local: None, yuv: [0.0; 3] });
        }
        None
    }

    fn make_inst_buf(device: &wgpu::Device, cap: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph-instances"),
            size: cap * std::mem::size_of::<Inst>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn make_g0(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        globals: &wgpu::Buffer,
        inst: &wgpu::Buffer,
        clamp: &wgpu::Sampler,
        repeat: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph-g0"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: inst.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(clamp) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(repeat) },
            ],
        })
    }

    fn upload(&self, w: u32, h: u32, rgba: &[u8], local: Option<[f32; 4]>) -> Tex {
        upload_tex(self.gpu, &self.tex_layout, w, h, rgba, local)
    }

    fn write(&self, texture: &wgpu::Texture, w: u32, h: u32, rgba: &[u8]) {
        write_tex(self.gpu, texture, w, h, rgba)
    }

    fn full_bind(&self, uniform: &[u8], view: &wgpu::TextureView) -> wgpu::BindGroup {
        let device = &self.gpu.device;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: uniform.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.gpu.queue.write_buffer(&buf, 0, uniform);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.full_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.samp_clamp) },
            ],
        })
    }

    fn ensure_capacity(&mut self, n: u64) {
        if n <= self.inst_cap {
            return;
        }
        let mut cap = self.inst_cap;
        while cap < n {
            cap *= 2;
        }
        self.inst_cap = cap;
        self.inst_buf = (0..RING).map(|_| Self::make_inst_buf(&self.gpu.device, cap)).collect();
        self.g0 = self
            .inst_buf
            .iter()
            .map(|b| Self::make_g0(&self.gpu.device, &self.g0_layout, &self.globals, b, &self.samp_clamp, &self.samp_repeat))
            .collect();
    }

    /// Encode all passes for one frame, submit them and queue the readback. Finished frames come
    /// out of `pop`.
    fn submit(
        &mut self,
        insts: &[Inst],
        passes: &[Pass],
        background: [f32; 4],
        textures: &HashMap<TexKey, Tex>,
        converts: &[(&YuvPlanes, &Tex)],
    ) -> Result<()> {
        // Make room in the ring first.
        debug_assert!(self.pending.len() < RING);
        self.ensure_capacity(insts.len().max(1) as u64);
        if !insts.is_empty() {
            self.gpu.queue.write_buffer(&self.inst_buf[self.next_slot], 0, bytemuck::cast_slice(insts));
        }
        let device = &self.gpu.device;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("graph-frame") });
        let mut cur = 0usize;

        for (planes, rgb) in converts {
            let view = rgb.texture.create_view(&Default::default());
            let mut pass = enc.begin_render_pass(&rp!(&view, wgpu::LoadOp::Clear(wgpu::Color::BLACK)));
            pass.set_pipeline(&self.yuv_pipeline);
            pass.set_bind_group(0, &planes.bind, &[]);
            pass.draw(0..6, 0..1);
        }

        let clear = |c: [f32; 4]| wgpu::LoadOp::Clear(wgpu::Color { r: c[0] as f64, g: c[1] as f64, b: c[2] as f64, a: c[3] as f64 });
        // Clear as part of the first pass when it draws straight onto the canvas: one full-screen
        // pass fewer.
        let clear_in_first = matches!(passes.first(), Some(Pass::Direct(_)));
        if !clear_in_first {
            let _p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.canvas[0].view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: clear(background), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }

        let draw_batches = |pass: &mut wgpu::RenderPass, batches: &[Batch]| {
            pass.set_bind_group(0, &self.g0[self.next_slot], &[]);
            let mut current = u8::MAX;
            for (a, b, key, v) in batches {
                if *v != current {
                    pass.set_pipeline(&self.inst_pipelines[*v as usize]);
                    current = *v;
                }
                let bind = match key {
                    None => &self.white.bind,
                    Some(k) => match textures.get(k) {
                        Some(t) => &t.bind,
                        None => continue,
                    },
                };
                pass.set_bind_group(1, bind, &[]);
                pass.draw(0..6, *a..*b);
            }
        };

        for (pi, p) in passes.iter().enumerate() {
            match p {
                Pass::Direct(batches) => {
                    let load = if pi == 0 && clear_in_first { clear(background) } else { wgpu::LoadOp::Load };
                    let mut pass = enc.begin_render_pass(&rp!(&self.canvas[cur].view, load));
                    draw_batches(&mut pass, batches);
                }
                Pass::Blurred(batches, cu) => {
                    {
                        let mut pass = enc.begin_render_pass(&rp!(&self.layer.view, clear([0.0; 4])));
                        draw_batches(&mut pass, batches);
                    }
                    let bind = self.full_bind(bytemuck::bytes_of(cu), &self.layer.view);
                    let mut pass = enc.begin_render_pass(&rp!(&self.canvas[cur].view, wgpu::LoadOp::Load));
                    pass.set_pipeline(&self.comp_over);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.draw(0..6, 0..1);
                }
                Pass::Accumulate(subs) => {
                    {
                        let _p = enc.begin_render_pass(&rp!(&self.accum.view, clear([0.0; 4])));
                    }
                    let n = subs.len().max(1) as f32;
                    let add = still_comp(self.w, self.h, 1.0 / n);
                    let add_bind = self.full_bind(bytemuck::bytes_of(&add), &self.layer.view);
                    for batches in subs {
                        {
                            let mut pass = enc.begin_render_pass(&rp!(&self.layer.view, clear([0.0; 4])));
                            draw_batches(&mut pass, batches);
                        }
                        let mut pass = enc.begin_render_pass(&rp!(&self.accum.view, wgpu::LoadOp::Load));
                        pass.set_pipeline(&self.comp_add);
                        pass.set_bind_group(0, &add_bind, &[]);
                        pass.draw(0..6, 0..1);
                    }
                    let over = still_comp(self.w, self.h, 1.0);
                    let bind = self.full_bind(bytemuck::bytes_of(&over), &self.accum.view);
                    let mut pass = enc.begin_render_pass(&rp!(&self.canvas[cur].view, wgpu::LoadOp::Load));
                    pass.set_pipeline(&self.comp_over);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.draw(0..6, 0..1);
                }
                Pass::Grade(gu) => {
                    let bind = self.full_bind(bytemuck::bytes_of(gu), &self.canvas[cur].view);
                    let next = 1 - cur;
                    {
                        let mut pass = enc.begin_render_pass(&rp!(&self.canvas[next].view, clear([0.0; 4])));
                        pass.set_pipeline(&self.grade_pipeline);
                        pass.set_bind_group(0, &bind, &[]);
                        pass.draw(0..6, 0..1);
                    }
                    cur = next;
                }
            }
        }

        let slot = self.next_slot;
        let src = match &self.nv12 {
            Some((target, binds)) => {
                let mut pass = enc.begin_render_pass(&rp!(&target.view, wgpu::LoadOp::Clear(wgpu::Color::BLACK)));
                pass.set_pipeline(&self.nv12_pipeline);
                pass.set_bind_group(0, &binds[cur], &[]);
                pass.draw(0..6, 0..1);
                drop(pass);
                &target.texture
            }
            None => &self.canvas[cur].texture,
        };
        let size = src.size();
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.ring[slot].buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_row),
                    rows_per_image: Some(self.out_rows),
                },
            },
            wgpu::Extent3d { width: size.width, height: size.height, depth_or_array_layers: 1 },
        );
        let sub = self.gpu.queue.submit(Some(enc.finish()));
        let ready = self.ring[slot].ready.clone();
        ready.store(false, Ordering::Release);
        self.ring[slot].buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            if r.is_ok() {
                ready.store(true, Ordering::Release);
            }
        });
        self.ring[slot].sub = Some(sub);
        self.pending.push_back(slot);
        self.next_slot = (slot + 1) % RING;
        Ok(())
    }

    /// The oldest frame in flight. Blocks only while more than `keep` frames are in flight,
    /// otherwise returns `None` if the oldest frame isn't done yet.
    fn pop(&mut self, keep: usize) -> Result<Option<Vec<u8>>> {
        let Some(&slot) = self.pending.front() else {
            return Ok(None);
        };
        let device = &self.gpu.device;
        if !self.ring[slot].ready.load(Ordering::Acquire) {
            if self.pending.len() > keep {
                let sub = self.ring[slot].sub.clone().context("readback without a submission")?;
                device.poll(wgpu::Maintain::WaitForSubmissionIndex(sub));
                while !self.ring[slot].ready.load(Ordering::Acquire) {
                    device.poll(wgpu::Maintain::Wait);
                }
            } else {
                device.poll(wgpu::Maintain::Poll);
                if !self.ring[slot].ready.load(Ordering::Acquire) {
                    return Ok(None);
                }
            }
        }
        self.pending.pop_front();
        let buf = &self.ring[slot].buf;
        let mapped = buf.slice(..).get_mapped_range();
        let row = self.out_row as usize;
        let stride = self.padded_row as usize;
        let rows = self.out_rows as usize;
        let mut out = vec![0u8; row * rows];
        if row == stride {
            fast_copy(&mapped[..row * rows], &mut out);
        } else {
            for y in 0..rows {
                fast_copy(&mapped[y * stride..y * stride + row], &mut out[y * row..(y + 1) * row]);
            }
        }
        drop(mapped);
        buf.unmap();
        Ok(Some(out))
    }
}

/// Copy out of a mapped readback buffer. On integrated GPUs (OpenGL on Intel) that memory is
/// write-combined and uncached, where plain loads crawl at ~0.3 GB/s; SSE4.1 streaming loads read
/// it about 7x faster. On cached memory (DX12/Vulkan readback heaps) they behave like normal loads.
fn fast_copy(src: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sse4.1") && (src.as_ptr() as usize) % 16 == 0 {
            // SAFETY: SSE4.1 is present and `src` is 16-byte aligned; lengths match.
            unsafe { stream_copy(src, dst) };
            return;
        }
    }
    dst.copy_from_slice(src);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn stream_copy(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = src.len() / 64 * 64;
    let mut s = src.as_ptr();
    let mut d = dst.as_mut_ptr();
    let end = s.add(n);
    while s < end {
        let a = _mm_stream_load_si128(s as *mut __m128i);
        let b = _mm_stream_load_si128(s.add(16) as *mut __m128i);
        let c = _mm_stream_load_si128(s.add(32) as *mut __m128i);
        let e = _mm_stream_load_si128(s.add(48) as *mut __m128i);
        _mm_storeu_si128(d as *mut __m128i, a);
        _mm_storeu_si128(d.add(16) as *mut __m128i, b);
        _mm_storeu_si128(d.add(32) as *mut __m128i, c);
        _mm_storeu_si128(d.add(48) as *mut __m128i, e);
        s = s.add(64);
        d = d.add(64);
    }
    dst[n..].copy_from_slice(&src[n..]);
}

/// Upload premultiplied RGBA as a texture with its bind group.
fn upload_tex(gpu: &GpuRenderer, layout: &wgpu::BindGroupLayout, w: u32, h: u32, rgba: &[u8], local: Option<[f32; 4]>) -> Tex {
    let device = &gpu.device;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_tex(gpu, &texture, w, h, rgba);
    let view = texture.create_view(&Default::default());
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&view) },
        ],
    });
    Tex { texture, bind, w, h, local, yuv: [0.0; 3] }
}

fn write_tex(gpu: &GpuRenderer, texture: &wgpu::Texture, w: u32, h: u32, rgba: &[u8]) {
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
}

/// `fs_grade` on one premultiplied colour.
fn grade_color(c: [f32; 4], desat: f32, dim: f32, dc: [f32; 4]) -> [f32; 4] {
    let mut rgb = [c[0], c[1], c[2]];
    if desat > 1e-4 {
        let l = rgb[0] * 0.3 + rgb[1] * 0.59 + rgb[2] * 0.11;
        for v in &mut rgb {
            *v += (l - *v) * desat.clamp(0.0, 1.0);
        }
    }
    if dim > 1e-4 {
        for (k, v) in rgb.iter_mut().enumerate() {
            *v += (dc[k] * c[3] - *v) * dim.clamp(0.0, 1.0);
        }
    }
    [rgb[0], rgb[1], rgb[2], c[3]]
}

fn still_comp(w: u32, h: u32, weight: f32) -> CompU {
    CompU { l: [0.0; 4], tv: [0.0; 4], params: [w as f32, h as f32, 0.0, 1.0], extra: [weight, 0.0, 0.0, 0.0] }
}

pub fn premultiply(rgba: &mut [u8]) {
    for px in rgba.chunks_exact_mut(4) {
        let a = px[3] as u32;
        if a == 255 {
            continue;
        }
        px[0] = ((px[0] as u32 * a + 127) / 255) as u8;
        px[1] = ((px[1] as u32 * a + 127) / 255) as u8;
        px[2] = ((px[2] as u32 * a + 127) / 255) as u8;
    }
}

fn cover_uv(sw: f32, sh: f32, dw: f32, dh: f32) -> [f32; 4] {
    let sa = sw / sh.max(1.0);
    let da = dw / dh.max(1e-3);
    if sa > da {
        let keep = da / sa;
        let m = (1.0 - keep) * 0.5;
        [m, 0.0, 1.0 - m, 1.0]
    } else {
        let keep = sa / da;
        let m = (1.0 - keep) * 0.5;
        [0.0, m, 1.0, 1.0 - m]
    }
}

// ---------------------------------------------------------------------------------------------
// Rasterising node textures
// ---------------------------------------------------------------------------------------------

struct Rasterizer<'a> {
    assets: &'a Path,
    fonts: FontStore,
    swash: SwashCache,
    ui: UiRasterizer,
    usvg_opts: Option<resvg::usvg::Options<'static>>,
    canvas_w: u32,
    canvas_h: u32,
}

impl<'a> Rasterizer<'a> {
    fn svg_opts(&mut self) -> &resvg::usvg::Options<'static> {
        if self.usvg_opts.is_none() {
            let mut o = resvg::usvg::Options::default();
            o.resources_dir = Some(self.assets.to_path_buf());
            o.fontdb_mut().load_system_fonts();
            let fonts_dir = self.assets.join("fonts");
            if fonts_dir.is_dir() {
                o.fontdb_mut().load_fonts_dir(&fonts_dir);
            }
            self.usvg_opts = Some(o);
        }
        self.usvg_opts.as_ref().unwrap()
    }

    /// Premultiplied RGBA for a node, plus text placement.
    fn node_texture(&mut self, node: &crate::graph::Node, scale: f32) -> Result<Option<(u32, u32, Vec<u8>, Option<[f32; 4]>)>> {
        let s = scale.clamp(0.05, 4.0);
        let (bw, bh) = (node.width, node.height);
        let px = |v: f32| ((v * s).ceil() as u32).clamp(1, 8192);
        Ok(match &node.kind {
            NodeKind::Text(spec) => {
                let r = rasterize_text(&mut self.fonts, &mut self.swash, spec, bw, s);
                Some((r.width, r.height, r.rgba, Some(r.local)))
            }
            NodeKind::Rect { color, gradient, stroke } => {
                let (w, h) = (px(bw), px(bh));
                let mut pix = tiny_skia::Pixmap::new(w, h).context("rect pixmap")?;
                let path = rounded_rect(0.0, 0.0, w as f32, h as f32, node.corner_radius * s);
                fill_and_stroke(&mut pix, path, *color, gradient.as_ref(), stroke.as_ref(), s);
                Some((w, h, pix.take(), None))
            }
            NodeKind::Ellipse { color, gradient, stroke } => {
                let (w, h) = (px(bw), px(bh));
                let mut pix = tiny_skia::Pixmap::new(w, h).context("ellipse pixmap")?;
                let path = tiny_skia::Rect::from_xywh(0.0, 0.0, w as f32, h as f32)
                    .and_then(|r| tiny_skia::PathBuilder::from_oval(r));
                fill_and_stroke(&mut pix, path, *color, gradient.as_ref(), stroke.as_ref(), s);
                Some((w, h, pix.take(), None))
            }
            NodeKind::Polygon { points, color } => {
                let (w, h) = (px(bw), px(bh));
                let mut pix = tiny_skia::Pixmap::new(w, h).context("polygon pixmap")?;
                let mut pb = tiny_skia::PathBuilder::new();
                for (i, p) in points.iter().enumerate() {
                    if i == 0 {
                        pb.move_to(p[0] * s, p[1] * s);
                    } else {
                        pb.line_to(p[0] * s, p[1] * s);
                    }
                }
                pb.close();
                fill_and_stroke(&mut pix, pb.finish(), *color, None, None, s);
                Some((w, h, pix.take(), None))
            }
            NodeKind::Svg { src, data } => {
                let bytes = match (src, data) {
                    (Some(p), _) => std::fs::read(self.assets.join(p)).with_context(|| format!("failed to read svg {p}"))?,
                    (None, Some(d)) => d.as_bytes().to_vec(),
                    _ => return Ok(None),
                };
                let tree = resvg::usvg::Tree::from_data(&bytes, self.svg_opts()).context("failed to parse svg")?;
                let size = tree.size();
                let (w, h) = (
                    px(if bw > 0.0 { bw } else { size.width() }),
                    px(if bh > 0.0 { bh } else { size.height() }),
                );
                let mut pix = tiny_skia::Pixmap::new(w, h).context("svg pixmap")?;
                let xf = tiny_skia::Transform::from_scale(w as f32 / size.width(), h as f32 / size.height());
                resvg::render(&tree, xf, &mut pix.as_mut());
                Some((w, h, pix.take(), None))
            }
            NodeKind::IgReel { tile, chrome } => {
                let (w, h) = (bw.round().max(1.0) as u32, bh.round().max(1.0) as u32);
                let mut rgba = self.ui.render_reel_overlay(&mut self.fonts, tile, *chrome, w, h, self.assets);
                premultiply(&mut rgba);
                Some((w, h, rgba, None))
            }
            NodeKind::IgFixed { nav_top, profile_poster } => {
                let mut rgba = self.ui.render_ig_fixed(
                    &mut self.fonts,
                    self.canvas_w,
                    self.canvas_h,
                    *nav_top,
                    &self.assets.join(profile_poster),
                );
                premultiply(&mut rgba);
                Some((self.canvas_w, self.canvas_h, rgba, None))
            }
            _ => None,
        })
    }

    fn image(&self, rel: &str) -> Result<(u32, u32, Vec<u8>)> {
        let path = self.assets.join(rel);
        let img = image::open(&path)
            .with_context(|| format!("failed to load image {}", path.display()))?
            .to_rgba8();
        let (w, h) = img.dimensions();
        let mut raw = img.into_raw();
        premultiply(&mut raw);
        Ok((w, h, raw))
    }
}

fn fill_and_stroke(
    pix: &mut tiny_skia::Pixmap,
    path: Option<tiny_skia::Path>,
    color: crate::graph::Rgba,
    gradient: Option<&crate::graph::Gradient>,
    stroke: Option<&crate::graph::Stroke>,
    s: f32,
) {
    let Some(path) = path else {
        return;
    };
    let (w, h) = (pix.width() as f32, pix.height() as f32);
    let mut paint = tiny_skia::Paint { anti_alias: true, ..Default::default() };
    let tc = |c: crate::graph::Rgba| tiny_skia::Color::from_rgba(c.0[0], c.0[1], c.0[2], c.0[3]).unwrap_or(tiny_skia::Color::BLACK);
    match gradient {
        Some(g) if g.stops.len() >= 2 => {
            let stops: Vec<tiny_skia::GradientStop> =
                g.stops.iter().map(|(o, c)| tiny_skia::GradientStop::new(*o, tc(*c))).collect();
            let shader = if g.radial {
                let c = tiny_skia::Point::from_xy(w * 0.5, h * 0.5);
                tiny_skia::RadialGradient::new(c, c, (w * w + h * h).sqrt() * 0.5, stops, tiny_skia::SpreadMode::Pad, tiny_skia::Transform::identity())
            } else {
                let a = g.angle.to_radians();
                let (dx, dy) = (a.sin(), -a.cos());
                let len = (w * dx).abs() + (h * dy).abs();
                let (cx, cy) = (w * 0.5, h * 0.5);
                tiny_skia::LinearGradient::new(
                    tiny_skia::Point::from_xy(cx - dx * len * 0.5, cy - dy * len * 0.5),
                    tiny_skia::Point::from_xy(cx + dx * len * 0.5, cy + dy * len * 0.5),
                    stops,
                    tiny_skia::SpreadMode::Pad,
                    tiny_skia::Transform::identity(),
                )
            };
            if let Some(sh) = shader {
                paint.shader = sh;
            }
        }
        _ => paint.set_color(tc(color)),
    }
    pix.fill_path(&path, &paint, tiny_skia::FillRule::Winding, tiny_skia::Transform::identity(), None);
    if let Some(st) = stroke {
        let mut sp = tiny_skia::Paint { anti_alias: true, ..Default::default() };
        sp.set_color(tc(st.color));
        let stroke = tiny_skia::Stroke { width: st.width * s, ..Default::default() };
        pix.stroke_path(&path, &sp, &stroke, tiny_skia::Transform::identity(), None);
    }
}

// ---------------------------------------------------------------------------------------------
// The render loop
// ---------------------------------------------------------------------------------------------

fn tex_key_for(item: &DrawItem, flat: &FlatScene) -> Option<TexKey> {
    match item.source {
        DrawSource::Solid => None,
        DrawSource::Video(i) => Some(TexKey::Video(i)),
        DrawSource::Static(i) => match &flat.nodes[i].node.kind {
            NodeKind::Image { src, .. } => Some(TexKey::Image(src.clone())),
            _ => Some(TexKey::Node(i)),
        },
    }
}

fn is_cullable(item: &DrawItem, flat: &FlatScene) -> bool {
    !matches!(flat.nodes[item.node].node.kind, NodeKind::Text(_) | NodeKind::IgFixed { .. })
}

fn on_screen(item: &DrawItem, rect: [f32; 4], w: f32, h: f32) -> bool {
    let bb = item.xf.bbox(rect);
    let m = item.blur * 3.0 + 2.0;
    let vis = bb[2] > -m && bb[0] < w + m && bb[3] > -m && bb[1] < h + m;
    if !vis {
        return false;
    }
    if let Some(c) = &item.clip {
        return bb[2] > c.bbox[0] - m && bb[0] < c.bbox[2] + m && bb[3] > c.bbox[1] - m && bb[1] < c.bbox[3] + m;
    }
    true
}

/// Which fragment shader draws this instance. Mirrors the per-pixel choices the shader would
/// make: an affine quad has the same texel footprint everywhere, so the CPU can tell up front
/// whether one bilinear sample is enough.
fn variant(inst: &Inst, tex: Option<&Tex>) -> u8 {
    let mode = (inst.params[0] + 0.5) as i32;
    let Some(t) = tex else {
        return V_SOLID;
    };
    match mode {
        0 => return V_SOLID,
        3 => return V_BLUR,
        _ => {}
    }
    let [a, b, c, d] = inst.m;
    let det = a * d - b * c;
    let multi = if det.abs() < 1e-12 {
        true
    } else {
        // d(local)/d(screen x) and d(local)/d(screen y)
        let (lxx, lxy) = (d / det, -b / det);
        let (lyx, lyy) = (-c / det, a / det);
        let (su, sv) = if mode == 2 {
            (1.0 / inst.uv[0].max(1e-3), 1.0 / inst.uv[1].max(1e-3))
        } else {
            ((inst.uv[2] - inst.uv[0]) / inst.rect[2].max(1e-6), (inst.uv[3] - inst.uv[1]) / inst.rect[3].max(1e-6))
        };
        let (tw, th) = (t.w as f32, t.h as f32);
        let fx = ((su * lxx * tw).powi(2) + (sv * lxy * th).powi(2)).sqrt();
        let fy = ((su * lyx * tw).powi(2) + (sv * lyy * th).powi(2)).sqrt();
        fx.max(fy) > 1.0 + 1e-3
    };
    match (mode, multi) {
        (2, false) => V_TILE1,
        (2, true) => V_TILEN,
        (_, false) if inst.ex[0] > 0.5 => V_YUV1,
        (_, false) => V_TEX1,
        (_, true) => V_TEXN,
    }
}

fn build_inst(item: &DrawItem, tex: Option<&Tex>) -> Option<Inst> {
    let mut rect = item.rect;
    let (mut mode, mut uv) = (0.0f32, [0.0, 0.0, 1.0, 1.0]);
    if let Some(t) = tex {
        if let Some(l) = t.local {
            rect = l;
        }
        mode = 1.0;
        match item.uv {
            UvMode::Stretch(u) => uv = u,
            UvMode::Tile { tile, offset } => {
                mode = 2.0;
                uv = [tile[0], tile[1], offset[0], offset[1]];
            }
            UvMode::Fit(Fit::Tile) => {
                mode = 2.0;
                uv = [t.w as f32, t.h as f32, 0.0, 0.0];
            }
            UvMode::Fit(Fit::Fill) => {}
            UvMode::Fit(Fit::Cover) => uv = cover_uv(t.w as f32, t.h as f32, rect[2], rect[3]),
            UvMode::Fit(Fit::Contain) => {
                let k = (rect[2] / t.w as f32).min(rect[3] / t.h as f32);
                let (cw, ch) = (t.w as f32 * k, t.h as f32 * k);
                rect = [rect[0] + (rect[2] - cw) * 0.5, rect[1] + (rect[3] - ch) * 0.5, cw, ch];
            }
        }
    }
    if rect[2] <= 0.0 || rect[3] <= 0.0 {
        return None;
    }
    let (sx, sy) = item.xf.scale_xy();
    let (sx, sy) = (sx.max(1e-6), sy.max(1e-6));
    let mut pad = [1.0 / sx, 1.0 / sy];
    let mut sigma = [0.0f32, 0.0];
    if item.blur > 0.05 && mode == 1.0 {
        mode = 3.0;
        sigma = [
            item.blur / (rect[2] * sx) * (uv[2] - uv[0]),
            item.blur / (rect[3] * sy) * (uv[3] - uv[1]),
        ];
        pad = [pad[0] + item.blur * 2.5 / sx, pad[1] + item.blur * 2.5 / sy];
    }
    let xf: Affine = item.xf;
    let (cm, ct, cr) = match &item.clip {
        Some(c) => (
            [c.inv.a, c.inv.b, c.inv.c, c.inv.d],
            [c.inv.e, c.inv.f, c.radius, 1.0],
            c.rect,
        ),
        None => ([1.0, 0.0, 0.0, 1.0], [0.0; 4], [0.0; 4]),
    };
    Some(Inst {
        m: [xf.a, xf.b, xf.c, xf.d],
        t: [xf.e, xf.f, pad[0], pad[1]],
        rect,
        uv,
        color: item.color,
        params: [mode, item.radius, sigma[0], sigma[1]],
        cm,
        ct,
        cr,
        ex: match tex {
            Some(t) if mode != 2.0 => [t.yuv[0], t.yuv[1], t.yuv[2], 0.0],
            _ => [0.0; 4],
        },
        gd: [0.0; 4],
    })
}

pub fn render_graph(scene: &GraphScene, assets_dir: &Path, out_path: &Path, opts: &RenderOptions) -> Result<()> {
    let t_start = Instant::now();
    let total = scene.total_frames();
    let fps = scene.fps as f64;
    let (cw, ch) = (scene.width as f32, scene.height as f32);
    let gpu = GpuRenderer::new(scene.width, scene.height)?;
    if !opts.json {
        println!(
            "[sprocket] GPU: {} ({}) | graph scene {}x{} @ {}fps ({} frames, {} nodes)",
            gpu.adapter_name,
            gpu.backend_name,
            scene.width,
            scene.height,
            scene.fps,
            total,
            scene.node_count()
        );
    }
    let nv12_out = std::env::var_os("SPROCKET_RGBA_OUT").is_none();
    let planar_in = std::env::var_os("SPROCKET_RGBA_DECODE").is_none();
    let mut gg = GraphGpu::new(&gpu, scene.width, scene.height, nv12_out);

    let mut fonts = FontStore::load(assets_dir)?;
    for f in &scene.fonts {
        let p = assets_dir.join(f);
        let bytes = std::fs::read(&p).with_context(|| format!("failed to read font {}", p.display()))?;
        let data = match p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
            Some("woff2") => wuff::decompress_woff2(&bytes).ok().unwrap_or_default(),
            Some("woff") => wuff::decompress_woff1(&bytes).ok().unwrap_or_default(),
            _ => bytes,
        };
        fonts.font_system.db_mut().load_font_data(data);
    }
    let mut raster = Rasterizer {
        assets: assets_dir,
        fonts,
        swash: SwashCache::new(),
        ui: UiRasterizer::new(),
        usvg_opts: None,
        canvas_w: scene.width,
        canvas_h: scene.height,
    };

    let flat = FlatScene::new(scene);
    let ev = Evaluator::new(&flat);
    let shutter = (scene.motion_blur.shutter_angle / 360.0) as f64 / fps;
    let blur_on = opts.motion_blur && scene.motion_blur.enabled;

    // Track nodes for velocity blur
    let mut track_nodes: HashMap<usize, usize> = HashMap::new();
    for (li, l) in scene.layers.iter().enumerate() {
        if let Layer::Nodes { motion_blur: LayerBlur::Track { node }, .. } = l {
            let idx = *flat
                .by_id
                .get(node)
                .with_context(|| format!("motion_blur track node {node:?} not found"))?;
            track_nodes.insert(li, idx);
        }
    }

    // 1. Usage pass: when each texture is first and last needed, and how large it gets.
    let mut usage = Usage::default();
    // Videos drawn tiled need an RGBA copy (the repeat sampler can't read the chroma planes).
    let mut tile_videos: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut items: Vec<DrawItem> = Vec::new();
    for f in 0..total {
        let t = f as f64 / fps;
        for (li, l) in scene.layers.iter().enumerate() {
            if !matches!(l, Layer::Nodes { .. }) {
                continue;
            }
            items.clear();
            ev.layer_items(li, t, &mut items);
            for it in &items {
                if is_cullable(it, &flat) && !on_screen(it, it.rect, cw, ch) {
                    continue;
                }
                if let Some(k) = tex_key_for(it, &flat) {
                    if let (TexKey::Video(i), UvMode::Tile { .. } | UvMode::Fit(Fit::Tile)) = (&k, &it.uv) {
                        tile_videos.insert(*i);
                    }
                    usage.mark(k, f);
                }
                if let DrawSource::Static(i) = it.source {
                    let (sx, sy) = it.xf.scale_xy();
                    let e = usage.max_scale.entry(i).or_insert(0.0);
                    *e = e.max(sx.max(sy));
                }
            }
        }
    }

    // 2. Video windows
    let mut specs = Vec::new();
    for (k, first) in &usage.first {
        if let TexKey::Video(i) = k {
            let last = usage.last[k];
            if let NodeKind::Video { src, start, media_start, .. } = &flat.nodes[*i].node.kind {
                let first = first.saturating_sub(1);
                specs.push(WindowSpec {
                    key: format!("n{i}"),
                    path: assets_dir.join(src),
                    first_frame: first,
                    last_frame: (last + 1).min(total.saturating_sub(1)),
                    start_sec: first as f64 / fps - start + media_start,
                });
            }
        }
    }
    let video_count = specs.len();
    let mut clips = ClipPool::from_windows(scene.fps, opts.max_decoders.max(1), specs, planar_in);

    let audio_path: Option<PathBuf> = scene.audio.as_ref().map(|a| assets_dir.join(a));
    let encoder = VideoEncoder::start(
        scene.width,
        scene.height,
        scene.fps,
        audio_path.as_deref(),
        out_path,
        opts.encoder,
        gg.nv12_out(),
    )?;
    if !opts.json {
        println!(
            "[sprocket] Encoder: {} | Audio: {} | {} video windows",
            encoder.codec_name,
            audio_path.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "none".into()),
            video_count
        );
    }
    let init_ms = t_start.elapsed().as_millis();
    let t_loop = Instant::now();

    let mut textures: HashMap<TexKey, Tex> = HashMap::new();
    // Per video, RING sets of planes used in turn, so an upload never overwrites planes a frame
    // still in flight is reading.
    let mut yuv: HashMap<usize, (usize, Vec<Option<YuvPlanes>>)> = HashMap::new();
    let mut peak_textures = 0usize;
    let mut peak_decoders = 0usize;
    let bg = scene.background.premul(1.0);
    let fold_grades = std::env::var_os("SPROCKET_NO_GRADE_FOLD").is_none();
    let (mut t_build, mut t_gpu, mut t_send, mut t_raster) = (0f64, 0f64, 0f64, 0f64);

    for f in 0..total {
        let t = f as f64 / fps;
        let tb = Instant::now();
        clips.prepare_frame(f)?;
        peak_decoders = peak_decoders.max(clips.active_count());

        // Release textures that are done for good.
        textures.retain(|k, _| match usage.last.get(k) {
            Some(last) => *last + 1 >= f,
            None => matches!(k, TexKey::Image(_)),
        });
        yuv.retain(|i, _| textures.contains_key(&TexKey::Video(*i)) || usage.last.get(&TexKey::Video(*i)).is_some_and(|l| *l + 1 >= f));
        let mut converts: Vec<(usize, usize)> = Vec::new();
        let mut frame_bg = bg;
        let mut folded = false;

        let mut insts: Vec<Inst> = Vec::new();
        let mut passes: Vec<Pass> = Vec::new();
        let mut uploaded_video: Vec<usize> = Vec::new();

        for (li, layer) in scene.layers.iter().enumerate() {
            match layer {
                Layer::Grade { desaturate, dim, dim_color } => {
                    let d = desaturate.as_ref().map(|v| v.eval(t)).unwrap_or(0.0);
                    let m = dim.as_ref().map(|v| v.eval(t)).unwrap_or(0.0);
                    if d > 1e-4 || m > 1e-4 {
                        // Fold the grade into the instances below it when they all draw straight
                        // onto the canvas: saves a full-screen pass. Layer targets (motion blur)
                        // or an earlier fold keep the separate pass.
                        if fold_grades && !folded && passes.iter().all(|p| matches!(p, Pass::Direct(_))) {
                            let dc = dim_color.0;
                            for inst in insts.iter_mut() {
                                inst.ex[3] = d.clamp(0.0, 1.0);
                                inst.gd = [dc[0], dc[1], dc[2], m.clamp(0.0, 1.0)];
                            }
                            frame_bg = grade_color(frame_bg, d, m, dc);
                            folded = true;
                        } else {
                            passes.push(Pass::Grade(GradeU { params: [d, m, 0.0, 0.0], dim: dim_color.0 }));
                        }
                    }
                }
                Layer::Nodes { motion_blur, .. } => {
                    let times: Vec<f64> = match (blur_on, motion_blur) {
                        (true, LayerBlur::Accumulate { samples }) => {
                            let n = samples.unwrap_or(scene.motion_blur.samples).clamp(1, 64) as usize;
                            (0..n).map(|s| (t + ((s as f64 + 0.5) / n as f64 - 0.5) * shutter).max(0.0)).collect()
                        }
                        _ => vec![t],
                    };
                    let mut sub_batches = Vec::new();
                    for &ts in &times {
                        items.clear();
                        ev.layer_items(li, ts, &mut items);
                        let mut batches: Vec<Batch> = Vec::new();
                        for it in &items {
                            // Skip off-screen items before touching textures.
                            if is_cullable(it, &flat) && !on_screen(it, it.rect, cw, ch) {
                                continue;
                            }
                            let key = tex_key_for(it, &flat);
                            // Make sure the texture exists.
                            let key = match key {
                                Some(TexKey::Video(i)) => {
                                    let vkey = TexKey::Video(i);
                                    if !uploaded_video.contains(&i) {
                                        if let Some(vf) = clips.video_frame(&format!("n{i}"), f) {
                                            let (w, h) = (vf.width, vf.height);
                                            if vf.fmt == PixFmt::Rgba {
                                                match textures.get(&vkey) {
                                                    Some(tx) if tx.w == w && tx.h == h => gg.write(&tx.texture, w, h, vf.data),
                                                    _ => {
                                                        let tx = gg.upload(w, h, vf.data, None);
                                                        textures.insert(vkey.clone(), tx);
                                                    }
                                                }
                                            } else {
                                                let ring = yuv.entry(i).or_insert_with(|| (0, (0..RING).map(|_| None).collect()));
                                                let set = ring.0;
                                                ring.0 = (set + 1) % RING;
                                                let planes = &mut ring.1[set];
                                                if tile_videos.contains(&i) {
                                                    let mut rgb = textures.remove(&vkey);
                                                    gg.upload_yuv(&vf, planes, Some(&mut rgb));
                                                    if let Some(t) = rgb {
                                                        textures.insert(vkey.clone(), t);
                                                    }
                                                    converts.push((i, set));
                                                } else if let Some(t) = gg.upload_yuv(&vf, planes, None) {
                                                    textures.insert(vkey.clone(), t);
                                                }
                                            }
                                            uploaded_video.push(i);
                                        }
                                    }
                                    if textures.contains_key(&vkey) {
                                        Some(vkey)
                                    } else if let NodeKind::Video { poster: Some(p), .. } = &flat.nodes[i].node.kind {
                                        let pk = TexKey::Image(p.clone());
                                        if !textures.contains_key(&pk) {
                                            let (w, h, rgba) = raster.image(p)?;
                                            textures.insert(pk.clone(), gg.upload(w, h, &rgba, None));
                                        }
                                        Some(pk)
                                    } else {
                                        continue;
                                    }
                                }
                                Some(TexKey::Image(src)) => {
                                    let k = TexKey::Image(src.clone());
                                    if !textures.contains_key(&k) {
                                        let (w, h, rgba) = raster.image(&src)?;
                                        textures.insert(k.clone(), gg.upload(w, h, &rgba, None));
                                    }
                                    Some(k)
                                }
                                Some(TexKey::Node(i)) => {
                                    let k = TexKey::Node(i);
                                    if !textures.contains_key(&k) {
                                        let node = flat.nodes[i].node;
                                        let scale = node
                                            .raster_scale
                                            .unwrap_or_else(|| usage.max_scale.get(&i).copied().unwrap_or(1.0).clamp(0.1, 2.0));
                                        let tr = Instant::now();
                                        let made = raster.node_texture(node, scale)?;
                                        t_raster += tr.elapsed().as_secs_f64();
                                        if std::env::var_os("SPROCKET_DEBUG").is_some() {
                                            eprintln!(
                                                "[raster] f{} node {} {:?} scale {:.2} {:.1}ms",
                                                f,
                                                i,
                                                node.id,
                                                scale,
                                                tr.elapsed().as_secs_f64() * 1000.0
                                            );
                                        }
                                        match made {
                                            Some((w, h, rgba, local)) => {
                                                textures.insert(k.clone(), gg.upload(w, h, &rgba, local));
                                            }
                                            None => continue,
                                        }
                                    }
                                    Some(k)
                                }
                                None => None,
                            };
                            let tex = key.as_ref().and_then(|k| textures.get(k));
                            let Some(inst) = build_inst(it, tex) else {
                                continue;
                            };
                            if !on_screen(it, inst.rect, cw, ch) {
                                continue;
                            }
                            let v = variant(&inst, tex);
                            let idx = insts.len() as u32;
                            insts.push(inst);
                            match batches.last_mut() {
                                Some(b) if b.2 == key && b.3 == v && b.1 == idx => b.1 = idx + 1,
                                _ => batches.push((idx, idx + 1, key, v)),
                            }
                        }
                        sub_batches.push(batches);
                    }
                    if times.len() > 1 {
                        passes.push(Pass::Accumulate(sub_batches));
                    } else {
                        let batches = sub_batches.pop().unwrap_or_default();
                        match (blur_on, track_nodes.get(&li)) {
                            (true, Some(&node)) => {
                                let mf = motion_field(&ev, node, t);
                                let cu = CompU {
                                    l: mf.l,
                                    tv: [mf.t0[0], mf.t0[1], mf.v[0], mf.v[1]],
                                    params: [cw, ch, shutter as f32, scene.motion_blur.samples as f32],
                                    extra: [1.0, 0.0, 0.0, 0.0],
                                };
                                passes.push(Pass::Blurred(batches, cu));
                            }
                            _ => passes.push(Pass::Direct(batches)),
                        }
                    }
                }
            }
        }
        peak_textures = peak_textures.max(textures.len());

        t_build += tb.elapsed().as_secs_f64();
        let tg = Instant::now();
        let conv: Vec<(&YuvPlanes, &Tex)> = converts
            .iter()
            .filter_map(|(i, set)| Some((yuv.get(i)?.1[*set].as_ref()?, textures.get(&TexKey::Video(*i))?)))
            .collect();
        gg.submit(&insts, &passes, frame_bg, &textures, &conv)?;
        drop(conv);
        while let Some(frame) = gg.pop(RING - 1)? {
            let ts = Instant::now();
            encoder.send_frame(frame)?;
            t_send += ts.elapsed().as_secs_f64();
        }
        t_gpu += tg.elapsed().as_secs_f64();
        if !opts.json && f % 60 == 0 {
            println!("[sprocket] frame {}/{} ({} quads, {} textures)", f, total, insts.len(), textures.len());
        }
    }

    while let Some(frame) = gg.pop(0)? {
        encoder.send_frame(frame)?;
    }
    let codec = encoder.codec_name;
    encoder.finish()?;
    let render_s = t_loop.elapsed().as_secs_f64();
    let total_s = t_start.elapsed().as_secs_f64();
    let fps_eff = total as f64 / render_s.max(0.001);
    let bytes = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    if opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "ok": true,
                "format": "graph",
                "id": scene.id,
                "out": out_path.display().to_string(),
                "bytes": bytes,
                "width": scene.width,
                "height": scene.height,
                "fps": scene.fps,
                "frames": total,
                "duration": scene.duration,
                "nodes": scene.node_count(),
                "gpu": gpu.adapter_name,
                "backend": gpu.backend_name,
                "encoder": codec,
                "init_ms": init_ms,
                "render_s": (render_s * 100.0).round() / 100.0,
                "total_s": (total_s * 100.0).round() / 100.0,
                "render_fps": (fps_eff * 10.0).round() / 10.0,
                "peak_decoders": peak_decoders,
                "peak_textures": peak_textures,
                "timings_s": {
                    "build": (t_build * 100.0).round() / 100.0,
                    "raster": (t_raster * 100.0).round() / 100.0,
                    "gpu_readback": (t_gpu * 100.0).round() / 100.0,
                    "encode_send": (t_send * 100.0).round() / 100.0,
                },
            }))?
        );
    } else {
        println!(
            "[sprocket] Done: {} | total {:.2}s (init {}ms, render {:.2}s, {:.1} fps) | peak decoders {} | peak textures {}",
            out_path.display(),
            total_s,
            init_ms,
            render_s,
            fps_eff,
            peak_decoders,
            peak_textures
        );
    }
    Ok(())
}
