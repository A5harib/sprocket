// Graph scene shaders. Everything is premultiplied alpha.
//
// 1. Instanced quads: any 2D affine transform, rounded corners, a rounded clip in another
//    node's space, anti-aliased edges, stretch / tiled sampling with footprint supersampling,
//    and an optional gaussian blur (CSS filter: blur).
// 2. Layer composite with motion blur along a velocity field v(q) = L (q - t0) + v.
// 3. Grade: desaturate (CSS mix-blend-mode: saturation with grey) and dim.

struct Globals {
    canvas: vec4<f32>,
};

struct Inst {
    m: vec4<f32>,      // a b c d
    t: vec4<f32>,      // e f pad_x pad_y (local units)
    rect: vec4<f32>,   // local x y w h
    uv: vec4<f32>,     // stretch: u0 v0 u1 v1 | tile: tile_w tile_h off_x off_y
    color: vec4<f32>,  // premultiplied multiplier
    params: vec4<f32>, // mode, corner radius, blur sigma u, blur sigma v
    cm: vec4<f32>,     // clip inverse a b c d
    ct: vec4<f32>,     // clip inverse e f, clip radius, has clip
    cr: vec4<f32>,     // clip rect x y w h
    ex: vec4<f32>,     // source: 0 rgba, 1 yuv limited, 2 yuv full | kr | kb | grade desaturate
    gd: vec4<f32>,     // grade dim colour rgb, dim amount
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<storage, read> insts: array<Inst>;
@group(0) @binding(2) var samp_clamp: sampler;
@group(0) @binding(3) var samp_repeat: sampler;
@group(1) @binding(0) var tex: texture_2d<f32>;
// The same texture again, for the repeat sampler: OpenGL pairs each texture with one sampler.
@group(1) @binding(1) var tex_r: texture_2d<f32>;
// Chroma planes when the source is planar video (otherwise the main texture again, unused).
@group(1) @binding(2) var tex_u: texture_2d<f32>;
@group(1) @binding(3) var tex_v: texture_2d<f32>;

// Instance data travels as flat varyings: reading the storage buffer once per vertex instead of
// once per pixel is much cheaper on integrated GPUs.
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) cq: vec2<f32>,
    @location(3) @interpolate(flat) color: vec4<f32>,
    @location(4) @interpolate(flat) params: vec4<f32>,
    @location(5) @interpolate(flat) size: vec4<f32>,  // rect w h, clip radius, has clip
    @location(6) @interpolate(flat) crect: vec4<f32>,
    @location(7) @interpolate(flat) ex: vec4<f32>,
    @location(8) @interpolate(flat) gd: vec4<f32>,
};

fn corner(vid: u32) -> vec2<f32> {
    var c = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    return c[vid];
}

@vertex
fn vs_inst(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VOut {
    let it = insts[iid];
    let c = corner(vid);
    let pad = it.t.zw;
    let lo = it.rect.xy - pad;
    let size = it.rect.zw + pad * 2.0;
    let local = lo + c * size;
    let screen = vec2<f32>(
        it.m.x * local.x + it.m.z * local.y + it.t.x,
        it.m.y * local.x + it.m.w * local.y + it.t.y,
    );
    let rel = (local - it.rect.xy) / max(it.rect.zw, vec2<f32>(1e-6));
    var uv: vec2<f32>;
    let mode = i32(it.params.x + 0.5);
    if (mode == 2) {
        uv = (local - it.rect.xy + it.uv.zw) / max(it.uv.xy, vec2<f32>(1e-3));
    } else {
        uv = mix(it.uv.xy, it.uv.zw, rel);
    }
    var o: VOut;
    o.pos = vec4<f32>(screen.x / g.canvas.x * 2.0 - 1.0, 1.0 - screen.y / g.canvas.y * 2.0, 0.0, 1.0);
    o.local = local - it.rect.xy;
    o.uv = uv;
    // The clip lives in another node's space: an affine map of the screen position, so it
    // interpolates exactly.
    o.cq = vec2<f32>(it.cm.x * screen.x + it.cm.z * screen.y + it.ct.x, it.cm.y * screen.x + it.cm.w * screen.y + it.ct.y);
    o.color = it.color;
    o.params = it.params;
    o.size = vec4<f32>(it.rect.zw, it.ct.z, it.ct.w);
    o.crect = it.cr;
    o.ex = it.ex;
    o.gd = it.gd;
    return o;
}

// Coverage of a (rounded) rect [0,size] at p, anti-aliased using local-units-per-pixel `fw`.
fn rect_cov(p: vec2<f32>, size: vec2<f32>, radius: f32, fw: vec2<f32>) -> f32 {
    let hs = size * 0.5;
    let fwc = max(fw, vec2<f32>(1e-6));
    if (radius <= 0.0) {
        let q = abs(p - hs) - hs;
        let d = q / fwc;
        return clamp(0.5 - d.x, 0.0, 1.0) * clamp(0.5 - d.y, 0.0, 1.0);
    }
    let r = min(radius, min(hs.x, hs.y));
    let q = abs(p - hs) - (hs - vec2<f32>(r));
    let dist = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    let lpp = 0.5 * (fwc.x + fwc.y);
    return clamp(0.5 - dist / lpp, 0.0, 1.0);
}

// Planar video: sample Y, U and V and convert with the clip's own matrix and range.
fn yuv_rgb(y0: f32, u0: f32, v0: f32, ex: vec4<f32>) -> vec4<f32> {
    let kr = ex.y;
    let kb = ex.z;
    var y = (y0 * 255.0 - 16.0) / 219.0;
    var u = (u0 * 255.0 - 128.0) / 224.0;
    var v = (v0 * 255.0 - 128.0) / 224.0;
    if (ex.x > 1.5) {
        y = y0;
        u = u0 - 128.0 / 255.0;
        v = v0 - 128.0 / 255.0;
    }
    let r = y + 2.0 * (1.0 - kr) * v;
    let b = y + 2.0 * (1.0 - kb) * u;
    let gc = (y - kr * r - kb * b) / (1.0 - kr - kb);
    return vec4<f32>(clamp(vec3<f32>(r, gc, b), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

fn fetch_yuv(uv: vec2<f32>, ex: vec4<f32>) -> vec4<f32> {
    return yuv_rgb(
        textureSampleLevel(tex, samp_clamp, uv, 0.0).r,
        textureSampleLevel(tex_u, samp_clamp, uv, 0.0).r,
        textureSampleLevel(tex_v, samp_clamp, uv, 0.0).r,
        ex,
    );
}

fn fetch(uv: vec2<f32>, ex: vec4<f32>) -> vec4<f32> {
    if (ex.x > 0.5) {
        return fetch_yuv(uv, ex);
    }
    return textureSampleLevel(tex, samp_clamp, uv, 0.0);
}

fn sample_footprint(uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, tile: bool, ex: vec4<f32>) -> vec4<f32> {
    let dims = vec2<f32>(textureDimensions(tex, 0));
    let fp = max(length(dx * dims), length(dy * dims));
    if (fp <= 1.0) {
        if (tile) {
            return textureSampleLevel(tex_r, samp_repeat, uv, 0.0);
        }
        return fetch(uv, ex);
    }
    let n = clamp(i32(ceil(fp)), 1, 4);
    let nf = f32(n);
    var acc = vec4<f32>(0.0);
    for (var i = 0; i < n; i = i + 1) {
        for (var j = 0; j < n; j = j + 1) {
            let off = ((f32(i) + 0.5) / nf - 0.5) * dx + ((f32(j) + 0.5) / nf - 0.5) * dy;
            if (tile) {
                acc = acc + textureSampleLevel(tex_r, samp_repeat, uv + off, 0.0);
            } else {
                acc = acc + fetch(uv + off, ex);
            }
        }
    }
    return acc / (nf * nf);
}

fn sample_blur(uv: vec2<f32>, sigma: vec2<f32>, ex: vec4<f32>) -> vec4<f32> {
    // 48 taps on a golden-angle spiral out to 2.5 sigma, gaussian weighted, plus the centre.
    var acc = fetch(uv, ex);
    var wsum = 1.0;
    let taps = 48;
    for (var k = 0; k < taps; k = k + 1) {
        let fk = f32(k) + 0.5;
        let r = sqrt(fk / f32(taps)) * 2.5;
        let a = fk * 2.39996323;
        let off = vec2<f32>(cos(a), sin(a)) * r * sigma;
        let w = exp(-0.5 * r * r);
        acc = acc + fetch(uv + off, ex) * w;
        wsum = wsum + w;
    }
    return acc / wsum;
}

// A grade layer folded into the instances under it (desaturate, then dim). Both are linear in
// premultiplied colour, so grading each instance equals grading the finished canvas.
fn grade(c: vec4<f32>, desat: f32, gd: vec4<f32>) -> vec4<f32> {
    var col = c;
    if (desat > 0.0001) {
        let luma = dot(col.rgb, vec3<f32>(0.3, 0.59, 0.11));
        col = vec4<f32>(mix(col.rgb, vec3<f32>(luma), desat), col.a);
    }
    if (gd.w > 0.0001) {
        col = vec4<f32>(mix(col.rgb, gd.rgb * col.a, gd.w), col.a);
    }
    return col;
}

// Fragment entry points, one per kind of draw. The CPU picks one per instance batch, so each
// shader stays small: on integrated GPUs a single shader holding every path runs at half the SIMD
// width and loses most of its speed.

// Edge and clip coverage, then the folded grade.
fn finish(in: VOut, col: vec4<f32>, edge: bool) -> vec4<f32> {
    let fw = fwidth(in.local);
    let cfw = fwidth(in.cq);
    var cov = 1.0;
    if (edge) {
        cov = rect_cov(in.local, in.size.xy, in.params.y, fw);
    }
    if (in.size.w > 0.5) {
        cov = cov * rect_cov(in.cq - in.crect.xy, in.crect.zw, in.size.z, cfw);
    }
    // No `discard`: with premultiplied blending a zero colour leaves the canvas untouched.
    return grade(col * cov, in.ex.w, in.gd);
}

@fragment
fn fs_solid(in: VOut) -> @location(0) vec4<f32> {
    return finish(in, in.color, true);
}

// Texture at most one texel per pixel: a single bilinear sample.
@fragment
fn fs_tex1(in: VOut) -> @location(0) vec4<f32> {
    return finish(in, textureSampleLevel(tex, samp_clamp, in.uv, 0.0) * in.color, true);
}

@fragment
fn fs_yuv1(in: VOut) -> @location(0) vec4<f32> {
    return finish(in, fetch_yuv(in.uv, in.ex) * in.color, true);
}

@fragment
fn fs_tile1(in: VOut) -> @location(0) vec4<f32> {
    return finish(in, textureSampleLevel(tex_r, samp_repeat, in.uv, 0.0) * in.color, true);
}

// Minified texture: supersample the pixel footprint.
@fragment
fn fs_texn(in: VOut) -> @location(0) vec4<f32> {
    let dx = dpdx(in.uv);
    let dy = dpdy(in.uv);
    return finish(in, sample_footprint(in.uv, dx, dy, false, in.ex) * in.color, true);
}

@fragment
fn fs_tilen(in: VOut) -> @location(0) vec4<f32> {
    let dx = dpdx(in.uv);
    let dy = dpdy(in.uv);
    return finish(in, sample_footprint(in.uv, dx, dy, true, in.ex) * in.color, true);
}

// CSS blur: no hard edge, the quad is padded and the blur fades it out.
@fragment
fn fs_blur(in: VOut) -> @location(0) vec4<f32> {
    return finish(in, sample_blur(in.uv, in.params.zw, in.ex) * in.color, false);
}

// ---------------------------------------------------------------------------------------------
// Fullscreen passes
// ---------------------------------------------------------------------------------------------

struct FullOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) vid: u32) -> FullOut {
    let c = corner(vid);
    var o: FullOut;
    o.pos = vec4<f32>(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0, 0.0, 1.0);
    o.uv = c;
    return o;
}

struct CompU {
    l: vec4<f32>,      // velocity matrix a b c d (px/s per px)
    tv: vec4<f32>,     // t0.x t0.y v.x v.y
    params: vec4<f32>, // canvas w, canvas h, shutter seconds, base taps
    extra: vec4<f32>,  // weight, 0, 0, 0
};

@group(0) @binding(0) var<uniform> cu: CompU;
@group(0) @binding(1) var ctex: texture_2d<f32>;
@group(0) @binding(2) var csamp: sampler;

@fragment
fn fs_composite(in: FullOut) -> @location(0) vec4<f32> {
    let size = cu.params.xy;
    let q = in.uv * size;
    let rel = q - cu.tv.xy;
    let vel = vec2<f32>(cu.l.x * rel.x + cu.l.z * rel.y, cu.l.y * rel.x + cu.l.w * rel.y) + cu.tv.zw;
    let blur_px = vel * cu.params.z;
    let len = length(blur_px);
    let base = max(1, i32(cu.params.w + 0.5));
    if (len < 0.75 || base <= 1) {
        return textureSampleLevel(ctex, csamp, in.uv, 0.0) * cu.extra.x;
    }
    let n = clamp(max(base, i32(len * 0.5)), base, 64);
    let nf = f32(n);
    let d = blur_px / size;
    var acc = vec4<f32>(0.0);
    for (var i = 0; i < n; i = i + 1) {
        let t = (f32(i) + 0.5) / nf - 0.5;
        acc = acc + textureSampleLevel(ctex, csamp, in.uv + d * t, 0.0);
    }
    return acc / nf * cu.extra.x;
}

struct GradeU {
    params: vec4<f32>, // desaturate, dim alpha, 0, 0
    dim: vec4<f32>,
};

@group(0) @binding(0) var<uniform> gu: GradeU;
@group(0) @binding(1) var gtex: texture_2d<f32>;
@group(0) @binding(2) var gsamp: sampler;

@fragment
fn fs_grade(in: FullOut) -> @location(0) vec4<f32> {
    var col = textureSampleLevel(gtex, gsamp, in.uv, 0.0);
    let desat = clamp(gu.params.x, 0.0, 1.0);
    if (desat > 0.0001) {
        let luma = dot(col.rgb, vec3<f32>(0.3, 0.59, 0.11));
        col = vec4<f32>(mix(col.rgb, vec3<f32>(luma), desat), col.a);
    }
    let dim_a = clamp(gu.params.y, 0.0, 1.0);
    if (dim_a > 0.0001) {
        col = vec4<f32>(mix(col.rgb, gu.dim.rgb * col.a, dim_a), col.a);
    }
    return col;
}

// ---------------------------------------------------------------------------------------------
// Video planes -> RGB, and the final canvas -> NV12 for the encoder
// ---------------------------------------------------------------------------------------------

struct YuvU {
    params: vec4<f32>, // kr, kb, full range (0/1), 0
};

@group(0) @binding(0) var<uniform> yu: YuvU;
@group(0) @binding(1) var ytex: texture_2d<f32>;
@group(0) @binding(2) var utex: texture_2d<f32>;
@group(0) @binding(3) var vtex: texture_2d<f32>;
@group(0) @binding(4) var ysamp: sampler;

@fragment
fn fs_yuv(in: FullOut) -> @location(0) vec4<f32> {
    let yv = textureSampleLevel(ytex, ysamp, in.uv, 0.0).r;
    let uv = textureSampleLevel(utex, ysamp, in.uv, 0.0).r;
    let vv = textureSampleLevel(vtex, ysamp, in.uv, 0.0).r;
    let kr = yu.params.x;
    let kb = yu.params.y;
    let kg = 1.0 - kr - kb;
    var y: f32;
    var u: f32;
    var v: f32;
    if (yu.params.z > 0.5) {
        y = yv;
        u = uv - 128.0 / 255.0;
        v = vv - 128.0 / 255.0;
    } else {
        y = (yv * 255.0 - 16.0) / 219.0;
        u = (uv * 255.0 - 128.0) / 224.0;
        v = (vv * 255.0 - 128.0) / 224.0;
    }
    let r = y + 2.0 * (1.0 - kr) * v;
    let b = y + 2.0 * (1.0 - kb) * u;
    let gc = (y - kr * r - kb * b) / kg;
    return vec4<f32>(clamp(vec3<f32>(r, gc, b), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

struct Nv12U {
    size: vec4<f32>, // canvas w, canvas h, 0, 0
};

@group(0) @binding(0) var<uniform> nu: Nv12U;
@group(0) @binding(1) var ntex: texture_2d<f32>;
@group(0) @binding(2) var nsamp: sampler;

// BT.601 limited range, matching ffmpeg's default rgba -> nv12 conversion.
fn luma601(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn y_at(x: i32, y: i32) -> f32 {
    let c = textureLoad(ntex, vec2<i32>(x, y), 0).rgb;
    return (16.0 + 219.0 * luma601(c)) / 255.0;
}

fn uv_at(cx: i32, cy: i32) -> vec2<f32> {
    let x = cx * 2;
    let y = cy * 2;
    let c = (textureLoad(ntex, vec2<i32>(x, y), 0).rgb + textureLoad(ntex, vec2<i32>(x + 1, y), 0).rgb
        + textureLoad(ntex, vec2<i32>(x, y + 1), 0).rgb + textureLoad(ntex, vec2<i32>(x + 1, y + 1), 0).rgb) * 0.25;
    let l = luma601(c);
    let u = 128.0 + 224.0 * (c.b - l) / 1.772;
    let v = 128.0 + 224.0 * (c.r - l) / 1.402;
    return vec2<f32>(u, v) / 255.0;
}

// The target is (w / 4) x (h * 3 / 2) RGBA8: each texel holds four bytes of the NV12 image.
@fragment
fn fs_nv12(in: FullOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(in.pos.xy);
    let h = i32(textureDimensions(ntex).y);
    if (p.y < h) {
        let x = p.x * 4;
        return vec4<f32>(y_at(x, p.y), y_at(x + 1, p.y), y_at(x + 2, p.y), y_at(x + 3, p.y));
    }
    let cy = p.y - h;
    let a = uv_at(p.x * 2, cy);
    let b = uv_at(p.x * 2 + 1, cy);
    return vec4<f32>(a.x, a.y, b.x, b.y);
}
