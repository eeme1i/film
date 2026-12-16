const MAX_CRYSTALS_PER_CELL: u32 = 16u;
const MAX_PEAK_DENSITY: f32 = 16.0;
const PI: f32 = 3.1415927;
const TWO_PI: f32 = 6.2831855;
const LN_10: f32 = 2.3025851;

struct ColorTileUniforms {
    grid_origin_x_um: f32,
    grid_origin_y_um: f32,
    texel_um: f32,
    grid_w: u32,

    grid_h: u32,
    scene_w: u32,
    scene_h: u32,
    frame_w_um: f32,

    frame_h_um: f32,
    exposure_scale: f32,
    seed: u32,
    sublayer_index: u32,

    cell_origin_x: i32,
    cell_origin_y: i32,
    cell_grid_w: u32,
    cell_grid_h: u32,

    cell_size_um: f32,
    density_per_um2: f32,
    radius_median_um: f32,
    radius_sigma_ln: f32,

    clump_radius_scale: f32,
    quantum_efficiency: f32,
    sensitivity_gain: f32,
    activation_threshold: u32,

    fog_probability: f32,
    peak_density: f32,
    base_d_min_r: f32,
    base_d_min_g: f32,

    base_d_min_b: f32,
    color_layer: u32,
    spec_sens_r: f32,
    spec_sens_g: f32,

    spec_sens_b: f32,
    dye_r: f32,
    dye_g: f32,
    dye_b: f32,

    chem_origin_x_um: f32,
    chem_origin_y_um: f32,
    chem_bin_um: f32,
    chem_w: u32,

    chem_h: u32,
    chem_enabled: u32,
    dir_diffusion_sigma_um: f32,
    exhaustion_strength: f32,

    dir_m00: f32,
    dir_m01: f32,
    dir_m02: f32,
    dir_m10: f32,

    dir_m11: f32,
    dir_m12: f32,
    dir_m20: f32,
    dir_m21: f32,

    dir_m22: f32,
    out_origin_x_um: f32,
    out_origin_y_um: f32,
    out_pixel_um: f32,

    out_w: u32,
    out_h: u32,
    scanner_psf_sigma_um: f32,
    callier_q: f32,

    scene_offset_x: u32,
    scene_offset_y: u32,
    scene_slice_w: u32,
    scene_slice_h: u32,

    unexposed_shielding_od: f32,
    screening_enabled: u32,
    coupler_depletion_strength: f32,
    discrete_chem: u32,

    chem_cell_origin_x: i32,
    chem_cell_origin_y: i32,
    chem_cell_grid_w: u32,
    chem_cell_grid_h: u32,

    cell_grid_offset_x_um: f32,
    cell_grid_offset_y_um: f32,
    chem_cell_grid_offset_x_um: f32,
    chem_cell_grid_offset_y_um: f32,

    exposure_time_s: f32,
    reciprocity_i_opt: f32,
    reciprocity_lirf_exp: f32,
    reciprocity_hirf_exp: f32,

    callier_saturation: f32,
    mask_bleach_c: f32,
    mask_bleach_m: f32,
    mask_c_g: f32,

    mask_c_b: f32,
    mask_m_b: f32,
    dye_c_r: f32,
    dye_c_g: f32,

    dye_c_b: f32,
    dye_m_r: f32,
    dye_m_g: f32,
    dye_m_b: f32,

    dye_y_r: f32,
    dye_y_g: f32,
    dye_y_b: f32,
    clear_base_g: f32,

    clear_base_b: f32,
    mask_enabled: u32,
    packing_exclusion: f32,
    solarization_threshold: f32,

    solarization_strength: f32,
    readout_mode: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: ColorTileUniforms;
@group(0) @binding(1) var<storage, read> scene_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> optical_density: array<f32>;
@group(0) @binding(3) var<storage, read_write> cell_counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> cell_crystals: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> chem_a: array<f32>;
@group(0) @binding(6) var<storage, read_write> chem_b: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_readout: array<f32>;
@group(0) @binding(8) var<storage, read_write> screening_od: array<f32>;

fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rng_from_cell(seed: u32, sublayer: u32, cx: i32, cy: i32) -> u32 {
    var h = pcg_hash(seed ^ (sublayer * 0x9E3779B9u));
    h = pcg_hash(h ^ bitcast<u32>(cx));
    h = pcg_hash(h ^ bitcast<u32>(cy));
    return h | 1u;
}

fn rng_next_u32(state: ptr<function, u32>) -> u32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rng_next_f32(state: ptr<function, u32>) -> f32 {
    return f32(rng_next_u32(state) >> 8u) * (1.0 / 16777216.0);
}

fn det_cos_turns(u: f32) -> f32 {
    let a = select(u, 1.0 - u, u > 0.5);
    let sign = select(1.0, -1.0, a > 0.25);
    let b = select(a, 0.5 - a, a > 0.25);
    let x = TWO_PI * b;
    let x2 = x * x;
    var p = fma(-2.755732e-7, x2, 2.4801587e-5);
    p = fma(p, x2, -0.0013888889);
    p = fma(p, x2, 0.041666668);
    p = fma(p, x2, -0.5);
    return sign * fma(p, x2, 1.0);
}

fn rng_normal(state: ptr<function, u32>) -> f32 {
    let u1 = max(rng_next_f32(state), 1e-7);
    let u2 = rng_next_f32(state);
    return sqrt(-2.0 * det_ln(u1)) * det_cos_turns(u2);
}

fn rng_poisson(state: ptr<function, u32>, lambda: f32) -> u32 {
    if lambda <= 0.0 {
        return 0u;
    }
    if lambda <= 36.0 {
        let l = det_exp(-lambda);
        var k: u32 = 0u;
        var p: f32 = 1.0;
        loop {
            p = p * max(rng_next_f32(state), 1e-7);
            if p <= l || k >= 255u {
                break;
            }
            k = k + 1u;
        }
        return k;
    } else {
        let z = rng_normal(state);
        let approx = floor(lambda + sqrt(lambda) * z + 0.5);
        if approx < 0.0 {
            return 0u;
        }
        return u32(approx);
    }
}

fn rng_from_crystal(cell_seed: u32, crystal_idx: u32) -> u32 {
    return pcg_hash(cell_seed ^ (crystal_idx * 0x85EBCA6Bu)) | 1u;
}

fn rng_poisson_at_least(state: ptr<function, u32>, lambda: f32, threshold: u32) -> bool {
    if threshold == 0u {
        return true;
    }
    if lambda <= 0.0 {
        return false;
    }
    if lambda >= 36.0 {
        return true;
    }
    let l = det_exp(-lambda);
    var p: f32 = 1.0;
    for (var k: u32 = 0u; k < threshold; k = k + 1u) {
        p = p * max(rng_next_f32(state), 1e-7);
        if p <= l {
            return false;
        }
    }
    return true;
}

fn sample_packed_crystal_count(state: ptr<function, u32>, expected: f32, packing_exclusion: f32) -> u32 {
    if packing_exclusion <= 0.0 {
        return min(rng_poisson(state, expected), MAX_CRYSTALS_PER_CELL);
    }
    let s = clamp(packing_exclusion * 0.85, 0.0, 0.85);
    let mu_det = expected * s;
    let mu_pois = max(expected - mu_det, 0.0);
    let det_floor = u32(floor(mu_det));
    let det_frac = mu_det - f32(det_floor);
    let det_extra = select(0u, 1u, rng_next_f32(state) < det_frac);
    let n_pois = rng_poisson(state, mu_pois);
    return min(det_floor + det_extra + n_pois, MAX_CRYSTALS_PER_CELL);
}

fn poisson_tail_prob(lambda: f32, threshold: u32) -> f32 {
    if lambda <= 0.0 {
        return 0.0;
    }
    if lambda >= 36.0 {
        return 1.0;
    }
    var term: f32 = 1.0;
    var sum: f32 = 1.0;
    for (var k: u32 = 1u; k < threshold; k = k + 1u) {
        term = term * (lambda / f32(k));
        sum = sum + term;
    }
    return clamp(1.0 - exp(-lambda) * sum, 0.0, 1.0);
}

fn pack_u16x2(a: f32, b: f32) -> u32 {
    let qa = u32(floor(clamp(a, 0.0, 1.0) * 65535.0 + 0.5));
    let qb = u32(floor(clamp(b, 0.0, 1.0) * 65535.0 + 0.5));
    return (qb << 16u) | qa;
}

fn unpack_u16x2(packed: u32) -> vec2<f32> {
    let a = f32(packed & 0xFFFFu) * (1.0 / 65535.0);
    let b = f32(packed >> 16u) * (1.0 / 65535.0);
    return vec2<f32>(a, b);
}

fn pack_pos_r(rx: f32, ry: f32, r_norm: f32) -> u32 {
    let qx = u32(floor(clamp(rx, 0.0, 1.0) * 2047.0 + 0.5));
    let qy = u32(floor(clamp(ry, 0.0, 1.0) * 2047.0 + 0.5));
    let qr = u32(floor(clamp(r_norm, 0.0, 1.0) * 1023.0 + 0.5));
    return (qy << 21u) | (qx << 10u) | qr;
}

fn unpack_pos_r(packed: u32) -> vec3<f32> {
    let r_norm = f32(packed & 0x3FFu) * (1.0 / 1023.0);
    let rx = f32((packed >> 10u) & 0x7FFu) * (1.0 / 2047.0);
    let ry = f32(packed >> 21u) * (1.0 / 2047.0);
    return vec3<f32>(rx, ry, r_norm);
}

fn pow10_neg_screening(d: f32) -> f32 {
    let x = min(max(d, 0.0) * LN_10, 12.0);
    let y = x * 0.25;
    var p = fma(0.008333334, y, 0.041666668);
    p = fma(p, y, 0.16666667);
    p = fma(p, y, 0.5);
    p = fma(p, y, 1.0);
    let e1 = 1.0 / fma(p, y, 1.0);
    let e2 = e1 * e1;
    return e2 * e2;
}

fn det_ln(x: f32) -> f32 {
    let xc = max(x, 1e-30);
    let bits = bitcast<u32>(xc);
    let e = f32(i32((bits >> 23u) & 0xFFu) - 127);
    let m = bitcast<f32>((bits & 0x007FFFFFu) | 0x3F800000u);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    var p = fma(0.11111111, t2, 0.14285715);
    p = fma(p, t2, 0.2);
    p = fma(p, t2, 0.33333334);
    p = fma(p, t2, 1.0);
    return fma(2.0 * t, p, e * 0.6931472);
}

fn det_exp(x: f32) -> f32 {
    let xc = clamp(x, -40.0, 40.0);
    let k = floor(fma(xc, 1.44269504, 0.5));
    let r = fma(-k, 0.6931472, xc);
    var p = fma(0.0013888889, r, 0.008333334);
    p = fma(p, r, 0.041666668);
    p = fma(p, r, 0.16666667);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    let er = fma(p, r, 1.0);
    let scale = bitcast<f32>(u32(i32(k) + 127) << 23u);
    return er * scale;
}

fn reciprocity_efficiency(
    irrad: f32,
    exposure_time_s: f32,
    i_opt: f32,
    lirf_a: f32,
    hirf_b: f32,
) -> f32 {
    if exposure_time_s <= 0.0 || irrad <= 0.0 || i_opt <= 0.0 || (lirf_a <= 0.0 && hirf_b <= 0.0) {
        return 1.0;
    }
    let u_flux = clamp(irrad / (exposure_time_s * i_opt), 1e-6, 1e6);
    let ln_u = det_ln(u_flux);
    if lirf_a > 0.0 && hirf_b > 0.0 {
        let denom = hirf_b * det_exp(-lirf_a * ln_u) + lirf_a * det_exp(hirf_b * ln_u);
        return clamp((lirf_a + hirf_b) / max(denom, 1e-6), 0.0, 1.0);
    } else if lirf_a > 0.0 {
        return clamp(det_exp(lirf_a * min(ln_u, 0.0)), 0.0, 1.0);
    } else {
        return clamp(det_exp(-hirf_b * max(ln_u, 0.0)), 0.0, 1.0);
    }
}

fn callier_effective_density(d: f32, d_floor: f32, callier_q: f32, callier_sat: f32) -> f32 {
    let net = max(d - d_floor, 0.0);
    let q_eff = 1.0 + (callier_q - 1.0) / (1.0 + callier_sat * net);
    return d_floor + q_eff * net;
}

fn solarization_survival_prob(lambda: f32, threshold: f32, strength: f32) -> f32 {
    if threshold <= 0.0 || strength <= 0.0 || lambda <= threshold {
        return 1.0;
    }
    let ln_ratio = det_ln(lambda / threshold);
    return clamp(det_exp(-strength * ln_ratio * ln_ratio), 0.0, 1.0);
}

var<private> C41_DYE_C_8: array<f32, 8> = array<f32, 8>(0.02, 0.02, 0.03, 0.05, 0.14, 0.54, 0.96, 1.00);
var<private> C41_DYE_M_8: array<f32, 8> = array<f32, 8>(0.06, 0.05, 0.16, 0.78, 1.00, 0.18, 0.03, 0.01);
var<private> C41_DYE_Y_8: array<f32, 8> = array<f32, 8>(0.76, 1.00, 0.64, 0.08, 0.02, 0.01, 0.01, 0.01);
var<private> C41_MASK_C_8: array<f32, 8> = array<f32, 8>(0.75, 0.95, 0.85, 0.95, 1.00, 0.12, 0.02, 0.00);
var<private> C41_MASK_M_8: array<f32, 8> = array<f32, 8>(0.85, 1.00, 0.72, 0.08, 0.02, 0.00, 0.00, 0.00);

var<private> READOUT_SM_R: array<f32, 8> = array<f32, 8>(0.00, 0.00, 0.00, 0.00, 0.03, 0.22, 0.50, 0.25);
var<private> READOUT_SM_G: array<f32, 8> = array<f32, 8>(0.00, 0.00, 0.05, 0.42, 0.45, 0.08, 0.00, 0.00);
var<private> READOUT_SM_B: array<f32, 8> = array<f32, 8>(0.18, 0.56, 0.24, 0.02, 0.00, 0.00, 0.00, 0.00);

var<private> READOUT_LED_R: array<f32, 8> = array<f32, 8>(0.00, 0.00, 0.00, 0.00, 0.00, 0.04, 0.88, 0.08);
var<private> READOUT_LED_G: array<f32, 8> = array<f32, 8>(0.00, 0.00, 0.00, 0.82, 0.18, 0.00, 0.00, 0.00);
var<private> READOUT_LED_B: array<f32, 8> = array<f32, 8>(0.06, 0.88, 0.06, 0.00, 0.00, 0.00, 0.00, 0.00);

var<private> READOUT_ENL_R: array<f32, 8> = array<f32, 8>(0.00, 0.00, 0.00, 0.01, 0.06, 0.26, 0.44, 0.23);
var<private> READOUT_ENL_G: array<f32, 8> = array<f32, 8>(0.00, 0.01, 0.08, 0.44, 0.39, 0.08, 0.00, 0.00);
var<private> READOUT_ENL_B: array<f32, 8> = array<f32, 8>(0.12, 0.52, 0.32, 0.04, 0.00, 0.00, 0.00, 0.00);

fn sample_scene_rgb(x_um: f32, y_um: f32) -> vec3<f32> {
    let wf = f32(u.scene_w);
    let hf = f32(u.scene_h);
    let max_x = f32(u.scene_w - 1u);
    let max_y = f32(u.scene_h - 1u);

    let su = clamp((x_um / u.frame_w_um) * wf - 0.5, 0.0, max_x);
    let sv = clamp((y_um / u.frame_h_um) * hf - 0.5, 0.0, max_y);

    let x0 = u32(floor(su));
    let y0 = u32(floor(sv));
    let x1 = min(x0 + 1u, u.scene_w - 1u);
    let y1 = min(y0 + 1u, u.scene_h - 1u);

    let fx = su - f32(x0);
    let fy = sv - f32(y0);

    let lx0 = x0 - u.scene_offset_x;
    let lx1 = x1 - u.scene_offset_x;
    let ly0 = y0 - u.scene_offset_y;
    let ly1 = y1 - u.scene_offset_y;
    let sw = u.scene_slice_w;
    let plane = sw * u.scene_slice_h;
    let i00 = ly0 * sw + lx0;
    let i10 = ly0 * sw + lx1;
    let i01 = ly1 * sw + lx0;
    let i11 = ly1 * sw + lx1;

    let r0 = fma(scene_rgb[i10] - scene_rgb[i00], fx, scene_rgb[i00]);
    let r1 = fma(scene_rgb[i11] - scene_rgb[i01], fx, scene_rgb[i01]);
    let rv = max(fma(r1 - r0, fy, r0), 0.0);

    let g0 = fma(scene_rgb[plane + i10] - scene_rgb[plane + i00], fx, scene_rgb[plane + i00]);
    let g1 = fma(scene_rgb[plane + i11] - scene_rgb[plane + i01], fx, scene_rgb[plane + i01]);
    let gv = max(fma(g1 - g0, fy, g0), 0.0);

    let b0 = fma(scene_rgb[2u * plane + i10] - scene_rgb[2u * plane + i00], fx, scene_rgb[2u * plane + i00]);
    let b1 = fma(scene_rgb[2u * plane + i11] - scene_rgb[2u * plane + i01], fx, scene_rgb[2u * plane + i01]);
    let bv = max(fma(b1 - b0, fy, b0), 0.0);

    return vec3<f32>(rv, gv, bv);
}

fn sample_chem_bilinear(layer: u32, chem_x_um: f32, chem_y_um: f32) -> f32 {
    let cw = u.chem_w;
    let ch = u.chem_h;
    let plane = layer * cw * ch;
    let cu = clamp(chem_x_um / u.chem_bin_um - 0.5, 0.0, f32(cw - 1u));
    let cv = clamp(chem_y_um / u.chem_bin_um - 0.5, 0.0, f32(ch - 1u));

    let x0 = u32(floor(cu));
    let y0 = u32(floor(cv));
    let x1 = min(x0 + 1u, cw - 1u);
    let y1 = min(y0 + 1u, ch - 1u);
    let fx = cu - f32(x0);
    let fy = cv - f32(y0);

    let c00 = chem_a[plane + y0 * cw + x0];
    let c10 = chem_a[plane + y0 * cw + x1];
    let c01 = chem_a[plane + y1 * cw + x0];
    let c11 = chem_a[plane + y1 * cw + x1];
    let c0 = fma(c10 - c00, fx, c00);
    let c1 = fma(c11 - c01, fx, c01);
    return max(fma(c1 - c0, fy, c0), 0.0);
}

fn sample_chem_screening_bilinear(local_x_um: f32, local_y_um: f32) -> f32 {
    let cw = u.chem_w;
    let ch = u.chem_h;
    let su = clamp(local_x_um / u.chem_bin_um - 0.5, 0.0, f32(cw - 1u));
    let sv = clamp(local_y_um / u.chem_bin_um - 0.5, 0.0, f32(ch - 1u));

    let x0 = u32(floor(su));
    let y0 = u32(floor(sv));
    let x1 = min(x0 + 1u, cw - 1u);
    let y1 = min(y0 + 1u, ch - 1u);
    let fx = su - f32(x0);
    let fy = sv - f32(y0);

    let c00 = screening_od[y0 * cw + x0];
    let c10 = screening_od[y0 * cw + x1];
    let c01 = screening_od[y1 * cw + x0];
    let c11 = screening_od[y1 * cw + x1];
    let c0 = fma(c10 - c00, fx, c00);
    let c1 = fma(c11 - c01, fx, c01);
    return max(fma(c1 - c0, fy, c0), 0.0);
}

fn sample_screening_bilinear(local_x_um: f32, local_y_um: f32) -> f32 {
    let gw = u.grid_w;
    let gh = u.grid_h;
    let su = clamp(local_x_um / u.texel_um - 0.5, 0.0, f32(gw - 1u));
    let sv = clamp(local_y_um / u.texel_um - 0.5, 0.0, f32(gh - 1u));

    let x0 = u32(floor(su));
    let y0 = u32(floor(sv));
    let x1 = min(x0 + 1u, gw - 1u);
    let y1 = min(y0 + 1u, gh - 1u);
    let fx = su - f32(x0);
    let fy = sv - f32(y0);

    let c00 = screening_od[y0 * gw + x0];
    let c10 = screening_od[y0 * gw + x1];
    let c01 = screening_od[y1 * gw + x0];
    let c11 = screening_od[y1 * gw + x1];
    let c0 = fma(c10 - c00, fx, c00);
    let c1 = fma(c11 - c01, fx, c01);
    return max(fma(c1 - c0, fy, c0), 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn clear_density(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.grid_w || gid.y >= u.grid_h {
        return;
    }
    let idx = gid.y * u.grid_w + gid.x;
    let base = idx * 3u;
    if u.mask_enabled != 0u || u.readout_mode != 0u {
        optical_density[base] = 0.0;
        optical_density[base + 1u] = 0.0;
        optical_density[base + 2u] = 0.0;
    } else {
        optical_density[base] = u.base_d_min_r;
        optical_density[base + 1u] = u.base_d_min_g;
        optical_density[base + 2u] = u.base_d_min_b;
    }
    screening_od[idx] = 0.0;
}

@compute @workgroup_size(8, 8, 1)
fn clear_screening(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.grid_w || gid.y >= u.grid_h {
        return;
    }
    screening_od[gid.y * u.grid_w + gid.x] = 0.0;
}

@compute @workgroup_size(8, 8, 1)
fn clear_chem(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.chem_w || gid.y >= u.chem_h {
        return;
    }
    let plane = u.chem_w * u.chem_h;
    let idx = gid.y * u.chem_w + gid.x;
    for (var p: u32 = 0u; p < 6u; p = p + 1u) {
        chem_a[p * plane + idx] = 0.0;
    }
    screening_od[idx] = 0.0;
}

@compute @workgroup_size(8, 8, 1)
fn accumulate_chem_sublayer(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.chem_w || gid.y >= u.chem_h {
        return;
    }
    let x_um = u.chem_origin_x_um + (f32(gid.x) + 0.5) * u.chem_bin_um;
    let y_um = u.chem_origin_y_um + (f32(gid.y) + 0.5) * u.chem_bin_um;
    let rgb = sample_scene_rgb(x_um, y_um);
    var irrad = (rgb.x * u.spec_sens_r + rgb.y * u.spec_sens_g + rgb.z * u.spec_sens_b) * u.exposure_scale;
    if u.screening_enabled != 0u {
        irrad = irrad * pow10_neg_screening(sample_chem_screening_bilinear(
            (f32(gid.x) + 0.5) * u.chem_bin_um,
            (f32(gid.y) + 0.5) * u.chem_bin_um
        ));
    }
    irrad = irrad
        * reciprocity_efficiency(
            irrad,
            u.exposure_time_s,
            u.reciprocity_i_opt,
            u.reciprocity_lirf_exp,
            u.reciprocity_hirf_exp,
        );
    let area = PI * u.radius_median_um * u.radius_median_um;
    let lambda = irrad * area * u.quantum_efficiency * u.sensitivity_gain;
    let p_dev = u.fog_probability + (1.0 - u.fog_probability) * poisson_tail_prob(lambda, u.activation_threshold);
    let clump_r = min(u.radius_median_um * u.clump_radius_scale, u.cell_size_um);
    let dye_area = (PI / 3.0) * clump_r * clump_r;
    let mass = u.density_per_um2 * dye_area * u.peak_density * p_dev;

    let plane = u.chem_w * u.chem_h;
    let idx = u.color_layer * plane + gid.y * u.chem_w + gid.x;
    chem_a[idx] = chem_a[idx] + mass;
}

@compute @workgroup_size(8, 8, 1)
fn expose_cells_for_chem(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.chem_cell_grid_w || gid.y >= u.chem_cell_grid_h {
        return;
    }
    let global_cx = u.chem_cell_origin_x + i32(gid.x);
    let global_cy = u.chem_cell_origin_y + i32(gid.y);
    let cell_idx = gid.y * u.chem_cell_grid_w + gid.x;

    var rng = rng_from_cell(u.seed, u.sublayer_index, global_cx, global_cy);
    let cell_seed = rng;
    let expected = u.density_per_um2 * u.cell_size_um * u.cell_size_um;
    let total_crystals = sample_packed_crystal_count(&rng, expected, u.packing_exclusion);
    var ox_u: u32 = 0u;
    var oy_u: u32 = 0u;
    var jitter_q: i32 = 0;
    if u.packing_exclusion > 0.0 {
        ox_u = rng_next_u32(&rng);
        oy_u = rng_next_u32(&rng);
        jitter_q = i32(clamp(1.0 - u.packing_exclusion, 0.0, 1.0) * 32768.0);
    }

    var dev_count: u32 = 0u;
    let base_idx = cell_idx * MAX_CRYSTALS_PER_CELL;

    for (var i: u32 = 0u; i < total_crystals; i = i + 1u) {
        var rx: f32;
        var ry: f32;
        if u.packing_exclusion <= 0.0 {
            rx = rng_next_f32(&rng);
            ry = rng_next_f32(&rng);
        } else {
            let jx_u = rng_next_u32(&rng);
            let jy_u = rng_next_u32(&rng);
            let jx_s = (i32(jx_u >> 16u) - 32768) * jitter_q;
            let jy_s = (i32(jy_u >> 16u) - 32768) * jitter_q;
            let bx_u = ox_u + i * 3242174889u + (bitcast<u32>(jx_s) << 1u);
            let by_u = oy_u + i * 2447445414u + (bitcast<u32>(jy_s) << 1u);
            rx = f32(bx_u >> 8u) * (1.0 / 16777216.0);
            ry = f32(by_u >> 8u) * (1.0 / 16777216.0);
        }
        let z = rng_normal(&rng);
        let radius = u.radius_median_um * det_exp(u.radius_sigma_ln * z);

        let x_um = (f32(global_cx) + rx) * u.cell_size_um;
        let y_um = (f32(global_cy) + ry) * u.cell_size_um;
        let rgb = sample_scene_rgb(x_um, y_um);
        var irrad = fma(rgb.x, u.spec_sens_r, fma(rgb.y, u.spec_sens_g, rgb.z * u.spec_sens_b)) * u.exposure_scale;
        if u.screening_enabled != 0u {
            let local_x_um = u.chem_cell_grid_offset_x_um + (f32(gid.x) + rx) * u.cell_size_um;
            let local_y_um = u.chem_cell_grid_offset_y_um + (f32(gid.y) + ry) * u.cell_size_um;
            irrad = irrad * pow10_neg_screening(sample_chem_screening_bilinear(local_x_um, local_y_um));
        }
        irrad = irrad
            * reciprocity_efficiency(
                irrad,
                u.exposure_time_s,
                u.reciprocity_i_opt,
                u.reciprocity_lirf_exp,
                u.reciprocity_hirf_exp,
            );

        let area = PI * radius * radius;
        let lambda = irrad * area * u.quantum_efficiency * u.sensitivity_gain;

        var dev_rng = rng_from_crystal(cell_seed, i);
        let u_fog = rng_next_f32(&dev_rng);
        var developed = u_fog < u.fog_probability;
        if !developed && lambda > 0.0 {
            developed = rng_poisson_at_least(&dev_rng, lambda, u.activation_threshold);
        }
        if developed
            && u.solarization_threshold > 0.0
            && u.solarization_strength > 0.0
            && lambda > u.solarization_threshold
        {
            let u_sol = rng_next_f32(&dev_rng);
            developed = u_sol
                < solarization_survival_prob(
                    lambda,
                    u.solarization_threshold,
                    u.solarization_strength,
                );
        }

        let r_norm = clamp(radius / u.cell_size_um, 0.0, 1.0);
        if developed {
            let clump_r = radius * u.clump_radius_scale;
            let clump_r_norm = clamp(clump_r / u.cell_size_um, 0.0, 1.0);
            let raw_d = clamp(u.peak_density / MAX_PEAK_DENSITY, 0.0, 1.0);
            let density_norm = max(raw_d, select(0.0, 1.0 / 65535.0, u.peak_density > 0.0));
            cell_crystals[base_idx + dev_count] = vec2<u32>(
                pack_pos_r(rx, ry, r_norm),
                pack_u16x2(clump_r_norm, density_norm)
            );
            dev_count = dev_count + 1u;
        } else if u.unexposed_shielding_od > 0.0 {
            cell_crystals[base_idx + dev_count] = vec2<u32>(
                pack_pos_r(rx, ry, r_norm),
                pack_u16x2(0.0, 0.0)
            );
            dev_count = dev_count + 1u;
        }
    }

    cell_counts[cell_idx] = dev_count;
}

@compute @workgroup_size(8, 8, 1)
fn accumulate_chem_from_crystals(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.chem_w || gid.y >= u.chem_h {
        return;
    }

    let x0 = f32(gid.x) * u.chem_bin_um;
    let x1 = x0 + u.chem_bin_um;
    let y0 = f32(gid.y) * u.chem_bin_um;
    let y1 = y0 + u.chem_bin_um;

    let cell_to_chem_x = u.chem_cell_grid_offset_x_um;
    let cell_to_chem_y = u.chem_cell_grid_offset_y_um;

    let lx0 = max(i32(floor((x0 - cell_to_chem_x) / u.cell_size_um)) - 1, 0);
    let lx1 = min(i32(floor((x1 - cell_to_chem_x) / u.cell_size_um)) + 1, i32(u.chem_cell_grid_w) - 1);
    let ly0 = max(i32(floor((y0 - cell_to_chem_y) / u.cell_size_um)) - 1, 0);
    let ly1 = min(i32(floor((y1 - cell_to_chem_y) / u.cell_size_um)) + 1, i32(u.chem_cell_grid_h) - 1);

    var mass: f32 = 0.0;
    var screen_mass: f32 = 0.0;
    for (var ly: i32 = ly0; ly <= ly1; ly = ly + 1) {
        for (var lx: i32 = lx0; lx <= lx1; lx = lx + 1) {
            let cell_idx = u32(ly) * u.chem_cell_grid_w + u32(lx);
            let count = cell_counts[cell_idx];
            let base = cell_idx * MAX_CRYSTALS_PER_CELL;
            for (var c: u32 = 0u; c < count; c = c + 1u) {
                let packed = cell_crystals[base + c];
                let pos_r = unpack_pos_r(packed.x);
                let cx_um = cell_to_chem_x + (f32(lx) + pos_r.x) * u.cell_size_um;
                let cy_um = cell_to_chem_y + (f32(ly) + pos_r.y) * u.cell_size_um;
                if cx_um >= x0 && cx_um < x1 && cy_um >= y0 && cy_um < y1 {
                    let props = unpack_u16x2(packed.y);
                    let peak_d = props.y * MAX_PEAK_DENSITY;
                    if peak_d > 0.0 {
                        let clump_r = props.x * u.cell_size_um;
                        let dye_area = (PI / 3.0) * clump_r * clump_r;
                        mass = mass + dye_area * peak_d;
                    }
                    if u.unexposed_shielding_od > 0.0 {
                        let base_r = pos_r.z * u.cell_size_um;
                        let crystal_area = (PI / 3.0) * base_r * base_r;
                        screen_mass = screen_mass + crystal_area * u.unexposed_shielding_od;
                    }
                }
            }
        }
    }

    let bin_area = u.chem_bin_um * u.chem_bin_um;
    let bin_idx = gid.y * u.chem_w + gid.x;
    let plane = u.chem_w * u.chem_h;
    let idx = u.color_layer * plane + bin_idx;
    chem_a[idx] = chem_a[idx] + mass / bin_area;
    if u.unexposed_shielding_od > 0.0 {
        screening_od[bin_idx] = screening_od[bin_idx] + screen_mass / bin_area;
    }
}

@compute @workgroup_size(8, 8, 1)
fn diffuse_chem_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.chem_w || gid.y >= u.chem_h || gid.z >= 3u {
        return;
    }
    let sigma_bins = u.dir_diffusion_sigma_um / u.chem_bin_um;
    let rad = i32(ceil(3.0 * sigma_bins));
    let inv_2s2 = 0.5 / (sigma_bins * sigma_bins);
    let cw = i32(u.chem_w);
    let plane = u.chem_w * u.chem_h;
    let row_off = gid.z * plane + gid.y * u.chem_w;

    chem_a[(3u + gid.z) * plane + gid.y * u.chem_w + gid.x] = chem_a[row_off + gid.x];

    var sum_wv: f32 = 0.0;
    var sum_w: f32 = 0.0;
    for (var dx: i32 = -rad; dx <= rad; dx = dx + 1) {
        let sx = clamp(i32(gid.x) + dx, 0, cw - 1);
        let w = det_exp(-f32(dx * dx) * inv_2s2);
        sum_wv = sum_wv + w * chem_a[row_off + u32(sx)];
        sum_w = sum_w + w;
    }
    if sum_w > 0.0 {
        chem_b[row_off + gid.x] = sum_wv / sum_w;
    } else {
        chem_b[row_off + gid.x] = 0.0;
    }
}

@compute @workgroup_size(8, 8, 1)
fn diffuse_chem_v_and_dir(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.chem_w || gid.y >= u.chem_h || gid.z >= 3u {
        return;
    }
    let sigma_bins = u.dir_diffusion_sigma_um / u.chem_bin_um;
    let rad = i32(ceil(3.0 * sigma_bins));
    let inv_2s2 = 0.5 / (sigma_bins * sigma_bins);
    let ch = i32(u.chem_h);
    let plane = u.chem_w * u.chem_h;

    var d0: f32 = 0.0;
    var d1: f32 = 0.0;
    var d2: f32 = 0.0;
    var sum_w: f32 = 0.0;

    for (var dy: i32 = -rad; dy <= rad; dy = dy + 1) {
        let sy = clamp(i32(gid.y) + dy, 0, ch - 1);
        let w = det_exp(-f32(dy * dy) * inv_2s2);
        let off = u32(sy) * u.chem_w + gid.x;
        d0 = d0 + w * chem_b[off];
        d1 = d1 + w * chem_b[plane + off];
        d2 = d2 + w * chem_b[2u * plane + off];
        sum_w = sum_w + w;
    }

    var m0: f32 = u.dir_m00;
    var m1: f32 = u.dir_m01;
    var m2: f32 = u.dir_m02;
    if gid.z == 1u {
        m0 = u.dir_m10;
        m1 = u.dir_m11;
        m2 = u.dir_m12;
    } else if gid.z == 2u {
        m0 = u.dir_m20;
        m1 = u.dir_m21;
        m2 = u.dir_m22;
    }

    let inv = select(0.0, 1.0 / sum_w, sum_w > 0.0);
    chem_a[gid.z * plane + gid.y * u.chem_w + gid.x] = (m0 * d0 + m1 * d1 + m2 * d2) * inv;
}

@compute @workgroup_size(8, 8, 1)
fn generate_and_expose_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.cell_grid_w || gid.y >= u.cell_grid_h {
        return;
    }
    let global_cx = u.cell_origin_x + i32(gid.x);
    let global_cy = u.cell_origin_y + i32(gid.y);
    let cell_idx = gid.y * u.cell_grid_w + gid.x;

    var rng = rng_from_cell(u.seed, u.sublayer_index, global_cx, global_cy);
    let cell_seed = rng;
    let expected = u.density_per_um2 * u.cell_size_um * u.cell_size_um;
    let total_crystals = sample_packed_crystal_count(&rng, expected, u.packing_exclusion);
    var ox_u: u32 = 0u;
    var oy_u: u32 = 0u;
    var jitter_q: i32 = 0;
    if u.packing_exclusion > 0.0 {
        ox_u = rng_next_u32(&rng);
        oy_u = rng_next_u32(&rng);
        jitter_q = i32(clamp(1.0 - u.packing_exclusion, 0.0, 1.0) * 32768.0);
    }

    var dev_count: u32 = 0u;
    let base_idx = cell_idx * MAX_CRYSTALS_PER_CELL;

    for (var i: u32 = 0u; i < total_crystals; i = i + 1u) {
        var rx: f32;
        var ry: f32;
        if u.packing_exclusion <= 0.0 {
            rx = rng_next_f32(&rng);
            ry = rng_next_f32(&rng);
        } else {
            let jx_u = rng_next_u32(&rng);
            let jy_u = rng_next_u32(&rng);
            let jx_s = (i32(jx_u >> 16u) - 32768) * jitter_q;
            let jy_s = (i32(jy_u >> 16u) - 32768) * jitter_q;
            let bx_u = ox_u + i * 3242174889u + (bitcast<u32>(jx_s) << 1u);
            let by_u = oy_u + i * 2447445414u + (bitcast<u32>(jy_s) << 1u);
            rx = f32(bx_u >> 8u) * (1.0 / 16777216.0);
            ry = f32(by_u >> 8u) * (1.0 / 16777216.0);
        }
        let z = rng_normal(&rng);
        let radius = u.radius_median_um * det_exp(u.radius_sigma_ln * z);

        let x_um = (f32(global_cx) + rx) * u.cell_size_um;
        let y_um = (f32(global_cy) + ry) * u.cell_size_um;
        let rgb = sample_scene_rgb(x_um, y_um);
        var irrad = fma(rgb.x, u.spec_sens_r, fma(rgb.y, u.spec_sens_g, rgb.z * u.spec_sens_b)) * u.exposure_scale;
        if u.screening_enabled != 0u {
            let local_x_um = u.cell_grid_offset_x_um + (f32(gid.x) + rx) * u.cell_size_um;
            let local_y_um = u.cell_grid_offset_y_um + (f32(gid.y) + ry) * u.cell_size_um;
            irrad = irrad * pow10_neg_screening(sample_screening_bilinear(local_x_um, local_y_um));
        }
        irrad = irrad
            * reciprocity_efficiency(
                irrad,
                u.exposure_time_s,
                u.reciprocity_i_opt,
                u.reciprocity_lirf_exp,
                u.reciprocity_hirf_exp,
            );

        let area = PI * radius * radius;
        let lambda = irrad * area * u.quantum_efficiency * u.sensitivity_gain;

        var dev_rng = rng_from_crystal(cell_seed, i);
        let u_fog = rng_next_f32(&dev_rng);
        var developed = u_fog < u.fog_probability;
        if !developed && lambda > 0.0 {
            developed = rng_poisson_at_least(&dev_rng, lambda, u.activation_threshold);
        }
        if developed
            && u.solarization_threshold > 0.0
            && u.solarization_strength > 0.0
            && lambda > u.solarization_threshold
        {
            let u_sol = rng_next_f32(&dev_rng);
            developed = u_sol
                < solarization_survival_prob(
                    lambda,
                    u.solarization_threshold,
                    u.solarization_strength,
                );
        }

        let r_norm = clamp(radius / u.cell_size_um, 0.0, 1.0);
        if developed {
            var eff_density: f32 = u.peak_density;
            var eff_clump_r: f32 = radius * u.clump_radius_scale;
            if u.chem_enabled != 0u {
                let local_x_um = u.cell_grid_offset_x_um + (f32(gid.x) + rx) * u.cell_size_um;
                let local_y_um = u.cell_grid_offset_y_um + (f32(gid.y) + ry) * u.cell_size_um;
                let chem_x_um = local_x_um + (u.grid_origin_x_um - u.chem_origin_x_um);
                let chem_y_um = local_y_um + (u.grid_origin_y_um - u.chem_origin_y_um);
                let inhib = sample_chem_bilinear(u.color_layer, chem_x_um, chem_y_um);
                let local_mass = sample_chem_bilinear(3u + u.color_layer, chem_x_um, chem_y_um);
                let dir_mod = 1.0 / (1.0 + u.exhaustion_strength * inhib);
                let dep_mod = 1.0 / (1.0 + u.coupler_depletion_strength * local_mass);
                eff_density = min(u.peak_density * dir_mod * dep_mod, MAX_PEAK_DENSITY);
                let dir_r_scale = 0.85 + 0.15 * clamp(dir_mod, 0.5, 1.5);
                let dep_r_scale = 0.65 + 0.35 * dep_mod;
                eff_clump_r = radius * u.clump_radius_scale * dir_r_scale * dep_r_scale;
            }
            let clump_r_norm = clamp(eff_clump_r / u.cell_size_um, 0.0, 1.0);
            let raw_d = clamp(eff_density / MAX_PEAK_DENSITY, 0.0, 1.0);
            let density_norm = max(raw_d, select(0.0, 1.0 / 65535.0, u.peak_density > 0.0));
            cell_crystals[base_idx + dev_count] = vec2<u32>(
                pack_pos_r(rx, ry, r_norm),
                pack_u16x2(clump_r_norm, density_norm)
            );
            dev_count = dev_count + 1u;
        } else if u.unexposed_shielding_od > 0.0 {
            cell_crystals[base_idx + dev_count] = vec2<u32>(
                pack_pos_r(rx, ry, r_norm),
                pack_u16x2(0.0, 0.0)
            );
            dev_count = dev_count + 1u;
        }
    }

    cell_counts[cell_idx] = dev_count;
}

@compute @workgroup_size(8, 8, 1)
fn accumulate_sublayer_dye(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.grid_w || gid.y >= u.grid_h {
        return;
    }

    let tex_x_um = (f32(gid.x) + 0.5) * u.texel_um;
    let tex_y_um = (f32(gid.y) + 0.5) * u.texel_um;

    let home_cx = i32(floor((tex_x_um - u.cell_grid_offset_x_um) / u.cell_size_um)) + u.cell_origin_x;
    let home_cy = i32(floor((tex_y_um - u.cell_grid_offset_y_um) / u.cell_size_um)) + u.cell_origin_y;

    var added_d: f32 = 0.0;
    var added_screen: f32 = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let ncx = home_cx + dx;
            let ncy = home_cy + dy;
            let lx = ncx - u.cell_origin_x;
            let ly = ncy - u.cell_origin_y;
            if lx < 0 || ly < 0 || lx >= i32(u.cell_grid_w) || ly >= i32(u.cell_grid_h) {
                continue;
            }
            let cell_idx = u32(ly) * u.cell_grid_w + u32(lx);
            let count = cell_counts[cell_idx];
            let base = cell_idx * MAX_CRYSTALS_PER_CELL;
            for (var c: u32 = 0u; c < count; c = c + 1u) {
                let packed = cell_crystals[base + c];
                let pos_r = unpack_pos_r(packed.x);
                let props = unpack_u16x2(packed.y);
                let cx_local_um = u.cell_grid_offset_x_um + (f32(lx) + pos_r.x) * u.cell_size_um;
                let cy_local_um = u.cell_grid_offset_y_um + (f32(ly) + pos_r.y) * u.cell_size_um;
                let clump_r = props.x * u.cell_size_um;
                let peak_d = props.y * MAX_PEAK_DENSITY;
                let dx_um = tex_x_um - cx_local_um;
                let dy_um = tex_y_um - cy_local_um;
                let dist2 = dx_um * dx_um + dy_um * dy_um;
                if peak_d > 0.0 && clump_r > 1e-6 {
                    let r2 = clump_r * clump_r;
                    if dist2 < r2 {
                        let t = 1.0 - dist2 / r2;
                        added_d = added_d + peak_d * t * t;
                    }
                }
                if u.unexposed_shielding_od > 0.0 {
                    let base_r = pos_r.z * u.cell_size_um;
                    let screen_r = min(max(base_r, u.texel_um), u.cell_size_um);
                    let sr2 = screen_r * screen_r;
                    if sr2 > 1e-12 && dist2 < sr2 {
                        let ts = 1.0 - dist2 / sr2;
                        let od_eff = u.unexposed_shielding_od * (base_r * base_r) / sr2;
                        added_screen = added_screen + od_eff * ts * ts;
                    }
                }
            }
        }
    }

    let idx = gid.y * u.grid_w + gid.x;
    let base = idx * 3u;
    if u.mask_enabled != 0u || u.readout_mode != 0u {
        let c_idx = min(u.color_layer, 2u);
        optical_density[base + c_idx] = optical_density[base + c_idx] + added_d;
    } else {
        optical_density[base] = optical_density[base] + added_d * u.dye_r;
        optical_density[base + 1u] = optical_density[base + 1u] + added_d * u.dye_g;
        optical_density[base + 2u] = optical_density[base + 2u] + added_d * u.dye_b;
    }
    if u.unexposed_shielding_od > 0.0 {
        screening_od[idx] = screening_od[idx] + added_screen;
    }
}

@compute @workgroup_size(8, 8, 1)
fn resolve_dye_and_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.grid_w || gid.y >= u.grid_h {
        return;
    }
    let base = (gid.y * u.grid_w + gid.x) * 3u;
    let d_c = optical_density[base];
    let d_m = optical_density[base + 1u];
    let d_y = optical_density[base + 2u];
    let mc = det_exp(-u.mask_bleach_c * d_c);
    let mm = det_exp(-u.mask_bleach_m * d_m);
    optical_density[base] = u.base_d_min_r + d_c * u.dye_c_r + d_m * u.dye_m_r + d_y * u.dye_y_r;
    optical_density[base + 1u] = u.clear_base_g
        + u.mask_c_g * mc
        + d_c * u.dye_c_g
        + d_m * u.dye_m_g
        + d_y * u.dye_y_g;
    optical_density[base + 2u] = u.clear_base_b
        + u.mask_c_b * mc
        + u.mask_m_b * mm
        + d_c * u.dye_c_b
        + d_m * u.dye_m_b
        + d_y * u.dye_y_b;
}

@compute @workgroup_size(8, 8, 1)
fn density_to_transmittance(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.grid_w || gid.y >= u.grid_h {
        return;
    }
    let base = (gid.y * u.grid_w + gid.x) * 3u;
    let raw_mode = u.mask_enabled != 0u || u.readout_mode != 0u;
    let floor_r = u.base_d_min_r;
    let floor_g = select(u.base_d_min_g, u.clear_base_g, raw_mode);
    let floor_b = select(u.base_d_min_b, u.clear_base_b, raw_mode);

    if u.readout_mode != 0u {
        let d_c = optical_density[base];
        let d_m = optical_density[base + 1u];
        let d_y = optical_density[base + 2u];
        let mc = select(1.0, det_exp(-u.mask_bleach_c * d_c), u.mask_enabled != 0u);
        let mm = select(1.0, det_exp(-u.mask_bleach_m * d_m), u.mask_enabled != 0u);

        var tr: f32 = 0.0;
        var tg: f32 = 0.0;
        var tb: f32 = 0.0;
        for (var b: u32 = 0u; b < 8u; b = b + 1u) {
            var base_k = floor_r;
            if b < 3u {
                base_k = floor_b;
            } else if b < 5u {
                base_k = floor_g;
            }
            let mask_k = u.mask_c_g * mc * C41_MASK_C_8[b] + u.mask_m_b * mm * C41_MASK_M_8[b];
            let dye_k = d_c * C41_DYE_C_8[b] + d_m * C41_DYE_M_8[b] + d_y * C41_DYE_Y_8[b];
            let d_eff = callier_effective_density(base_k + mask_k + dye_k, base_k, u.callier_q, u.callier_saturation);
            let t_k = det_exp(-LN_10 * d_eff);
            var wr = READOUT_SM_R[b];
            var wg = READOUT_SM_G[b];
            var wb = READOUT_SM_B[b];
            if u.readout_mode == 2u {
                wr = READOUT_LED_R[b];
                wg = READOUT_LED_G[b];
                wb = READOUT_LED_B[b];
            } else if u.readout_mode == 3u {
                wr = READOUT_ENL_R[b];
                wg = READOUT_ENL_G[b];
                wb = READOUT_ENL_B[b];
            }
            tr = tr + wr * t_k;
            tg = tg + wg * t_k;
            tb = tb + wb * t_k;
        }
        optical_density[base] = tr;
        optical_density[base + 1u] = tg;
        optical_density[base + 2u] = tb;
    } else {
        let dr = callier_effective_density(optical_density[base], floor_r, u.callier_q, u.callier_saturation);
        let dg = callier_effective_density(optical_density[base + 1u], floor_g, u.callier_q, u.callier_saturation);
        let db = callier_effective_density(optical_density[base + 2u], floor_b, u.callier_q, u.callier_saturation);

        optical_density[base] = exp(-LN_10 * dr);
        optical_density[base + 1u] = exp(-LN_10 * dg);
        optical_density[base + 2u] = exp(-LN_10 * db);
    }
}

@compute @workgroup_size(8, 8, 1)
fn readout_scanner_psf(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.out_w || gid.y >= u.out_h {
        return;
    }

    let px_um = u.out_origin_x_um + (f32(gid.x) + 0.5) * u.out_pixel_um;
    let py_um = u.out_origin_y_um + (f32(gid.y) + 0.5) * u.out_pixel_um;

    let psf_radius = 3.0 * u.scanner_psf_sigma_um;
    let psf_r2 = psf_radius * psf_radius;
    let inv_2sigma2 = 0.5 / (u.scanner_psf_sigma_um * u.scanner_psf_sigma_um);

    let tx_min = max(i32(floor((px_um - psf_radius - u.grid_origin_x_um) / u.texel_um)), 0);
    let tx_max = min(i32(ceil((px_um + psf_radius - u.grid_origin_x_um) / u.texel_um)), i32(u.grid_w) - 1);
    let ty_min = max(i32(floor((py_um - psf_radius - u.grid_origin_y_um) / u.texel_um)), 0);
    let ty_max = min(i32(ceil((py_um + psf_radius - u.grid_origin_y_um) / u.texel_um)), i32(u.grid_h) - 1);

    var sum_wt = vec3<f32>(0.0, 0.0, 0.0);
    var sum_w: f32 = 0.0;

    for (var ty: i32 = ty_min; ty <= ty_max; ty = ty + 1) {
        let ty_um = u.grid_origin_y_um + (f32(ty) + 0.5) * u.texel_um;
        let dy = ty_um - py_um;
        let dy2 = dy * dy;
        let wy = exp(-dy2 * inv_2sigma2);
        let row_off = u32(ty) * u.grid_w;
        for (var tx: i32 = tx_min; tx <= tx_max; tx = tx + 1) {
            let tx_um = u.grid_origin_x_um + (f32(tx) + 0.5) * u.texel_um;
            let dx = tx_um - px_um;
            let d2 = dx * dx + dy2;
            if d2 <= psf_r2 {
                let w = wy * exp(-(dx * dx) * inv_2sigma2);
                let base = (row_off + u32(tx)) * 3u;
                sum_wt.x = sum_wt.x + w * optical_density[base];
                sum_wt.y = sum_wt.y + w * optical_density[base + 1u];
                sum_wt.z = sum_wt.z + w * optical_density[base + 2u];
                sum_w = sum_w + w;
            }
        }
    }

    let out_base = (gid.y * u.out_w + gid.x) * 3u;
    if sum_w > 0.0 {
        let inv = 1.0 / sum_w;
        out_readout[out_base] = sum_wt.x * inv;
        out_readout[out_base + 1u] = sum_wt.y * inv;
        out_readout[out_base + 2u] = sum_wt.z * inv;
    } else {
        out_readout[out_base] = 1.0;
        out_readout[out_base + 1u] = 1.0;
        out_readout[out_base + 2u] = 1.0;
    }
}
