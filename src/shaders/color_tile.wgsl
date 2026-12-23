const MAX_CRYSTALS_PER_CELL: u32 = 16u;
const MAX_PEAK_DENSITY: f32 = 16.0;
const CHEM_FIXED_SCALE: f32 = 32768.0;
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
    dye_diff_sigma_um: f32,
    grain_coupling: f32,

    grain_clumping: f32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

@group(0) @binding(0) var<uniform> u: ColorTileUniforms;
@group(0) @binding(1) var<storage, read> scene_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> optical_density: array<f32>;
@group(0) @binding(3) var<storage, read_write> cell_counts: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> cell_crystals: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> chem_a: array<f32>;
@group(0) @binding(6) var<storage, read_write> chem_b: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_readout: array<f32>;
@group(0) @binding(8) var<storage, read_write> screening_od: array<f32>;
@group(0) @binding(9) var<storage, read_write> chem_atomic: array<atomic<u32>>;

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

fn clump_grid_val(seed: u32, octave: u32, ix: i32, iy: i32) -> f32 {
    var h = pcg_hash(seed ^ (octave * 0x9E3779B9u));
    h = pcg_hash(h ^ bitcast<u32>(ix));
    h = pcg_hash(h ^ bitcast<u32>(iy));
    let u1 = f32(h & 0xFFFu) * (1.0 / 4095.0);
    let u2 = f32((h >> 12u) & 0xFFFu) * (1.0 / 4095.0);
    return (u1 + u2) - 1.0;
}

fn clump_value_noise_2d(seed: u32, octave: u32, x_um: f32, y_um: f32, cell_um: f32) -> f32 {
    let u = x_um / cell_um;
    let v = y_um / cell_um;
    let ix = i32(floor(u));
    let iy = i32(floor(v));
    let fx = u - f32(ix);
    let fy = v - f32(iy);
    let sx = fx * fx * fx * fma(fx, fma(fx, 6.0, -15.0), 10.0);
    let sy = fy * fy * fy * fma(fy, fma(fy, 6.0, -15.0), 10.0);
    let n00 = clump_grid_val(seed, octave, ix, iy);
    let n10 = clump_grid_val(seed, octave, ix + 1, iy);
    let n01 = clump_grid_val(seed, octave, ix, iy + 1);
    let n11 = clump_grid_val(seed, octave, ix + 1, iy + 1);
    let nx0 = fma(n10 - n00, sx, n00);
    let nx1 = fma(n11 - n01, sx, n01);
    return fma(nx1 - nx0, sy, nx0);
}

fn emulsion_clump_factor(seed: u32, x_um: f32, y_um: f32, strength: f32) -> f32 {
    if strength <= 0.0 {
        return 1.0;
    }
    let n1 = clump_value_noise_2d(seed, 1u, x_um, y_um, 3.5);
    let n2 = clump_value_noise_2d(seed, 2u, x_um, y_um, 7.0);
    let n = fma(0.72, n1, 0.28 * n2) * 3.7;
    return det_exp(fma(strength, n, -0.5 * strength * strength));
}

const C41_DYE_C_8: array<f32, 8> = array<f32, 8>(0.02, 0.02, 0.03, 0.05, 0.14, 0.54, 0.96, 1.00);
const C41_DYE_M_8: array<f32, 8> = array<f32, 8>(0.06, 0.05, 0.16, 0.78, 1.00, 0.18, 0.03, 0.01);
const C41_DYE_Y_8: array<f32, 8> = array<f32, 8>(0.76, 1.00, 0.64, 0.08, 0.02, 0.01, 0.01, 0.01);
const C41_MASK_C_8: array<f32, 8> = array<f32, 8>(0.75, 0.95, 0.85, 0.95, 1.00, 0.12, 0.02, 0.00);
const C41_MASK_M_8: array<f32, 8> = array<f32, 8>(0.85, 1.00, 0.72, 0.08, 0.02, 0.00, 0.00, 0.00);

const READOUT_SM_R: array<f32, 8> = array<f32, 8>(0.00, 0.00, 0.00, 0.00, 0.03, 0.22, 0.50, 0.25);
const READOUT_SM_G: array<f32, 8> = array<f32, 8>(0.00, 0.00, 0.05, 0.42, 0.45, 0.08, 0.00, 0.00);
const READOUT_SM_B: array<f32, 8> = array<f32, 8>(0.18, 0.56, 0.24, 0.02, 0.00, 0.00, 0.00, 0.00);

const READOUT_LED_R: array<f32, 8> = array<f32, 8>(0.00, 0.00, 0.00, 0.00, 0.00, 0.04, 0.88, 0.08);
const READOUT_LED_G: array<f32, 8> = array<f32, 8>(0.00, 0.00, 0.00, 0.82, 0.18, 0.00, 0.00, 0.00);
const READOUT_LED_B: array<f32, 8> = array<f32, 8>(0.06, 0.88, 0.06, 0.00, 0.00, 0.00, 0.00, 0.00);

const READOUT_ENL_R: array<f32, 8> = array<f32, 8>(0.00, 0.00, 0.00, 0.01, 0.06, 0.26, 0.44, 0.23);
const READOUT_ENL_G: array<f32, 8> = array<f32, 8>(0.00, 0.01, 0.08, 0.44, 0.39, 0.08, 0.00, 0.00);
const READOUT_ENL_B: array<f32, 8> = array<f32, 8>(0.12, 0.52, 0.32, 0.04, 0.00, 0.00, 0.00, 0.00);

var<workgroup> w_lut: array<f32, 65>;

fn clump_val_from_hx(hx: u32, iy: i32) -> f32 {
    let h = pcg_hash(hx ^ bitcast<u32>(iy));
    let u1 = f32(h & 0xFFFu) * (1.0 / 4095.0);
    let u2 = f32((h >> 12u) & 0xFFFu) * (1.0 / 4095.0);
    return (u1 + u2) - 1.0;
}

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
    let plane = u.grid_w * u.grid_h;
    let idx = gid.y * u.grid_w + gid.x;
    if u.mask_enabled != 0u || u.readout_mode != 0u {
        optical_density[idx] = 0.0;
        optical_density[plane + idx] = 0.0;
        optical_density[2u * plane + idx] = 0.0;
    } else {
        optical_density[idx] = u.base_d_min_r;
        optical_density[plane + idx] = u.base_d_min_g;
        optical_density[2u * plane + idx] = u.base_d_min_b;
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
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
        atomicStore(&chem_atomic[p * plane + idx], 0u);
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
    let dye_area = (PI * 0.5) * clump_r * clump_r;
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

    let expected = u.density_per_um2 * u.cell_size_um * u.cell_size_um;
    let use_coupled = u.grain_coupling > 0.0;
    var shared_rng: u32 = 0u;
    var shared_cell_seed: u32 = 0u;
    if use_coupled {
        let tier = u.sublayer_index % 3u;
        shared_rng = rng_from_cell(u.seed ^ 0x517CC1B7u, tier, global_cx, global_cy);
        shared_cell_seed = shared_rng;
    }
    var rng = rng_from_cell(u.seed, u.sublayer_index, global_cx, global_cy);
    let cell_seed = rng;

    var n_coupled: u32 = 0u;
    var total_crystals: u32 = 0u;
    var s_ox: u32 = 0u;
    var s_oy: u32 = 0u;
    var ox_u: u32 = 0u;
    var oy_u: u32 = 0u;
    var jitter_q: i32 = 0;

    if use_coupled {
        let coup = clamp(u.grain_coupling, 0.0, 1.0);
        n_coupled = sample_packed_crystal_count(&shared_rng, expected * coup, u.packing_exclusion);
        let n_indep = sample_packed_crystal_count(&rng, expected * (1.0 - coup), u.packing_exclusion);
        total_crystals = min(n_coupled + n_indep, MAX_CRYSTALS_PER_CELL);
        if u.packing_exclusion > 0.0 {
            s_ox = rng_next_u32(&shared_rng);
            s_oy = rng_next_u32(&shared_rng);
            ox_u = rng_next_u32(&rng);
            oy_u = rng_next_u32(&rng);
            jitter_q = i32(clamp(1.0 - u.packing_exclusion, 0.0, 1.0) * 32768.0);
        }
    } else {
        total_crystals = sample_packed_crystal_count(&rng, expected, u.packing_exclusion);
        if u.packing_exclusion > 0.0 {
            ox_u = rng_next_u32(&rng);
            oy_u = rng_next_u32(&rng);
            jitter_q = i32(clamp(1.0 - u.packing_exclusion, 0.0, 1.0) * 32768.0);
        }
    }

    let parallax_cell = min(0.18 / u.cell_size_um, 0.25);
    let plane = u.chem_w * u.chem_h;
    let layer_plane = min(u.color_layer, 2u) * plane;
    let screen_plane = 3u * plane;
    let cw_i = i32(u.chem_w);
    let ch_i = i32(u.chem_h);
    let inv_chem_bin = 1.0 / u.chem_bin_um;
    let sw = u.scene_slice_w;
    let scene_plane = sw * u.scene_slice_h;
    let inv_frame_w_sw = f32(u.scene_w) / u.frame_w_um;
    let inv_frame_h_sh = f32(u.scene_h) / u.frame_h_um;
    let max_sx = f32(u.scene_w - 1u);
    let max_sy = f32(u.scene_h - 1u);

    var cached_sx0: u32 = 0xFFFFFFFFu;
    var cached_sy0: u32 = 0u;
    var sc_e00: f32 = 0.0;
    var sc_e10: f32 = 0.0;
    var sc_e01: f32 = 0.0;
    var sc_e11: f32 = 0.0;

    var cached_scr_x0: u32 = 0xFFFFFFFFu;
    var cached_scr_y0: u32 = 0u;
    var scr00: f32 = 0.0;
    var scr10: f32 = 0.0;
    var scr01: f32 = 0.0;
    var scr11: f32 = 0.0;

    let clump_seed = u.seed ^ 0xA511E9B3u;
    let h_oct1 = pcg_hash(clump_seed ^ 0x9E3779B9u);
    let h_oct2 = pcg_hash(clump_seed ^ (2u * 0x9E3779B9u));
    var c_ix1: i32 = 0x7FFFFFFF;
    var c_iy1: i32 = 0;
    var n1_00: f32 = 0.0;
    var n1_10: f32 = 0.0;
    var n1_01: f32 = 0.0;
    var n1_11: f32 = 0.0;
    var c_ix2: i32 = 0x7FFFFFFF;
    var c_iy2: i32 = 0;
    var n2_00: f32 = 0.0;
    var n2_10: f32 = 0.0;
    var n2_01: f32 = 0.0;
    var n2_11: f32 = 0.0;

    var cur_bin: i32 = -1;
    var cur_mass: f32 = 0.0;
    var cur_screen: f32 = 0.0;

    for (var i: u32 = 0u; i < total_crystals; i = i + 1u) {
        var rx: f32;
        var ry: f32;
        var z: f32;
        var dev_rng: u32;
        if use_coupled && i < n_coupled {
            var rx_b: f32;
            var ry_b: f32;
            if u.packing_exclusion <= 0.0 {
                rx_b = rng_next_f32(&shared_rng);
                ry_b = rng_next_f32(&shared_rng);
            } else {
                let jx_u = rng_next_u32(&shared_rng);
                let jy_u = rng_next_u32(&shared_rng);
                let jx_s = (i32(jx_u >> 16u) - 32768) * jitter_q;
                let jy_s = (i32(jy_u >> 16u) - 32768) * jitter_q;
                let bx_u = s_ox + i * 3242174889u + (bitcast<u32>(jx_s) << 1u);
                let by_u = s_oy + i * 2447445414u + (bitcast<u32>(jy_s) << 1u);
                rx_b = f32(bx_u >> 8u) * (1.0 / 16777216.0);
                ry_b = f32(by_u >> 8u) * (1.0 / 16777216.0);
            }
            z = rng_normal(&shared_rng);
            let jx = (rng_next_f32(&rng) - 0.5) * 2.0 * parallax_cell;
            let jy = (rng_next_f32(&rng) - 0.5) * 2.0 * parallax_cell;
            let px = rx_b + jx;
            let py = ry_b + jy;
            let fx = select(px, select(-px, 2.0 - px, px >= 1.0), px < 0.0 || px >= 1.0);
            let fy = select(py, select(-py, 2.0 - py, py >= 1.0), py < 0.0 || py >= 1.0);
            rx = clamp(fx, 0.0003, 0.9995);
            ry = clamp(fy, 0.0003, 0.9995);
            dev_rng = rng_from_crystal(shared_cell_seed, i);
        } else {
            let li = select(i, i - n_coupled, use_coupled);
            if u.packing_exclusion <= 0.0 {
                rx = rng_next_f32(&rng);
                ry = rng_next_f32(&rng);
            } else {
                let jx_u = rng_next_u32(&rng);
                let jy_u = rng_next_u32(&rng);
                let jx_s = (i32(jx_u >> 16u) - 32768) * jitter_q;
                let jy_s = (i32(jy_u >> 16u) - 32768) * jitter_q;
                let bx_u = ox_u + li * 3242174889u + (bitcast<u32>(jx_s) << 1u);
                let by_u = oy_u + li * 2447445414u + (bitcast<u32>(jy_s) << 1u);
                rx = f32(bx_u >> 8u) * (1.0 / 16777216.0);
                ry = f32(by_u >> 8u) * (1.0 / 16777216.0);
            }
            z = rng_normal(&rng);
            dev_rng = rng_from_crystal(cell_seed, li);
        }
        let radius = u.radius_median_um * det_exp(u.radius_sigma_ln * z);

        let local_x_um = u.chem_cell_grid_offset_x_um + (f32(gid.x) + rx) * u.cell_size_um;
        let local_y_um = u.chem_cell_grid_offset_y_um + (f32(gid.y) + ry) * u.cell_size_um;
        let x_um = (f32(global_cx) + rx) * u.cell_size_um;
        let y_um = (f32(global_cy) + ry) * u.cell_size_um;

        let su = clamp(fma(x_um, inv_frame_w_sw, -0.5), 0.0, max_sx);
        let sv = clamp(fma(y_um, inv_frame_h_sh, -0.5), 0.0, max_sy);
        let sx0 = u32(floor(su));
        let sy0 = u32(floor(sv));
        if sx0 != cached_sx0 || sy0 != cached_sy0 {
            cached_sx0 = sx0;
            cached_sy0 = sy0;
            let sx1 = min(sx0 + 1u, u.scene_w - 1u);
            let sy1 = min(sy0 + 1u, u.scene_h - 1u);
            let lx0 = sx0 - u.scene_offset_x;
            let lx1 = sx1 - u.scene_offset_x;
            let ly0 = sy0 - u.scene_offset_y;
            let ly1 = sy1 - u.scene_offset_y;
            let i00 = ly0 * sw + lx0;
            let i10 = ly0 * sw + lx1;
            let i01 = ly1 * sw + lx0;
            let i11 = ly1 * sw + lx1;
            sc_e00 = fma(max(scene_rgb[i00], 0.0), u.spec_sens_r, fma(max(scene_rgb[scene_plane + i00], 0.0), u.spec_sens_g, max(scene_rgb[2u * scene_plane + i00], 0.0) * u.spec_sens_b));
            sc_e10 = fma(max(scene_rgb[i10], 0.0), u.spec_sens_r, fma(max(scene_rgb[scene_plane + i10], 0.0), u.spec_sens_g, max(scene_rgb[2u * scene_plane + i10], 0.0) * u.spec_sens_b));
            sc_e01 = fma(max(scene_rgb[i01], 0.0), u.spec_sens_r, fma(max(scene_rgb[scene_plane + i01], 0.0), u.spec_sens_g, max(scene_rgb[2u * scene_plane + i01], 0.0) * u.spec_sens_b));
            sc_e11 = fma(max(scene_rgb[i11], 0.0), u.spec_sens_r, fma(max(scene_rgb[scene_plane + i11], 0.0), u.spec_sens_g, max(scene_rgb[2u * scene_plane + i11], 0.0) * u.spec_sens_b));
        }
        let sfx = su - f32(sx0);
        let sfy = sv - f32(sy0);
        let ir0 = fma(sc_e10 - sc_e00, sfx, sc_e00);
        let ir1 = fma(sc_e11 - sc_e01, sfx, sc_e01);
        var irrad = max(fma(ir1 - ir0, sfy, ir0), 0.0) * u.exposure_scale;

        if u.screening_enabled != 0u {
            let cu = clamp(fma(local_x_um, inv_chem_bin, -0.5), 0.0, f32(u.chem_w - 1u));
            let cv = clamp(fma(local_y_um, inv_chem_bin, -0.5), 0.0, f32(u.chem_h - 1u));
            let cx0 = u32(floor(cu));
            let cy0 = u32(floor(cv));
            if cx0 != cached_scr_x0 || cy0 != cached_scr_y0 {
                cached_scr_x0 = cx0;
                cached_scr_y0 = cy0;
                let cx1 = min(cx0 + 1u, u.chem_w - 1u);
                let cy1 = min(cy0 + 1u, u.chem_h - 1u);
                scr00 = screening_od[cy0 * u.chem_w + cx0];
                scr10 = screening_od[cy0 * u.chem_w + cx1];
                scr01 = screening_od[cy1 * u.chem_w + cx0];
                scr11 = screening_od[cy1 * u.chem_w + cx1];
            }
            let cfx = cu - f32(cx0);
            let cfy = cv - f32(cy0);
            let sc0 = fma(scr10 - scr00, cfx, scr00);
            let sc1 = fma(scr11 - scr01, cfx, scr01);
            irrad = irrad * pow10_neg_screening(max(fma(sc1 - sc0, cfy, sc0), 0.0));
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

        let c_bx = i32(floor(local_x_um * inv_chem_bin));
        let c_by = i32(floor(local_y_um * inv_chem_bin));
        if c_bx >= 0 && c_by >= 0 && c_bx < cw_i && c_by < ch_i {
            let bin_i = c_by * cw_i + c_bx;
            var add_m: f32 = 0.0;
            var add_s: f32 = 0.0;
            if developed {
                var clump_mod: f32 = 1.0;
                if u.grain_clumping > 0.0 {
                    let u1c = x_um / 3.5;
                    let v1c = y_um / 3.5;
                    let ix1 = i32(floor(u1c));
                    let iy1 = i32(floor(v1c));
                    if ix1 != c_ix1 || iy1 != c_iy1 {
                        c_ix1 = ix1;
                        c_iy1 = iy1;
                        let hx0 = pcg_hash(h_oct1 ^ bitcast<u32>(ix1));
                        let hx1 = pcg_hash(h_oct1 ^ bitcast<u32>(ix1 + 1));
                        n1_00 = clump_val_from_hx(hx0, iy1);
                        n1_10 = clump_val_from_hx(hx1, iy1);
                        n1_01 = clump_val_from_hx(hx0, iy1 + 1);
                        n1_11 = clump_val_from_hx(hx1, iy1 + 1);
                    }
                    let fx1 = u1c - f32(ix1);
                    let fy1 = v1c - f32(iy1);
                    let sx1 = fx1 * fx1 * fx1 * fma(fx1, fma(fx1, 6.0, -15.0), 10.0);
                    let sy1 = fy1 * fy1 * fy1 * fma(fy1, fma(fy1, 6.0, -15.0), 10.0);
                    let n1 = fma(fma(n1_11 - n1_01, sx1, n1_01) - fma(n1_10 - n1_00, sx1, n1_00), sy1, fma(n1_10 - n1_00, sx1, n1_00));

                    let u2c = x_um / 7.0;
                    let v2c = y_um / 7.0;
                    let ix2 = i32(floor(u2c));
                    let iy2 = i32(floor(v2c));
                    if ix2 != c_ix2 || iy2 != c_iy2 {
                        c_ix2 = ix2;
                        c_iy2 = iy2;
                        let hx0 = pcg_hash(h_oct2 ^ bitcast<u32>(ix2));
                        let hx1 = pcg_hash(h_oct2 ^ bitcast<u32>(ix2 + 1));
                        n2_00 = clump_val_from_hx(hx0, iy2);
                        n2_10 = clump_val_from_hx(hx1, iy2);
                        n2_01 = clump_val_from_hx(hx0, iy2 + 1);
                        n2_11 = clump_val_from_hx(hx1, iy2 + 1);
                    }
                    let fx2 = u2c - f32(ix2);
                    let fy2 = v2c - f32(iy2);
                    let sx2 = fx2 * fx2 * fx2 * fma(fx2, fma(fx2, 6.0, -15.0), 10.0);
                    let sy2 = fy2 * fy2 * fy2 * fma(fy2, fma(fy2, 6.0, -15.0), 10.0);
                    let n2 = fma(fma(n2_11 - n2_01, sx2, n2_01) - fma(n2_10 - n2_00, sx2, n2_00), sy2, fma(n2_10 - n2_00, sx2, n2_00));

                    let n = fma(0.72, n1, 0.28 * n2) * 3.7;
                    clump_mod = det_exp(fma(u.grain_clumping, n, -0.5 * u.grain_clumping * u.grain_clumping));
                }
                let clump_r = min(radius * u.clump_radius_scale * (0.90 + 0.10 * clamp(clump_mod, 0.5, 1.8)), u.cell_size_um);
                let eff_density = min(u.peak_density * clump_mod, MAX_PEAK_DENSITY);
                add_m = (PI * 0.5) * clump_r * clump_r * eff_density;
            }
            if u.unexposed_shielding_od > 0.0 {
                let base_r = min(radius, u.cell_size_um);
                add_s = (PI / 3.0) * base_r * base_r * u.unexposed_shielding_od;
            }
            if add_m > 0.0 || add_s > 0.0 {
                if bin_i != cur_bin {
                    if cur_bin >= 0 {
                        if cur_mass > 0.0 {
                            atomicAdd(&chem_atomic[layer_plane + u32(cur_bin)], u32(floor(cur_mass * CHEM_FIXED_SCALE + 0.5)));
                        }
                        if cur_screen > 0.0 {
                            atomicAdd(&chem_atomic[screen_plane + u32(cur_bin)], u32(floor(cur_screen * CHEM_FIXED_SCALE + 0.5)));
                        }
                    }
                    cur_bin = bin_i;
                    cur_mass = 0.0;
                    cur_screen = 0.0;
                }
                cur_mass = cur_mass + add_m;
                cur_screen = cur_screen + add_s;
            }
        }
    }

    if cur_bin >= 0 {
        if cur_mass > 0.0 {
            atomicAdd(&chem_atomic[layer_plane + u32(cur_bin)], u32(floor(cur_mass * CHEM_FIXED_SCALE + 0.5)));
        }
        if cur_screen > 0.0 {
            atomicAdd(&chem_atomic[screen_plane + u32(cur_bin)], u32(floor(cur_screen * CHEM_FIXED_SCALE + 0.5)));
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn flush_chem_screening(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.chem_w || gid.y >= u.chem_h {
        return;
    }
    let plane = u.chem_w * u.chem_h;
    let idx = gid.y * u.chem_w + gid.x;
    let inv_scale_area = 1.0 / (CHEM_FIXED_SCALE * u.chem_bin_um * u.chem_bin_um);
    screening_od[idx] = f32(atomicLoad(&chem_atomic[3u * plane + idx])) * inv_scale_area;
}

@compute @workgroup_size(8, 8, 1)
fn finalize_chem_atomic(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.chem_w || gid.y >= u.chem_h {
        return;
    }
    let plane = u.chem_w * u.chem_h;
    let idx = gid.y * u.chem_w + gid.x;
    let inv_scale_area = 1.0 / (CHEM_FIXED_SCALE * u.chem_bin_um * u.chem_bin_um);
    for (var p: u32 = 0u; p < 3u; p = p + 1u) {
        chem_a[p * plane + idx] = f32(atomicLoad(&chem_atomic[p * plane + idx])) * inv_scale_area;
    }
    screening_od[idx] = 0.0;
}

@compute @workgroup_size(8, 8, 1)
fn diffuse_chem_h(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let sigma_bins = u.dir_diffusion_sigma_um / u.chem_bin_um;
    let rad = i32(ceil(3.0 * sigma_bins));
    let inv_2s2 = 0.5 / (sigma_bins * sigma_bins);
    if lidx < 64u && i32(lidx) <= rad {
        w_lut[lidx] = det_exp(-f32(lidx * lidx) * inv_2s2);
    }
    if lidx == 0u && rad == 64 {
        w_lut[64] = det_exp(-4096.0 * inv_2s2);
    }
    workgroupBarrier();

    if gid.x >= u.chem_w || gid.y >= u.chem_h || gid.z >= 3u {
        return;
    }
    let cw = i32(u.chem_w);
    let plane = u.chem_w * u.chem_h;
    let row_off = gid.z * plane + gid.y * u.chem_w;

    chem_a[(3u + gid.z) * plane + gid.y * u.chem_w + gid.x] = chem_a[row_off + gid.x];

    var sum_wv: f32 = 0.0;
    var sum_w: f32 = 0.0;
    for (var dx: i32 = -rad; dx <= rad; dx = dx + 1) {
        let sx = clamp(i32(gid.x) + dx, 0, cw - 1);
        var w: f32;
        if rad <= 64 {
            w = w_lut[u32(abs(dx))];
        } else {
            w = det_exp(-f32(dx * dx) * inv_2s2);
        }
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
fn diffuse_chem_v_and_dir(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let sigma_bins = u.dir_diffusion_sigma_um / u.chem_bin_um;
    let rad = i32(ceil(3.0 * sigma_bins));
    let inv_2s2 = 0.5 / (sigma_bins * sigma_bins);
    if lidx < 64u && i32(lidx) <= rad {
        w_lut[lidx] = det_exp(-f32(lidx * lidx) * inv_2s2);
    }
    if lidx == 0u && rad == 64 {
        w_lut[64] = det_exp(-4096.0 * inv_2s2);
    }
    workgroupBarrier();

    if gid.x >= u.chem_w || gid.y >= u.chem_h {
        return;
    }
    let ch = i32(u.chem_h);
    let plane = u.chem_w * u.chem_h;

    var d0: f32 = 0.0;
    var d1: f32 = 0.0;
    var d2: f32 = 0.0;
    var sum_w: f32 = 0.0;

    for (var dy: i32 = -rad; dy <= rad; dy = dy + 1) {
        let sy = clamp(i32(gid.y) + dy, 0, ch - 1);
        var w: f32;
        if rad <= 64 {
            w = w_lut[u32(abs(dy))];
        } else {
            w = det_exp(-f32(dy * dy) * inv_2s2);
        }
        let off = u32(sy) * u.chem_w + gid.x;
        d0 = d0 + w * chem_b[off];
        d1 = d1 + w * chem_b[plane + off];
        d2 = d2 + w * chem_b[2u * plane + off];
        sum_w = sum_w + w;
    }

    let inv = select(0.0, 1.0 / sum_w, sum_w > 0.0);
    let out_off = gid.y * u.chem_w + gid.x;
    chem_a[out_off] = (u.dir_m00 * d0 + u.dir_m01 * d1 + u.dir_m02 * d2) * inv;
    chem_a[plane + out_off] = (u.dir_m10 * d0 + u.dir_m11 * d1 + u.dir_m12 * d2) * inv;
    chem_a[2u * plane + out_off] = (u.dir_m20 * d0 + u.dir_m21 * d1 + u.dir_m22 * d2) * inv;
}

@compute @workgroup_size(8, 8, 1)
fn generate_and_expose_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.cell_grid_w || gid.y >= u.cell_grid_h {
        return;
    }
    let global_cx = u.cell_origin_x + i32(gid.x);
    let global_cy = u.cell_origin_y + i32(gid.y);
    let cell_idx = gid.y * u.cell_grid_w + gid.x;

    let expected = u.density_per_um2 * u.cell_size_um * u.cell_size_um;
    let use_coupled = u.grain_coupling > 0.0;
    var shared_rng: u32 = 0u;
    var shared_cell_seed: u32 = 0u;
    if use_coupled {
        let tier = u.sublayer_index % 3u;
        shared_rng = rng_from_cell(u.seed ^ 0x517CC1B7u, tier, global_cx, global_cy);
        shared_cell_seed = shared_rng;
    }
    var rng = rng_from_cell(u.seed, u.sublayer_index, global_cx, global_cy);
    let cell_seed = rng;

    var n_coupled: u32 = 0u;
    var total_crystals: u32 = 0u;
    var s_ox: u32 = 0u;
    var s_oy: u32 = 0u;
    var ox_u: u32 = 0u;
    var oy_u: u32 = 0u;
    var jitter_q: i32 = 0;

    if use_coupled {
        let coup = clamp(u.grain_coupling, 0.0, 1.0);
        n_coupled = sample_packed_crystal_count(&shared_rng, expected * coup, u.packing_exclusion);
        let n_indep = sample_packed_crystal_count(&rng, expected * (1.0 - coup), u.packing_exclusion);
        total_crystals = min(n_coupled + n_indep, MAX_CRYSTALS_PER_CELL);
        if u.packing_exclusion > 0.0 {
            s_ox = rng_next_u32(&shared_rng);
            s_oy = rng_next_u32(&shared_rng);
            ox_u = rng_next_u32(&rng);
            oy_u = rng_next_u32(&rng);
            jitter_q = i32(clamp(1.0 - u.packing_exclusion, 0.0, 1.0) * 32768.0);
        }
    } else {
        total_crystals = sample_packed_crystal_count(&rng, expected, u.packing_exclusion);
        if u.packing_exclusion > 0.0 {
            ox_u = rng_next_u32(&rng);
            oy_u = rng_next_u32(&rng);
            jitter_q = i32(clamp(1.0 - u.packing_exclusion, 0.0, 1.0) * 32768.0);
        }
    }

    let parallax_cell = min(0.18 / u.cell_size_um, 0.25);
    let sw = u.scene_slice_w;
    let scene_plane = sw * u.scene_slice_h;
    let inv_frame_w_sw = f32(u.scene_w) / u.frame_w_um;
    let inv_frame_h_sh = f32(u.scene_h) / u.frame_h_um;
    let max_sx = f32(u.scene_w - 1u);
    let max_sy = f32(u.scene_h - 1u);
    let inv_texel_um = 1.0 / u.texel_um;
    let inv_chem_bin = 1.0 / u.chem_bin_um;
    let chem_plane = u.chem_w * u.chem_h;
    let chem_layer_off = u.color_layer * chem_plane;
    let chem_mass_off = (3u + u.color_layer) * chem_plane;

    var cached_sx0: u32 = 0xFFFFFFFFu;
    var cached_sy0: u32 = 0u;
    var sc_e00: f32 = 0.0;
    var sc_e10: f32 = 0.0;
    var sc_e01: f32 = 0.0;
    var sc_e11: f32 = 0.0;

    var cached_scr_x0: u32 = 0xFFFFFFFFu;
    var cached_scr_y0: u32 = 0u;
    var scr00: f32 = 0.0;
    var scr10: f32 = 0.0;
    var scr01: f32 = 0.0;
    var scr11: f32 = 0.0;

    var cached_ch_x0: u32 = 0xFFFFFFFFu;
    var cached_ch_y0: u32 = 0u;
    var in00: f32 = 0.0;
    var in10: f32 = 0.0;
    var in01: f32 = 0.0;
    var in11: f32 = 0.0;
    var lm00: f32 = 0.0;
    var lm10: f32 = 0.0;
    var lm01: f32 = 0.0;
    var lm11: f32 = 0.0;

    let clump_seed = u.seed ^ 0xA511E9B3u;
    let h_oct1 = pcg_hash(clump_seed ^ 0x9E3779B9u);
    let h_oct2 = pcg_hash(clump_seed ^ (2u * 0x9E3779B9u));
    var c_ix1: i32 = 0x7FFFFFFF;
    var c_iy1: i32 = 0;
    var n1_00: f32 = 0.0;
    var n1_10: f32 = 0.0;
    var n1_01: f32 = 0.0;
    var n1_11: f32 = 0.0;
    var c_ix2: i32 = 0x7FFFFFFF;
    var c_iy2: i32 = 0;
    var n2_00: f32 = 0.0;
    var n2_10: f32 = 0.0;
    var n2_01: f32 = 0.0;
    var n2_11: f32 = 0.0;

    var dev_count: u32 = 0u;
    var unexp_count: u32 = 0u;
    var bb_min_x: f32 = 2.0;
    var bb_max_x: f32 = -1.0;
    var bb_min_y: f32 = 2.0;
    var bb_max_y: f32 = -1.0;
    let min_screen_norm = u.texel_um / u.cell_size_um;
    let has_screen = u.unexposed_shielding_od > 0.0;
    let base_idx = cell_idx * MAX_CRYSTALS_PER_CELL;

    for (var i: u32 = 0u; i < total_crystals; i = i + 1u) {
        var rx: f32;
        var ry: f32;
        var z: f32;
        var dev_rng: u32;
        if use_coupled && i < n_coupled {
            var rx_b: f32;
            var ry_b: f32;
            if u.packing_exclusion <= 0.0 {
                rx_b = rng_next_f32(&shared_rng);
                ry_b = rng_next_f32(&shared_rng);
            } else {
                let jx_u = rng_next_u32(&shared_rng);
                let jy_u = rng_next_u32(&shared_rng);
                let jx_s = (i32(jx_u >> 16u) - 32768) * jitter_q;
                let jy_s = (i32(jy_u >> 16u) - 32768) * jitter_q;
                let bx_u = s_ox + i * 3242174889u + (bitcast<u32>(jx_s) << 1u);
                let by_u = s_oy + i * 2447445414u + (bitcast<u32>(jy_s) << 1u);
                rx_b = f32(bx_u >> 8u) * (1.0 / 16777216.0);
                ry_b = f32(by_u >> 8u) * (1.0 / 16777216.0);
            }
            z = rng_normal(&shared_rng);
            let jx = (rng_next_f32(&rng) - 0.5) * 2.0 * parallax_cell;
            let jy = (rng_next_f32(&rng) - 0.5) * 2.0 * parallax_cell;
            let px = rx_b + jx;
            let py = ry_b + jy;
            let fx = select(px, select(-px, 2.0 - px, px >= 1.0), px < 0.0 || px >= 1.0);
            let fy = select(py, select(-py, 2.0 - py, py >= 1.0), py < 0.0 || py >= 1.0);
            rx = clamp(fx, 0.0003, 0.9995);
            ry = clamp(fy, 0.0003, 0.9995);
            dev_rng = rng_from_crystal(shared_cell_seed, i);
        } else {
            let li = select(i, i - n_coupled, use_coupled);
            if u.packing_exclusion <= 0.0 {
                rx = rng_next_f32(&rng);
                ry = rng_next_f32(&rng);
            } else {
                let jx_u = rng_next_u32(&rng);
                let jy_u = rng_next_u32(&rng);
                let jx_s = (i32(jx_u >> 16u) - 32768) * jitter_q;
                let jy_s = (i32(jy_u >> 16u) - 32768) * jitter_q;
                let bx_u = ox_u + li * 3242174889u + (bitcast<u32>(jx_s) << 1u);
                let by_u = oy_u + li * 2447445414u + (bitcast<u32>(jy_s) << 1u);
                rx = f32(bx_u >> 8u) * (1.0 / 16777216.0);
                ry = f32(by_u >> 8u) * (1.0 / 16777216.0);
            }
            z = rng_normal(&rng);
            dev_rng = rng_from_crystal(cell_seed, li);
        }
        let radius = u.radius_median_um * det_exp(u.radius_sigma_ln * z);

        let x_um = (f32(global_cx) + rx) * u.cell_size_um;
        let y_um = (f32(global_cy) + ry) * u.cell_size_um;
        let su = clamp(fma(x_um, inv_frame_w_sw, -0.5), 0.0, max_sx);
        let sv = clamp(fma(y_um, inv_frame_h_sh, -0.5), 0.0, max_sy);
        let sx0 = u32(floor(su));
        let sy0 = u32(floor(sv));
        if sx0 != cached_sx0 || sy0 != cached_sy0 {
            cached_sx0 = sx0;
            cached_sy0 = sy0;
            let sx1 = min(sx0 + 1u, u.scene_w - 1u);
            let sy1 = min(sy0 + 1u, u.scene_h - 1u);
            let lx0 = sx0 - u.scene_offset_x;
            let lx1 = sx1 - u.scene_offset_x;
            let ly0 = sy0 - u.scene_offset_y;
            let ly1 = sy1 - u.scene_offset_y;
            let i00 = ly0 * sw + lx0;
            let i10 = ly0 * sw + lx1;
            let i01 = ly1 * sw + lx0;
            let i11 = ly1 * sw + lx1;
            sc_e00 = fma(max(scene_rgb[i00], 0.0), u.spec_sens_r, fma(max(scene_rgb[scene_plane + i00], 0.0), u.spec_sens_g, max(scene_rgb[2u * scene_plane + i00], 0.0) * u.spec_sens_b));
            sc_e10 = fma(max(scene_rgb[i10], 0.0), u.spec_sens_r, fma(max(scene_rgb[scene_plane + i10], 0.0), u.spec_sens_g, max(scene_rgb[2u * scene_plane + i10], 0.0) * u.spec_sens_b));
            sc_e01 = fma(max(scene_rgb[i01], 0.0), u.spec_sens_r, fma(max(scene_rgb[scene_plane + i01], 0.0), u.spec_sens_g, max(scene_rgb[2u * scene_plane + i01], 0.0) * u.spec_sens_b));
            sc_e11 = fma(max(scene_rgb[i11], 0.0), u.spec_sens_r, fma(max(scene_rgb[scene_plane + i11], 0.0), u.spec_sens_g, max(scene_rgb[2u * scene_plane + i11], 0.0) * u.spec_sens_b));
        }
        let sfx = su - f32(sx0);
        let sfy = sv - f32(sy0);
        let ir0 = fma(sc_e10 - sc_e00, sfx, sc_e00);
        let ir1 = fma(sc_e11 - sc_e01, sfx, sc_e01);
        var irrad = max(fma(ir1 - ir0, sfy, ir0), 0.0) * u.exposure_scale;

        let local_x_um = u.cell_grid_offset_x_um + (f32(gid.x) + rx) * u.cell_size_um;
        let local_y_um = u.cell_grid_offset_y_um + (f32(gid.y) + ry) * u.cell_size_um;
        if u.screening_enabled != 0u {
            let sru = clamp(fma(local_x_um, inv_texel_um, -0.5), 0.0, f32(u.grid_w - 1u));
            let srv = clamp(fma(local_y_um, inv_texel_um, -0.5), 0.0, f32(u.grid_h - 1u));
            let srx0 = u32(floor(sru));
            let sry0 = u32(floor(srv));
            if srx0 != cached_scr_x0 || sry0 != cached_scr_y0 {
                cached_scr_x0 = srx0;
                cached_scr_y0 = sry0;
                let srx1 = min(srx0 + 1u, u.grid_w - 1u);
                let sry1 = min(sry0 + 1u, u.grid_h - 1u);
                scr00 = screening_od[sry0 * u.grid_w + srx0];
                scr10 = screening_od[sry0 * u.grid_w + srx1];
                scr01 = screening_od[sry1 * u.grid_w + srx0];
                scr11 = screening_od[sry1 * u.grid_w + srx1];
            }
            let srfx = sru - f32(srx0);
            let srfy = srv - f32(sry0);
            let sc0 = fma(scr10 - scr00, srfx, scr00);
            let sc1 = fma(scr11 - scr01, srfx, scr01);
            irrad = irrad * pow10_neg_screening(max(fma(sc1 - sc0, srfy, sc0), 0.0));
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
                let chem_x_um = local_x_um + (u.grid_origin_x_um - u.chem_origin_x_um);
                let chem_y_um = local_y_um + (u.grid_origin_y_um - u.chem_origin_y_um);
                let cu = clamp(fma(chem_x_um, inv_chem_bin, -0.5), 0.0, f32(u.chem_w - 1u));
                let cv = clamp(fma(chem_y_um, inv_chem_bin, -0.5), 0.0, f32(u.chem_h - 1u));
                let cx0 = u32(floor(cu));
                let cy0 = u32(floor(cv));
                if cx0 != cached_ch_x0 || cy0 != cached_ch_y0 {
                    cached_ch_x0 = cx0;
                    cached_ch_y0 = cy0;
                    let cx1 = min(cx0 + 1u, u.chem_w - 1u);
                    let cy1 = min(cy0 + 1u, u.chem_h - 1u);
                    let i00 = cy0 * u.chem_w + cx0;
                    let i10 = cy0 * u.chem_w + cx1;
                    let i01 = cy1 * u.chem_w + cx0;
                    let i11 = cy1 * u.chem_w + cx1;
                    in00 = chem_a[chem_layer_off + i00];
                    in10 = chem_a[chem_layer_off + i10];
                    in01 = chem_a[chem_layer_off + i01];
                    in11 = chem_a[chem_layer_off + i11];
                    lm00 = chem_a[chem_mass_off + i00];
                    lm10 = chem_a[chem_mass_off + i10];
                    lm01 = chem_a[chem_mass_off + i01];
                    lm11 = chem_a[chem_mass_off + i11];
                }
                let cfx = cu - f32(cx0);
                let cfy = cv - f32(cy0);
                let ic0 = fma(in10 - in00, cfx, in00);
                let ic1 = fma(in11 - in01, cfx, in01);
                let inhib = max(fma(ic1 - ic0, cfy, ic0), 0.0);
                let mc0 = fma(lm10 - lm00, cfx, lm00);
                let mc1 = fma(lm11 - lm01, cfx, lm01);
                let local_mass = max(fma(mc1 - mc0, cfy, mc0), 0.0);
                let inhib_sat = inhib / (1.0 + 0.30 * inhib);
                let dir_mod = 1.0 / (1.0 + u.exhaustion_strength * inhib_sat);
                let dep_mod = 1.0 / (1.0 + u.coupler_depletion_strength * local_mass);
                eff_density = min(u.peak_density * dir_mod * dep_mod, MAX_PEAK_DENSITY);
                let dir_r_scale = 0.85 + 0.15 * clamp(dir_mod, 0.5, 1.5);
                let dep_r_scale = 0.80 + 0.20 * dep_mod;
                eff_clump_r = radius * u.clump_radius_scale * dir_r_scale * dep_r_scale;
            }
            var clump_mod: f32 = 1.0;
            if u.grain_clumping > 0.0 {
                let u1c = x_um / 3.5;
                let v1c = y_um / 3.5;
                let ix1 = i32(floor(u1c));
                let iy1 = i32(floor(v1c));
                if ix1 != c_ix1 || iy1 != c_iy1 {
                    c_ix1 = ix1;
                    c_iy1 = iy1;
                    let hx0 = pcg_hash(h_oct1 ^ bitcast<u32>(ix1));
                    let hx1 = pcg_hash(h_oct1 ^ bitcast<u32>(ix1 + 1));
                    n1_00 = clump_val_from_hx(hx0, iy1);
                    n1_10 = clump_val_from_hx(hx1, iy1);
                    n1_01 = clump_val_from_hx(hx0, iy1 + 1);
                    n1_11 = clump_val_from_hx(hx1, iy1 + 1);
                }
                let fx1 = u1c - f32(ix1);
                let fy1 = v1c - f32(iy1);
                let sx1 = fx1 * fx1 * fx1 * fma(fx1, fma(fx1, 6.0, -15.0), 10.0);
                let sy1 = fy1 * fy1 * fy1 * fma(fy1, fma(fy1, 6.0, -15.0), 10.0);
                let n1 = fma(fma(n1_11 - n1_01, sx1, n1_01) - fma(n1_10 - n1_00, sx1, n1_00), sy1, fma(n1_10 - n1_00, sx1, n1_00));

                let u2c = x_um / 7.0;
                let v2c = y_um / 7.0;
                let ix2 = i32(floor(u2c));
                let iy2 = i32(floor(v2c));
                if ix2 != c_ix2 || iy2 != c_iy2 {
                    c_ix2 = ix2;
                    c_iy2 = iy2;
                    let hx0 = pcg_hash(h_oct2 ^ bitcast<u32>(ix2));
                    let hx1 = pcg_hash(h_oct2 ^ bitcast<u32>(ix2 + 1));
                    n2_00 = clump_val_from_hx(hx0, iy2);
                    n2_10 = clump_val_from_hx(hx1, iy2);
                    n2_01 = clump_val_from_hx(hx0, iy2 + 1);
                    n2_11 = clump_val_from_hx(hx1, iy2 + 1);
                }
                let fx2 = u2c - f32(ix2);
                let fy2 = v2c - f32(iy2);
                let sx2 = fx2 * fx2 * fx2 * fma(fx2, fma(fx2, 6.0, -15.0), 10.0);
                let sy2 = fy2 * fy2 * fy2 * fma(fy2, fma(fy2, 6.0, -15.0), 10.0);
                let n2 = fma(fma(n2_11 - n2_01, sx2, n2_01) - fma(n2_10 - n2_00, sx2, n2_00), sy2, fma(n2_10 - n2_00, sx2, n2_00));

                let n = fma(0.72, n1, 0.28 * n2) * 3.7;
                clump_mod = det_exp(fma(u.grain_clumping, n, -0.5 * u.grain_clumping * u.grain_clumping));
            }
            eff_density = min(eff_density * clump_mod, MAX_PEAK_DENSITY);
            eff_clump_r = eff_clump_r * (0.90 + 0.10 * clamp(clump_mod, 0.5, 1.8));
            let clump_r_norm = clamp(eff_clump_r / u.cell_size_um, 0.0, 1.0);
            let raw_d = clamp(eff_density / MAX_PEAK_DENSITY, 0.0, 1.0);
            let density_norm = max(raw_d, select(0.0, 1.0 / 65535.0, u.peak_density > 0.0));
            let infl_r = max(
                clump_r_norm,
                select(0.0, clamp(max(r_norm, min_screen_norm), 0.0, 1.0), has_screen)
            ) + 0.004;
            bb_min_x = min(bb_min_x, rx - infl_r);
            bb_max_x = max(bb_max_x, rx + infl_r);
            bb_min_y = min(bb_min_y, ry - infl_r);
            bb_max_y = max(bb_max_y, ry + infl_r);
            cell_crystals[base_idx + dev_count] = vec2<u32>(
                pack_pos_r(rx, ry, r_norm),
                pack_u16x2(clump_r_norm, density_norm)
            );
            dev_count = dev_count + 1u;
        } else if has_screen {
            let infl_r = clamp(max(r_norm, min_screen_norm), 0.0, 1.0) + 0.004;
            bb_min_x = min(bb_min_x, rx - infl_r);
            bb_max_x = max(bb_max_x, rx + infl_r);
            bb_min_y = min(bb_min_y, ry - infl_r);
            bb_max_y = max(bb_max_y, ry + infl_r);
            cell_crystals[base_idx + (MAX_CRYSTALS_PER_CELL - 1u - unexp_count)] = vec2<u32>(
                pack_pos_r(rx, ry, r_norm),
                0u
            );
            unexp_count = unexp_count + 1u;
        }
    }

    var packed_bb: u32 = 0u;
    if dev_count + unexp_count > 0u {
        let q_min_x = u32(clamp(floor((bb_min_x + 1.05) * (255.0 / 3.10)), 0.0, 255.0));
        let q_max_x = u32(clamp(ceil((bb_max_x + 1.05) * (255.0 / 3.10)), 0.0, 255.0));
        let q_min_y = u32(clamp(floor((bb_min_y + 1.05) * (255.0 / 3.10)), 0.0, 255.0));
        let q_max_y = u32(clamp(ceil((bb_max_y + 1.05) * (255.0 / 3.10)), 0.0, 255.0));
        packed_bb = q_min_x | (q_max_x << 8u) | (q_min_y << 16u) | (q_max_y << 24u);
    }
    cell_counts[cell_idx] = vec2<u32>(dev_count | (unexp_count << 16u), packed_bb);
}

@compute @workgroup_size(8, 8, 1)
fn accumulate_sublayer_dye(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.grid_w || gid.y >= u.grid_h {
        return;
    }

    let tex_x_um = (f32(gid.x) + 0.5) * u.texel_um;
    let tex_y_um = (f32(gid.y) + 0.5) * u.texel_um;
    let inv_cell_size = 1.0 / u.cell_size_um;
    let cell_size2 = u.cell_size_um * u.cell_size_um;
    let tex_cell_x = (tex_x_um - u.cell_grid_offset_x_um) * inv_cell_size;
    let tex_cell_y = (tex_y_um - u.cell_grid_offset_y_um) * inv_cell_size;

    let home_lx = i32(floor(tex_cell_x));
    let home_ly = i32(floor(tex_cell_y));

    var added_d: f32 = 0.0;
    var added_screen: f32 = 0.0;
    let has_screen = u.unexposed_shielding_od > 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let ly = home_ly + dy;
        if ly < 0 || ly >= i32(u.cell_grid_h) {
            continue;
        }
        let qy = (tex_cell_y - f32(ly) + 1.05) * (255.0 / 3.10);
        let row_cell_off = u32(ly) * u.cell_grid_w;
        let cy_base = fma(f32(ly), u.cell_size_um, u.cell_grid_offset_y_um);

        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let lx = home_lx + dx;
            if lx < 0 || lx >= i32(u.cell_grid_w) {
                continue;
            }
            let cell_idx = row_cell_off + u32(lx);
            let cell_meta = cell_counts[cell_idx];
            if cell_meta.x == 0u {
                continue;
            }
            let bb = cell_meta.y;
            let qx = (tex_cell_x - f32(lx) + 1.05) * (255.0 / 3.10);
            if qx < f32(bb & 0xFFu) || qx > f32((bb >> 8u) & 0xFFu) || qy < f32((bb >> 16u) & 0xFFu) || qy > f32(bb >> 24u) {
                continue;
            }

            let dev_count = cell_meta.x & 0xFFFFu;
            let base = cell_idx * MAX_CRYSTALS_PER_CELL;
            let cx_base = fma(f32(lx), u.cell_size_um, u.cell_grid_offset_x_um);

            for (var c: u32 = 0u; c < dev_count; c = c + 1u) {
                let packed = cell_crystals[base + c];
                let pos_r = unpack_pos_r(packed.x);
                let cx_local_um = fma(pos_r.x, u.cell_size_um, cx_base);
                let cy_local_um = fma(pos_r.y, u.cell_size_um, cy_base);
                let dx_um = tex_x_um - cx_local_um;
                let dy_um = tex_y_um - cy_local_um;
                let dist2 = dx_um * dx_um + dy_um * dy_um;
                if dist2 >= cell_size2 {
                    continue;
                }
                let props = unpack_u16x2(packed.y);
                let clump_r = props.x * u.cell_size_um;
                let peak_d = props.y * MAX_PEAK_DENSITY;
                if peak_d > 0.0 && clump_r > 1e-6 {
                    let r2 = clump_r * clump_r;
                    if dist2 < r2 {
                        let t = 1.0 - dist2 / r2;
                        added_d = added_d + peak_d * t * t * (3.0 - 2.0 * t);
                    }
                }
                if has_screen {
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

            if has_screen {
                let unexp_count = cell_meta.x >> 16u;
                let start_unexp = MAX_CRYSTALS_PER_CELL - unexp_count;
                for (var c: u32 = start_unexp; c < MAX_CRYSTALS_PER_CELL; c = c + 1u) {
                    let packed_x = cell_crystals[base + c].x;
                    let pos_r = unpack_pos_r(packed_x);
                    let cx_local_um = fma(pos_r.x, u.cell_size_um, cx_base);
                    let cy_local_um = fma(pos_r.y, u.cell_size_um, cy_base);
                    let dx_um = tex_x_um - cx_local_um;
                    let dy_um = tex_y_um - cy_local_um;
                    let dist2 = dx_um * dx_um + dy_um * dy_um;
                    if dist2 < cell_size2 {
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
    }

    let plane = u.grid_w * u.grid_h;
    let idx = gid.y * u.grid_w + gid.x;
    if u.mask_enabled != 0u || u.readout_mode != 0u {
        let c_idx = min(u.color_layer, 2u);
        let off = c_idx * plane + idx;
        optical_density[off] = optical_density[off] + added_d;
    } else {
        optical_density[idx] = optical_density[idx] + added_d * u.dye_r;
        optical_density[plane + idx] = optical_density[plane + idx] + added_d * u.dye_g;
        optical_density[2u * plane + idx] = optical_density[2u * plane + idx] + added_d * u.dye_b;
    }
    if has_screen {
        screening_od[idx] = screening_od[idx] + added_screen;
    }
}

@compute @workgroup_size(8, 8, 1)
fn diffuse_dye_h(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let sigma_tex = u.dye_diff_sigma_um / u.texel_um;
    let rad = i32(ceil(3.0 * sigma_tex));
    let inv_2s2 = 0.5 / (sigma_tex * sigma_tex);
    if lidx < 64u && i32(lidx) <= rad {
        w_lut[lidx] = det_exp(-f32(lidx * lidx) * inv_2s2);
    }
    if lidx == 0u && rad == 64 {
        w_lut[64] = det_exp(-4096.0 * inv_2s2);
    }
    workgroupBarrier();

    if gid.x >= u.grid_w || gid.y >= u.grid_h {
        return;
    }
    let c = min(u.color_layer, 2u);
    let gw = i32(u.grid_w);
    let row_off = gid.y * u.grid_w;
    let plane_off = c * (u.grid_w * u.grid_h) + row_off;

    var sum_wv: f32 = 0.0;
    var sum_w: f32 = 0.0;
    for (var dx: i32 = -rad; dx <= rad; dx = dx + 1) {
        let sx = clamp(i32(gid.x) + dx, 0, gw - 1);
        var w: f32;
        if rad <= 64 {
            w = w_lut[u32(abs(dx))];
        } else {
            w = det_exp(-f32(dx * dx) * inv_2s2);
        }
        sum_wv = sum_wv + w * optical_density[plane_off + u32(sx)];
        sum_w = sum_w + w;
    }
    screening_od[row_off + gid.x] = select(0.0, sum_wv / sum_w, sum_w > 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn diffuse_dye_v(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let sigma_tex = u.dye_diff_sigma_um / u.texel_um;
    let rad = i32(ceil(3.0 * sigma_tex));
    let inv_2s2 = 0.5 / (sigma_tex * sigma_tex);
    if lidx < 64u && i32(lidx) <= rad {
        w_lut[lidx] = det_exp(-f32(lidx * lidx) * inv_2s2);
    }
    if lidx == 0u && rad == 64 {
        w_lut[64] = det_exp(-4096.0 * inv_2s2);
    }
    workgroupBarrier();

    if gid.x >= u.grid_w || gid.y >= u.grid_h {
        return;
    }
    let c = min(u.color_layer, 2u);
    let gh = i32(u.grid_h);
    let plane_off = c * (u.grid_w * u.grid_h);

    var sum_wv: f32 = 0.0;
    var sum_w: f32 = 0.0;
    for (var dy: i32 = -rad; dy <= rad; dy = dy + 1) {
        let sy = clamp(i32(gid.y) + dy, 0, gh - 1);
        var w: f32;
        if rad <= 64 {
            w = w_lut[u32(abs(dy))];
        } else {
            w = det_exp(-f32(dy * dy) * inv_2s2);
        }
        sum_wv = sum_wv + w * screening_od[u32(sy) * u.grid_w + gid.x];
        sum_w = sum_w + w;
    }
    optical_density[plane_off + gid.y * u.grid_w + gid.x] = select(0.0, sum_wv / sum_w, sum_w > 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn resolve_dye_and_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.grid_w || gid.y >= u.grid_h {
        return;
    }
    let plane = u.grid_w * u.grid_h;
    let idx = gid.y * u.grid_w + gid.x;
    let d_c = optical_density[idx];
    let d_m = optical_density[plane + idx];
    let d_y = optical_density[2u * plane + idx];
    let mc = det_exp(-u.mask_bleach_c * d_c);
    let mm = det_exp(-u.mask_bleach_m * d_m);
    optical_density[idx] = u.base_d_min_r + d_c * u.dye_c_r + d_m * u.dye_m_r + d_y * u.dye_y_r;
    optical_density[plane + idx] = u.clear_base_g
        + u.mask_c_g * mc
        + d_c * u.dye_c_g
        + d_m * u.dye_m_g
        + d_y * u.dye_y_g;
    optical_density[2u * plane + idx] = u.clear_base_b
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
    let plane = u.grid_w * u.grid_h;
    let idx = gid.y * u.grid_w + gid.x;
    let raw_mode = u.mask_enabled != 0u || u.readout_mode != 0u;
    let floor_r = u.base_d_min_r;
    let floor_g = select(u.base_d_min_g, u.clear_base_g, raw_mode);
    let floor_b = select(u.base_d_min_b, u.clear_base_b, raw_mode);

    if u.readout_mode != 0u {
        let d_c = optical_density[idx];
        let d_m = optical_density[plane + idx];
        let d_y = optical_density[2u * plane + idx];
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
        optical_density[idx] = tr;
        optical_density[plane + idx] = tg;
        optical_density[2u * plane + idx] = tb;
    } else {
        let dr = callier_effective_density(optical_density[idx], floor_r, u.callier_q, u.callier_saturation);
        let dg = callier_effective_density(optical_density[plane + idx], floor_g, u.callier_q, u.callier_saturation);
        let db = callier_effective_density(optical_density[2u * plane + idx], floor_b, u.callier_q, u.callier_saturation);

        optical_density[idx] = exp(-LN_10 * dr);
        optical_density[plane + idx] = exp(-LN_10 * dg);
        optical_density[2u * plane + idx] = exp(-LN_10 * db);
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

    let plane = u.grid_w * u.grid_h;
    var wx_arr: array<f32, 64>;
    let nx = tx_max - tx_min + 1;
    let use_wx_arr = nx <= 64;
    if use_wx_arr {
        for (var tx: i32 = tx_min; tx <= tx_max; tx = tx + 1) {
            let tx_um = u.grid_origin_x_um + (f32(tx) + 0.5) * u.texel_um;
            let dx = tx_um - px_um;
            wx_arr[tx - tx_min] = exp(-(dx * dx) * inv_2sigma2);
        }
    }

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
                var wx: f32;
                if use_wx_arr {
                    wx = wx_arr[tx - tx_min];
                } else {
                    wx = exp(-(dx * dx) * inv_2sigma2);
                }
                let w = wy * wx;
                let idx = row_off + u32(tx);
                sum_wt.x = sum_wt.x + w * optical_density[idx];
                sum_wt.y = sum_wt.y + w * optical_density[plane + idx];
                sum_wt.z = sum_wt.z + w * optical_density[2u * plane + idx];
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
