/// Maximum crystal peak optical density supported by fixed-point u16 packing.
pub const MAX_PEAK_DENSITY: f32 = 16.0;

const TWO_PI: f32 = 6.283_185_5;

/// Stateless 32-bit PCG-RXS-M-XS-32 hash, identical in Rust and WGSL.
#[inline]
pub fn pcg_hash(input: u32) -> u32 {
    let state = input
        .wrapping_mul(747_796_405u32)
        .wrapping_add(2_891_336_453u32);
    let word = ((state >> ((state >> 28u32).wrapping_add(4u32))) ^ state).wrapping_mul(277_803_737u32);
    (word >> 22u32) ^ word
}

/// Deterministic per-cell 32-bit PRNG matching the WGSL compute shader bit-for-bit.
#[derive(Debug, Clone, Copy)]
pub struct CellRng {
    state: u32,
}

impl CellRng {
    /// Seeds a PRNG deterministically from global `(seed, sublayer, cx, cy)`.
    #[inline]
    pub fn from_cell(seed: u32, sublayer: u32, cx: i32, cy: i32) -> Self {
        let mut h = pcg_hash(seed ^ sublayer.wrapping_mul(0x9E37_79B9u32));
        h = pcg_hash(h ^ (cx as u32));
        h = pcg_hash(h ^ (cy as u32));
        Self { state: h | 1u32 }
    }

    /// Generates the next uniformly distributed 32-bit unsigned integer.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(747_796_405u32)
            .wrapping_add(2_891_336_453u32);
        let word = ((old >> ((old >> 28u32).wrapping_add(4u32))) ^ old).wrapping_mul(277_803_737u32);
        (word >> 22u32) ^ word
    }

    /// Generates a uniform `f32` in `[0.0, 1.0)` using the top 24 bits.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8u32) as f32) * (1.0 / 16_777_216.0)
    }

    /// Samples a standard normal variate `N(0, 1)` via Box-Muller using deterministic `det_ln`
    /// and `det_cos_turns` so CPU and Metal GPU agree without fast-math drift.
    #[inline]
    pub fn sample_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * det_ln(u1)).sqrt() * det_cos_turns(u2)
    }

    /// Samples a `Poisson(lambda)` integer count using Knuth's exact method for
    /// `lambda <= 36.0` and normal approximation above `36.0`.
    #[inline]
    pub fn sample_poisson(&mut self, lambda: f32) -> u32 {
        if lambda <= 0.0 {
            return 0;
        }
        if lambda <= 36.0 {
            let l = det_exp(-lambda);
            let mut k = 0u32;
            let mut p = 1.0f32;
            loop {
                p *= self.next_f32().max(1e-7);
                if p <= l || k >= 255u32 {
                    break;
                }
                k += 1u32;
            }
            k
        } else {
            let approx = (lambda + lambda.sqrt() * self.sample_normal()).round();
            if approx < 0.0 { 0 } else { approx as u32 }
        }
    }

    /// Returns the current internal PRNG state (e.g. right after `from_cell`) for deriving
    /// independent per-crystal streams.
    #[inline]
    pub fn state_word(&self) -> u32 {
        self.state
    }

    /// Derives an independent per-crystal PRNG stream from the cell's initial seed word and
    /// crystal index `crystal_idx`, preventing variable-length exposure draws from cascading
    /// into subsequent crystals in the same cell.
    #[inline]
    pub fn from_crystal(cell_seed: u32, crystal_idx: u32) -> Self {
        Self {
            state: pcg_hash(cell_seed ^ crystal_idx.wrapping_mul(0x85EB_CA6Bu32)) | 1u32,
        }
    }

    /// Exact test `Poisson(lambda) >= threshold` using Knuth's method, stopping as soon as
    /// `k == threshold` (identical probability to `sample_poisson(lambda) >= threshold`,
    /// without extra loop iterations when `k > threshold`).
    #[inline]
    pub fn sample_poisson_at_least(&mut self, lambda: f32, threshold: u32) -> bool {
        if threshold == 0 {
            return true;
        }
        if lambda <= 0.0 {
            return false;
        }
        if lambda >= 36.0 {
            return true;
        }
        let l = det_exp(-lambda);
        let mut p = 1.0f32;
        for _ in 0..threshold {
            p *= self.next_f32().max(1e-7);
            if p <= l {
                return false;
            }
        }
        true
    }
}

/// Samples the per-cell crystal count with optional steric hard-core packing.
/// When `packing_exclusion <= 0.0`, reduces bit-for-bit to `Poisson(expected).min(max_crystals)`.
/// When `packing_exclusion > 0.0`, preserves exact mean `expected` while reducing count
/// variance (sub-Poissonian hard-core compressibility `S(0) < 1`).
#[inline]
pub fn sample_packed_crystal_count(
    rng: &mut CellRng,
    expected: f32,
    packing_exclusion: f32,
    max_crystals: u32,
) -> u32 {
    if packing_exclusion <= 0.0 {
        return rng.sample_poisson(expected).min(max_crystals);
    }
    let s = (packing_exclusion * 0.85).clamp(0.0, 0.85);
    let mu_det = expected * s;
    let mu_pois = (expected - mu_det).max(0.0);
    let det_floor = mu_det.floor() as u32;
    let det_frac = mu_det - (det_floor as f32);
    let det_extra = u32::from(rng.next_f32() < det_frac);
    let n_pois = rng.sample_poisson(mu_pois);
    (det_floor + det_extra + n_pois).min(max_crystals)
}

/// Computes bit-exact toroidal R2 (plastic-constant) blue-noise coordinates in `[0, 1)^2`
/// blended with uniform random jitter controlled by `packing_exclusion`, using exact 32-bit
/// integer wrapping so Rust CPU and WGSL GPU agree bit-for-bit with zero wrap ambiguity.
#[inline]
pub fn sample_packed_crystal_pos(
    rng: &mut CellRng,
    i: u32,
    ox_u: u32,
    oy_u: u32,
    jitter_q: i32,
    packing_exclusion: f32,
) -> (f32, f32) {
    if packing_exclusion <= 0.0 {
        return (rng.next_f32(), rng.next_f32());
    }
    let jx_u = rng.next_u32();
    let jy_u = rng.next_u32();
    let jx_s = ((jx_u >> 16) as i32 - 32768) * jitter_q;
    let jy_s = ((jy_u >> 16) as i32 - 32768) * jitter_q;
    let bx_u = ox_u
        .wrapping_add(i.wrapping_mul(0xC13F_A9A9u32))
        .wrapping_add((jx_s as u32) << 1);
    let by_u = oy_u
        .wrapping_add(i.wrapping_mul(0x91E1_0DA6u32))
        .wrapping_add((jy_s as u32) << 1);
    let rx = ((bx_u >> 8) as f32) * (1.0 / 16_777_216.0);
    let ry = ((by_u >> 8) as f32) * (1.0 / 16_777_216.0);
    (rx, ry)
}

/// Packs normalized cell-local coordinates `[0, 1]^2` into two 16-bit unsigned lanes.
#[inline]
pub fn pack_crystal_pos(rx: f32, ry: f32) -> u32 {
    let qx = (rx.clamp(0.0, 1.0) * 65535.0).round() as u32;
    let qy = (ry.clamp(0.0, 1.0) * 65535.0).round() as u32;
    (qy << 16u32) | qx
}

/// Unpacks normalized cell-local coordinates from `pack_crystal_pos`.
#[inline]
pub fn unpack_crystal_pos(packed: u32) -> (f32, f32) {
    let rx = ((packed & 0xFFFFu32) as f32) * (1.0 / 65535.0);
    let ry = ((packed >> 16u32) as f32) * (1.0 / 65535.0);
    (rx, ry)
}

/// Packs normalized clump radius `[0, 1]` and peak density `[0, 1]` into two `u16` lanes.
#[inline]
pub fn pack_crystal_props(clump_r_norm: f32, density_norm: f32) -> u32 {
    let qr = (clump_r_norm.clamp(0.0, 1.0) * 65535.0).round() as u32;
    let qd = (density_norm.clamp(0.0, 1.0) * 65535.0).round() as u32;
    (qd << 16u32) | qr
}

/// Unpacks normalized clump radius and peak density from `pack_crystal_props`.
#[inline]
pub fn unpack_crystal_props(packed: u32) -> (f32, f32) {
    let r_norm = ((packed & 0xFFFFu32) as f32) * (1.0 / 65535.0);
    let d_norm = ((packed >> 16u32) as f32) * (1.0 / 65535.0);
    (r_norm, d_norm)
}

/// Packs normalized cell-local coordinates `[0, 1]^2` (11 bits each) and unexposed
/// crystal radius `[0, 1]` (10 bits) into a single `u32`.
#[inline]
pub fn pack_crystal_pos_and_r(rx: f32, ry: f32, r_norm: f32) -> u32 {
    let qx = (rx.clamp(0.0, 1.0) * 2047.0).round() as u32;
    let qy = (ry.clamp(0.0, 1.0) * 2047.0).round() as u32;
    let qr = (r_norm.clamp(0.0, 1.0) * 1023.0).round() as u32;
    (qy << 21u32) | (qx << 10u32) | qr
}

/// Unpacks `(rx, ry, r_norm)` from `pack_crystal_pos_and_r`.
#[inline]
pub fn unpack_crystal_pos_and_r(packed: u32) -> (f32, f32, f32) {
    let r_norm = ((packed & 0x3FFu32) as f32) * (1.0 / 1023.0);
    let rx = (((packed >> 10u32) & 0x7FFu32) as f32) * (1.0 / 2047.0);
    let ry = ((packed >> 21u32) as f32) * (1.0 / 2047.0);
    (rx, ry, r_norm)
}

/// Deterministic `10^(-d)` approximation for `d >= 0`, identical across CPU and Metal GPU
/// without relying on Metal fast-math `exp`.
#[inline]
pub fn pow10_neg_screening(d: f32) -> f32 {
    let x = (d.max(0.0) * std::f32::consts::LN_10).min(12.0);
    let y = x * 0.25;
    let p = 0.008_333_334f32.mul_add(y, 0.041_666_668);
    let p = p.mul_add(y, 0.166_666_67);
    let p = p.mul_add(y, 0.5);
    let p = p.mul_add(y, 1.0);
    let e1 = 1.0 / p.mul_add(y, 1.0);
    let e2 = e1 * e1;
    e2 * e2
}

/// Deterministic `cos(2 * pi * u)` for `u in [0, 1)`, matching WGSL bit-for-bit without Metal fast-math drift.
#[inline]
pub fn det_cos_turns(u: f32) -> f32 {
    let a = if u > 0.5 { 1.0 - u } else { u };
    let (sign, b) = if a > 0.25 {
        (-1.0f32, 0.5 - a)
    } else {
        (1.0f32, a)
    };
    let x = TWO_PI * b;
    let x2 = x * x;
    let p = (-2.755_732e-7f32).mul_add(x2, 2.480_158_7e-5);
    let p = p.mul_add(x2, -0.001_388_888_9);
    let p = p.mul_add(x2, 0.041_666_668);
    let p = p.mul_add(x2, -0.5);
    sign * p.mul_add(x2, 1.0)
}

/// Deterministic IEEE-754 natural logarithm matching WGSL bit-for-bit without Metal fast-math drift.
#[inline]
pub fn det_ln(x: f32) -> f32 {
    let xc = x.max(1e-30);
    let bits = xc.to_bits();
    let e = (((bits >> 23) & 0xFF) as i32 - 127) as f32;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let p = 0.111_111_11f32.mul_add(t2, 0.142_857_15);
    let p = p.mul_add(t2, 0.2);
    let p = p.mul_add(t2, 0.333_333_34);
    let p = p.mul_add(t2, 1.0);
    (2.0 * t).mul_add(p, e * std::f32::consts::LN_2)
}

/// Deterministic IEEE-754 exponential matching WGSL bit-for-bit without Metal fast-math drift.
#[inline]
pub fn det_exp(x: f32) -> f32 {
    let xc = x.clamp(-40.0, 40.0);
    let k = xc.mul_add(std::f32::consts::LOG2_E, 0.5).floor();
    let r = (-k).mul_add(std::f32::consts::LN_2, xc);
    let p = 0.001_388_888_9f32.mul_add(r, 0.008_333_334);
    let p = p.mul_add(r, 0.041_666_668);
    let p = p.mul_add(r, 0.166_666_67);
    let p = p.mul_add(r, 0.5);
    let p = p.mul_add(r, 1.0);
    let er = p.mul_add(r, 1.0);
    let scale = f32::from_bits((((k as i32) + 127) as u32) << 23);
    er * scale
}

/// Generalized Kron-Halm catenary reciprocity efficiency factor in `[0, 1]`,
/// identical across CPU and WGSL compute shaders.
#[inline]
pub fn reciprocity_efficiency(
    irrad: f32,
    exposure_time_s: f32,
    i_opt: f32,
    lirf_a: f32,
    hirf_b: f32,
) -> f32 {
    if exposure_time_s <= 0.0 || irrad <= 0.0 || i_opt <= 0.0 || (lirf_a <= 0.0 && hirf_b <= 0.0) {
        return 1.0;
    }
    let u = (irrad / (exposure_time_s * i_opt)).clamp(1e-6, 1e6);
    let ln_u = det_ln(u);
    if lirf_a > 0.0 && hirf_b > 0.0 {
        let denom = hirf_b * det_exp(-lirf_a * ln_u) + lirf_a * det_exp(hirf_b * ln_u);
        ((lirf_a + hirf_b) / denom.max(1e-6)).clamp(0.0, 1.0)
    } else if lirf_a > 0.0 {
        det_exp(lirf_a * ln_u.min(0.0)).clamp(0.0, 1.0)
    } else {
        det_exp(-hirf_b * ln_u.max(0.0)).clamp(0.0, 1.0)
    }
}

/// Density-dependent Callier scattering effective optical density, saturating at high densities.
#[inline]
pub fn callier_effective_density(d: f32, d_floor: f32, callier_q: f32, callier_sat: f32) -> f32 {
    let net = (d - d_floor).max(0.0);
    let q_eff = 1.0 + (callier_q - 1.0) / (1.0 + callier_sat * net);
    d_floor + q_eff * net
}

/// Extreme-overexposure silver halide solarization survival probability (surface rebromination).
#[inline]
pub fn solarization_survival_prob(lambda: f32, threshold: f32, strength: f32) -> f32 {
    if threshold <= 0.0 || strength <= 0.0 || lambda <= threshold {
        return 1.0;
    }
    let ln_ratio = det_ln(lambda / threshold);
    det_exp(-strength * ln_ratio * ln_ratio).clamp(0.0, 1.0)
}

#[inline]
fn clump_grid_val(seed: u32, octave: u32, ix: i32, iy: i32) -> f32 {
    let mut h = pcg_hash(seed ^ octave.wrapping_mul(0x9E37_79B9u32));
    h = pcg_hash(h ^ (ix as u32));
    h = pcg_hash(h ^ (iy as u32));
    let u1 = ((h & 0xFFFu32) as f32) * (1.0 / 4095.0);
    let u2 = (((h >> 12u32) & 0xFFFu32) as f32) * (1.0 / 4095.0);
    (u1 + u2) - 1.0
}

#[inline]
fn clump_value_noise_2d(seed: u32, octave: u32, x_um: f32, y_um: f32, cell_um: f32) -> f32 {
    let u = x_um / cell_um;
    let v = y_um / cell_um;
    let ix = u.floor() as i32;
    let iy = v.floor() as i32;
    let fx = u - (ix as f32);
    let fy = v - (iy as f32);
    let sx = fx * fx * fx * fx.mul_add(fx.mul_add(6.0, -15.0), 10.0);
    let sy = fy * fy * fy * fy.mul_add(fy.mul_add(6.0, -15.0), 10.0);
    let n00 = clump_grid_val(seed, octave, ix, iy);
    let n10 = clump_grid_val(seed, octave, ix + 1, iy);
    let n01 = clump_grid_val(seed, octave, ix, iy + 1);
    let n11 = clump_grid_val(seed, octave, ix + 1, iy + 1);
    let nx0 = (n10 - n00).mul_add(sx, n00);
    let nx1 = (n11 - n01).mul_add(sx, n01);
    (nx1 - nx0).mul_add(sy, nx0)
}

/// Stateless unit-mean micro-clumping modulation (`3.5 µm` + `7.0 µm` octaves).
#[inline]
pub fn emulsion_clump_factor(seed: u32, x_um: f32, y_um: f32, strength: f32) -> f32 {
    if strength <= 0.0 {
        return 1.0;
    }
    let n1 = clump_value_noise_2d(seed, 1u32, x_um, y_um, 3.5);
    let n2 = clump_value_noise_2d(seed, 2u32, x_um, y_um, 7.0);
    let n = 0.72f32.mul_add(n1, 0.28 * n2) * 3.7;
    det_exp(strength.mul_add(n, -0.5 * strength * strength))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_statistics_and_determinism() {
        let mut a = CellRng::from_cell(42, 1, -17, 203);
        let mut b = CellRng::from_cell(42, 1, -17, 203);
        for _ in 0..100 {
            assert_eq!(a.next_u32(), b.next_u32());
        }

        let mut c = CellRng::from_cell(42, 1, -16, 203);
        assert_ne!(a.next_u32(), c.next_u32());

        let mut rng = CellRng::from_cell(123, 0, 0, 0);
        let n = 20_000;
        let mut sum_n = 0.0f64;
        let mut sum_n2 = 0.0f64;
        let mut sum_p = 0.0f64;
        for _ in 0..n {
            let z = rng.sample_normal() as f64;
            sum_n += z;
            sum_n2 += z * z;
            sum_p += rng.sample_poisson(4.5) as f64;
        }
        let mean_n = sum_n / (n as f64);
        let var_n = (sum_n2 / (n as f64)) - mean_n * mean_n;
        let mean_p = sum_p / (n as f64);
        assert!(mean_n.abs() < 0.04, "normal mean={mean_n}");
        assert!((var_n - 1.0).abs() < 0.06, "normal var={var_n}");
        assert!((mean_p - 4.5).abs() < 0.08, "poisson mean={mean_p}");

        let pos = pack_crystal_pos(0.25, 0.75);
        let (rx, ry) = unpack_crystal_pos(pos);
        assert!((rx - 0.25).abs() < 1e-4);
        assert!((ry - 0.75).abs() < 1e-4);
    }

    #[test]
    fn poisson_shadow_collapse() {
        let trials = 50_000usize;
        let threshold = 4u32;

        let mut rng_hi = CellRng::from_cell(7, 0, 10, 20);
        let mut hits_hi = 0usize;
        for _ in 0..trials {
            if rng_hi.sample_poisson(1.2) >= threshold {
                hits_hi += 1;
            }
        }

        let mut rng_lo = CellRng::from_cell(7, 0, 10, 21);
        let mut hits_lo = 0usize;
        for _ in 0..trials {
            if rng_lo.sample_poisson(0.6) >= threshold {
                hits_lo += 1;
            }
        }

        let p_hi = hits_hi as f64 / trials as f64;
        let p_lo = hits_lo as f64 / trials as f64;
        let ratio = p_hi / p_lo.max(1e-9);
        assert!(
            ratio > 8.0,
            "expected > 8x shadow activation drop from lambda=1.2 ({p_hi:.5}) to 0.6 ({p_lo:.5}), got {ratio:.2}x"
        );

        for &lambda in &[0.0f32, 0.6, 1.2, 4.5, 18.0, 40.0] {
            for &thresh in &[1u32, 4, 5] {
                for trial in 0..1000usize {
                    let mut r1 = CellRng::from_cell(99, thresh, trial as i32, 7);
                    let mut r2 = r1;
                    let expected = if lambda >= 36.0 {
                        true
                    } else {
                        r1.sample_poisson(lambda) >= thresh
                    };
                    let got = r2.sample_poisson_at_least(lambda, thresh);
                    assert_eq!(
                        got, expected,
                        "sample_poisson_at_least mismatch for lambda={lambda}, threshold={thresh}, trial={trial}"
                    );
                }
            }
        }
    }

    #[test]
    fn det_math_and_reciprocity_peak() {
        for &x in &[1e-5f32, 0.01, 0.5, 1.0, std::f32::consts::E, 42.5, 1234.5] {
            let err = (det_ln(x) - x.ln()).abs();
            assert!(err < 1e-5, "det_ln({x}) drifted: err={err}");
        }
        for &x in &[-10.0f32, -2.5, -0.1, 0.0, 0.35, 3.7, 10.0] {
            let rel = (det_exp(x) - x.exp()).abs() / x.exp().max(1e-12);
            assert!(rel < 1e-5, "det_exp({x}) drifted: rel={rel}");
        }
        for &u in &[0.0f32, 0.13, 0.25, 0.37, 0.5, 0.68, 0.75, 0.91] {
            let err = (det_cos_turns(u) - (TWO_PI * u).cos()).abs();
            assert!(err < 1e-6, "det_cos_turns({u}) drifted: err={err}");
        }

        let i_opt = 2000.0f32;
        let t = 1.0f32;
        let eff_opt = reciprocity_efficiency(i_opt * t, t, i_opt, 0.22, 0.08);
        assert!(
            (eff_opt - 1.0).abs() < 1e-6,
            "expected peak 1.0 at optimal flux, got {eff_opt}"
        );

        let eff_lo1 = reciprocity_efficiency(200.0 * t, t, i_opt, 0.22, 0.08);
        let eff_lo2 = reciprocity_efficiency(20.0 * t, t, i_opt, 0.22, 0.08);
        assert!(
            eff_lo2 < eff_lo1 && eff_lo1 < eff_opt,
            "expected monotonic LIRF drop: {eff_lo2} < {eff_lo1} < {eff_opt}"
        );

        let eff_hi1 = reciprocity_efficiency(20_000.0 * t, t, i_opt, 0.22, 0.08);
        let eff_hi2 = reciprocity_efficiency(200_000.0 * t, t, i_opt, 0.22, 0.08);
        assert!(
            eff_hi2 < eff_hi1 && eff_hi1 < eff_opt,
            "expected monotonic HIRF drop: {eff_hi2} < {eff_hi1} < {eff_opt}"
        );

        assert_eq!(solarization_survival_prob(4000.0, 5000.0, 0.4), 1.0);
        let s1 = solarization_survival_prob(15_000.0, 5000.0, 0.4);
        let s2 = solarization_survival_prob(60_000.0, 5000.0, 0.4);
        assert!(
            s2 < s1 && s1 < 1.0,
            "expected monotonic solarization reversal above threshold: {s2} < {s1} < 1.0"
        );
    }

    #[test]
    fn hard_core_packing_mean_and_variance() {
        let trials = 20_000usize;
        let expected = 5.6f32;

        let mut sum_free = 0.0f64;
        let mut sum2_free = 0.0f64;
        let mut sum_pack = 0.0f64;
        let mut sum2_pack = 0.0f64;

        for idx in 0..trials {
            let mut rf = CellRng::from_cell(17, 0, idx as i32, 3);
            let nf = sample_packed_crystal_count(&mut rf, expected, 0.0, 64) as f64;
            sum_free += nf;
            sum2_free += nf * nf;

            let mut rp = CellRng::from_cell(17, 0, idx as i32, 3);
            let np = sample_packed_crystal_count(&mut rp, expected, 0.85, 64) as f64;
            sum_pack += np;
            sum2_pack += np * np;

            let ox_u = rp.next_u32();
            let oy_u = rp.next_u32();
            let jitter_q = ((1.0 - 0.85f32).clamp(0.0, 1.0) * 32768.0) as i32;
            for i in 0..np as u32 {
                let (rx, ry) = sample_packed_crystal_pos(&mut rp, i, ox_u, oy_u, jitter_q, 0.85);
                assert!((0.0..1.0).contains(&rx), "rx out of bounds: {rx}");
                assert!((0.0..1.0).contains(&ry), "ry out of bounds: {ry}");
            }
        }

        let mean_free = sum_free / trials as f64;
        let var_free = sum2_free / trials as f64 - mean_free * mean_free;
        let mean_pack = sum_pack / trials as f64;
        let var_pack = sum2_pack / trials as f64 - mean_pack * mean_pack;

        assert!(
            (mean_pack - mean_free).abs() < 0.05,
            "expected mean preserved: free={mean_free}, pack={mean_pack}"
        );
        assert!(
            var_pack < var_free * 0.45,
            "expected sub-Poisson variance reduction: pack={var_pack} vs free={var_free}"
        );
    }
}
