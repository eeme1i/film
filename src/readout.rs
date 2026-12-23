use std::f32::consts::LN_10;
use std::path::Path;

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use exr::prelude as exr;
use image::{ImageBuffer, Luma, Rgb};
use rayon::prelude::*;

use crate::profile::PaperProfile;
use crate::scene::{IrradianceField, RgbIrradianceField};
use crate::spectral::{
    CIE_D65_WEIGHTS_XYZ_8, NUM_SPECTRAL_BANDS, PAPER_DYE_C_8, PAPER_DYE_M_8, PAPER_DYE_Y_8,
};
use crate::tiling::CropRect;

const PAPER_XYZ_TO_SRGB: [[f32; 3]; 3] = [
    [3.240_454_2, -1.537_138_5, -0.498_531_4],
    [-0.969_266, 1.876_010_8, 0.041_556],
    [0.055_643_4, -0.204_025_9, 1.057_225_2],
];

/// Adds wide-angle optical veiling flare to linear negative transmittance.
pub fn apply_veiling_flare(transmittance: &[f32], flare: f32) -> Vec<f32> {
    if transmittance.is_empty() || flare <= 0.0 {
        return transmittance.to_vec();
    }
    let sum: f64 = transmittance.iter().map(|&v| v as f64).sum();
    let mean = (sum / (transmittance.len() as f64)) as f32;
    let keep = 1.0 - flare;
    transmittance
        .iter()
        .map(|&t| (keep * t + flare * mean).clamp(0.0, 1.0))
        .collect()
}

/// Adds wide-angle optical veiling flare independently per channel on RGB negative transmittance.
pub fn apply_veiling_flare_rgb(transmittance: &[[f32; 3]], flare: f32) -> Vec<[f32; 3]> {
    if transmittance.is_empty() || flare <= 0.0 {
        return transmittance.to_vec();
    }
    let mut sum = [0.0f64; 3];
    for px in transmittance {
        sum[0] += px[0] as f64;
        sum[1] += px[1] as f64;
        sum[2] += px[2] as f64;
    }
    let n = transmittance.len() as f64;
    let mean = [(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32];
    let keep = 1.0 - flare;
    transmittance
        .iter()
        .map(|px| {
            [
                (keep * px[0] + flare * mean[0]).clamp(0.0, 1.0),
                (keep * px[1] + flare * mean[1]).clamp(0.0, 1.0),
                (keep * px[2] + flare * mean[2]).clamp(0.0, 1.0),
            ]
        })
        .collect()
}

fn build_spatial_flare_kernel(px_per_mm: f32, flare_sigma_mm: f32) -> (Vec<f32>, usize) {
    let rad_px = ((3.5 * flare_sigma_mm * px_per_mm).ceil() as usize).clamp(4, 192);
    let side = 2 * rad_px + 1;
    let r_i = rad_px as isize;
    let inv_s2 = 1.0 / (flare_sigma_mm * flare_sigma_mm);
    let px_mm = 1.0 / px_per_mm.max(1e-3);

    let mut kernel = vec![0.0f32; side * side];
    let mut sum = 0.0f64;
    for dy in -r_i..=r_i {
        for dx in -r_i..=r_i {
            let r_mm2 = ((dx * dx + dy * dy) as f32) * px_mm * px_mm;
            let base = 1.0 + r_mm2 * inv_s2;
            let w = 1.0 / (base * base.sqrt()); // Moffat beta = 1.5
            kernel[((dy + r_i) as usize) * side + ((dx + r_i) as usize)] = w;
            sum += w as f64;
        }
    }
    if sum > 0.0 {
        let inv = (1.0 / sum) as f32;
        for v in &mut kernel {
            *v *= inv;
        }
    }
    (kernel, rad_px)
}

/// Applies spatially resolved heavy-tailed Moffat optical veiling flare to linear negative transmittance.
/// Falls back to uniform DC veiling flare when `flare_sigma_mm <= 0.0`.
pub fn apply_veiling_flare_spatial(
    transmittance: &[f32],
    width: u32,
    height: u32,
    px_per_mm: f32,
    flare: f32,
    flare_sigma_mm: f32,
) -> Vec<f32> {
    if transmittance.is_empty() || flare <= 0.0 {
        return transmittance.to_vec();
    }
    if flare_sigma_mm <= 0.0 || width < 2 || height < 2 {
        return apply_veiling_flare(transmittance, flare);
    }
    let (kernel, rad_px) = build_spatial_flare_kernel(px_per_mm, flare_sigma_mm);
    let blurred = crate::optical::convolve_2d_fft(
        transmittance,
        width as usize,
        height as usize,
        &kernel,
        rad_px,
    );
    let keep = 1.0 - flare;
    transmittance
        .iter()
        .zip(blurred.iter())
        .map(|(&t, &b)| (keep * t + flare * b).clamp(0.0, 1.0))
        .collect()
}

/// Applies spatially resolved heavy-tailed Moffat optical veiling flare per RGB channel.
/// Falls back to uniform DC veiling flare when `flare_sigma_mm <= 0.0`.
pub fn apply_veiling_flare_rgb_spatial(
    transmittance: &[[f32; 3]],
    width: u32,
    height: u32,
    px_per_mm: f32,
    flare: f32,
    flare_sigma_mm: f32,
) -> Vec<[f32; 3]> {
    if transmittance.is_empty() || flare <= 0.0 {
        return transmittance.to_vec();
    }
    if flare_sigma_mm <= 0.0 || width < 2 || height < 2 {
        return apply_veiling_flare_rgb(transmittance, flare);
    }
    let w = width as usize;
    let h = height as usize;
    let n = w * h;
    let (kernel, rad_px) = build_spatial_flare_kernel(px_per_mm, flare_sigma_mm);

    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    r.par_iter_mut()
        .zip(g.par_iter_mut())
        .zip(b.par_iter_mut())
        .zip(transmittance.par_iter())
        .for_each(|(((ro, go), bo), px)| {
            *ro = px[0];
            *go = px[1];
            *bo = px[2];
        });
    let mut ws = crate::optical::Fft2dWorkspace::new(w, h, rad_px);
    let k_spec = ws.forward_kernel(&kernel, rad_px);
    let br = ws.convolve_precomputed_kernel(&r, &k_spec);
    drop(r);
    let bg = ws.convolve_precomputed_kernel(&g, &k_spec);
    drop(g);
    let bb = ws.convolve_precomputed_kernel(&b, &k_spec);
    drop(b);

    let keep = 1.0 - flare;
    transmittance
        .par_iter()
        .enumerate()
        .map(|(i, px)| {
            [
                (keep * px[0] + flare * br[i]).clamp(0.0, 1.0),
                (keep * px[1] + flare * bg[i]).clamp(0.0, 1.0),
                (keep * px[2] + flare * bb[i]).clamp(0.0, 1.0),
            ]
        })
        .collect()
}

/// Williams-Clapper (1953) reflective paper gelatin/baryta internal multiple-reflection model.
/// Evaluates total diffuse paper reflectance from one-way gelatin transmittance `T = 10^(-D/2)`.
pub fn williams_clapper_reflectance(one_way_transmittance: f32, r_base: f32, n_gelatin: f32) -> f32 {
    if one_way_transmittance <= 0.0 {
        return 0.0;
    }
    let t = one_way_transmittance.clamp(0.0, 1.0);
    let sin_1 = (std::f32::consts::FRAC_1_SQRT_2 / n_gelatin).clamp(0.0, 0.9999);
    let cos_1 = (1.0 - sin_1 * sin_1).sqrt();
    let r_entry = crate::optical::fresnel_unpolarized_reflectance(sin_1, n_gelatin);
    let r_normal = ((n_gelatin - 1.0) / (n_gelatin + 1.0)).powi(2);

    const N_QUAD: usize = 32;
    let dmu = 1.0 / (N_QUAD as f32);
    let mut k_int = 0.0f32;
    for i in 0..N_QUAD {
        let mu = ((i as f32) + 0.5) * dmu;
        let sin_theta = (1.0 - mu * mu).max(0.0).sqrt();
        let r_int = crate::optical::fresnel_unpolarized_reflectance(sin_theta, n_gelatin);
        k_int += 2.0 * r_int * t.powf(2.0 / mu) * mu * dmu;
    }

    let front = (1.0 - r_entry) * (1.0 - r_normal) / (n_gelatin * n_gelatin);
    (front * (r_base * t.powf(1.0 + 1.0 / cos_1)) / (1.0 - r_base * k_int).max(1e-6))
        .clamp(0.0, 1.0)
}

/// Monotone Fritsch-Carlson piecewise cubic Hermite (PCHIP) paper H&D curve.
#[derive(Debug, Clone)]
pub struct TabulatedHdCurve {
    xs: Vec<f32>,
    ys: Vec<f32>,
    derivs: Vec<f32>,
}

impl TabulatedHdCurve {
    /// Builds a monotone PCHIP interpolator over sorted strictly-increasing `log_h` knots.
    pub fn new(xs: &[f32], ys: &[f32]) -> Self {
        let n = xs.len();
        assert!(n >= 2 && ys.len() == n);
        let m = n - 1;
        let mut h = Vec::with_capacity(m);
        let mut delta = Vec::with_capacity(m);
        for k in 0..m {
            let hk = (xs[k + 1] - xs[k]).max(1e-6);
            h.push(hk);
            delta.push((ys[k + 1] - ys[k]) / hk);
        }

        let mut derivs = vec![0.0f32; n];
        if n == 2 {
            derivs[0] = delta[0];
            derivs[1] = delta[0];
        } else {
            for k in 1..(n - 1) {
                if delta[k - 1] > 0.0 && delta[k] > 0.0 {
                    let w0 = 2.0 * h[k] + h[k - 1];
                    let w1 = h[k] + 2.0 * h[k - 1];
                    derivs[k] = (w0 + w1) / (w0 / delta[k - 1] + w1 / delta[k]);
                } else {
                    derivs[k] = 0.0;
                }
            }
            let endpoint_slope = |h0: f32, h1: f32, d0: f32, d1: f32| -> f32 {
                if d0 <= 0.0 {
                    return 0.0;
                }
                let d = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
                if d <= 0.0 {
                    0.0
                } else if (d0 * d1 <= 0.0) && (d > 3.0 * d0) {
                    3.0 * d0
                } else {
                    d.min(3.0 * d0)
                }
            };
            derivs[0] = endpoint_slope(h[0], h[1], delta[0], delta[1]);
            derivs[n - 1] = endpoint_slope(h[m - 1], h[m - 2], delta[m - 1], delta[m - 2]);
        }

        Self {
            xs: xs.to_vec(),
            ys: ys.to_vec(),
            derivs,
        }
    }

    /// Evaluates paper optical density at `log_h` using monotone cubic Hermite interpolation,
    /// clamping outside the knot span.
    pub fn eval_density(&self, log_h: f32) -> f32 {
        let last = self.xs.len() - 1;
        if log_h <= self.xs[0] {
            return self.ys[0];
        }
        if log_h >= self.xs[last] {
            return self.ys[last];
        }
        let i = self
            .xs
            .partition_point(|&x| x <= log_h)
            .saturating_sub(1)
            .min(last - 1);
        let h = self.xs[i + 1] - self.xs[i];
        let t = ((log_h - self.xs[i]) / h).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let y = h00 * self.ys[i]
            + h10 * h * self.derivs[i]
            + h01 * self.ys[i + 1]
            + h11 * h * self.derivs[i + 1];
        y.clamp(self.ys[i], self.ys[i + 1])
    }
}

enum PaperDensityModel {
    Logistic {
        d_min: f32,
        d_max: f32,
        gamma: f32,
        h_mid: f32,
    },
    Tabulated(TabulatedHdCurve),
}

/// Reflection-calibrated paper H&D densities (`d_paper`) already include multiple-reflection
/// optical gain; scale by this factor to obtain one-way gelatin transmission density before
/// entering the Williams-Clapper integral.
const WC_TRANS_DENSITY_SCALE: f32 = 0.65;

struct PaperChannelCurve {
    model: PaperDensityModel,
    offset: f32,
    r_black: f32,
    denom: f32,
    wc_lut: Option<(f32, Vec<f32>)>,
}

impl PaperChannelCurve {
    fn eval_wc_lut(d_paper: f32, d_max_lut: f32, lut: &[f32]) -> f32 {
        let last = lut.len() - 1;
        let u = (d_paper.clamp(0.0, d_max_lut) / d_max_lut) * (last as f32);
        let i0 = (u.floor() as usize).min(last);
        let i1 = (i0 + 1).min(last);
        let f = u - (i0 as f32);
        lut[i0] * (1.0 - f) + lut[i1] * f
    }

    fn from_paper(paper: &PaperProfile, channel: Option<usize>, offset: f32) -> Self {
        let model = match (&paper.hd_log_h, channel) {
            (Some(xs), Some(c)) if paper.hd_density_rgb.is_some() => {
                let ds = &paper.hd_density_rgb.as_ref().expect("hd_density_rgb")[c];
                PaperDensityModel::Tabulated(TabulatedHdCurve::new(xs, ds))
            }
            (Some(xs), _) if paper.hd_density.is_some() => {
                let ds = paper.hd_density.as_ref().expect("hd_density");
                PaperDensityModel::Tabulated(TabulatedHdCurve::new(xs, ds))
            }
            _ => {
                let gamma = match (channel, paper.gamma_rgb) {
                    (Some(c), Some(gammas)) => gammas[c],
                    _ => paper.gamma,
                };
                PaperDensityModel::Logistic {
                    d_min: paper.d_min,
                    d_max: paper.d_max,
                    gamma,
                    h_mid: paper.h_mid,
                }
            }
        };

        let wc_lut = if paper.williams_clapper {
            const LUT_LEN: usize = 513;
            let d_max_lut = (paper.d_max * 1.1).max(4.0);
            let mut lut = Vec::with_capacity(LUT_LEN);
            for i in 0..LUT_LEN {
                let d = ((i as f32) / ((LUT_LEN - 1) as f32)) * d_max_lut;
                let t_one_way = (-0.5 * WC_TRANS_DENSITY_SCALE * LN_10 * d).exp();
                lut.push(williams_clapper_reflectance(
                    t_one_way,
                    paper.paper_base_reflectance,
                    paper.gelatin_ior,
                ));
            }
            Some((d_max_lut, lut))
        } else {
            None
        };

        let raw_r = |d_paper: f32| -> f32 {
            match &wc_lut {
                Some((d_max_lut, lut)) => Self::eval_wc_lut(d_paper, *d_max_lut, lut),
                None => (-LN_10 * d_paper).exp(),
            }
        };

        let r_white = raw_r(paper.d_min);
        let r_black = raw_r(paper.d_max);
        let denom = (r_white - r_black).max(1e-6);
        Self {
            model,
            offset,
            r_black,
            denom,
            wc_lut,
        }
    }

    #[inline]
    fn eval_density_at_h(&self, h: f32) -> f32 {
        match &self.model {
            PaperDensityModel::Logistic {
                d_min,
                d_max,
                gamma,
                h_mid,
            } => {
                let exponent = -gamma * LN_10 * (h - h_mid);
                d_min + (d_max - d_min) / (1.0 + exponent.clamp(-60.0, 60.0).exp())
            }
            PaperDensityModel::Tabulated(tab) => tab.eval_density(h),
        }
    }

    #[inline]
    fn eval_density(&self, t: f32) -> f32 {
        let h = t.max(1e-6).log10() + self.offset;
        self.eval_density_at_h(h)
    }

    #[inline]
    fn eval_at_h(&self, h: f32) -> f32 {
        let d_paper = self.eval_density_at_h(h);
        let r = match &self.wc_lut {
            Some((d_max_lut, lut)) => Self::eval_wc_lut(d_paper, *d_max_lut, lut),
            None => (-LN_10 * d_paper).exp(),
        };
        ((r - self.r_black) / self.denom).clamp(0.0, 1.0)
    }

    #[inline]
    fn eval(&self, t: f32) -> f32 {
        let h = t.max(1e-6).log10() + self.offset;
        self.eval_at_h(h)
    }
}

/// Converts RA-4 paper `[C, M, Y]` dye densities through 8-band spectral reflectance
/// (optionally Williams-Clapper) and D65-weighted CIE 1931 2-degree CMFs into linear sRGB.
pub fn paper_spectral_densities_to_srgb(d_cmy: [f32; 3], paper: &PaperProfile) -> [f32; 3] {
    let raw_r = |d_paper: f32| -> f32 {
        if paper.williams_clapper {
            williams_clapper_reflectance(
                (-0.5 * WC_TRANS_DENSITY_SCALE * LN_10 * d_paper).exp(),
                paper.paper_base_reflectance,
                paper.gelatin_ior,
            )
        } else {
            (-LN_10 * d_paper).exp()
        }
    };
    let r_white = raw_r(paper.d_min);
    let r_black = raw_r(paper.d_max);
    let denom = (r_white - r_black).max(1e-6);

    let net_c = (d_cmy[0] - paper.d_min).max(0.0);
    let net_m = (d_cmy[1] - paper.d_min).max(0.0);
    let net_y = (d_cmy[2] - paper.d_min).max(0.0);

    let mut xyz = [0.0f32; 3];
    for b in 0..NUM_SPECTRAL_BANDS {
        let d_k = paper.d_min
            + net_c * PAPER_DYE_C_8[b]
            + net_m * PAPER_DYE_M_8[b]
            + net_y * PAPER_DYE_Y_8[b];
        let r_norm = ((raw_r(d_k) - r_black) / denom).clamp(0.0, 1.0);
        xyz[0] += CIE_D65_WEIGHTS_XYZ_8[0][b] * r_norm;
        xyz[1] += CIE_D65_WEIGHTS_XYZ_8[1][b] * r_norm;
        xyz[2] += CIE_D65_WEIGHTS_XYZ_8[2][b] * r_norm;
    }

    let mut srgb = [0.0f32; 3];
    for (c, row) in PAPER_XYZ_TO_SRGB.iter().enumerate() {
        srgb[c] = (row[0] * xyz[0] + row[1] * xyz[1] + row[2] * xyz[2]).clamp(0.0, 1.0);
    }
    srgb
}

/// Passes negative transmittance through a logistic or tabulated H&D print paper curve
/// and returns normalized linear print reflectance in `[0, 1]`.
pub fn apply_print_paper(
    transmittance: &[f32],
    paper: &PaperProfile,
    exposure_offset_override: Option<f32>,
) -> Vec<f32> {
    let offset = exposure_offset_override.unwrap_or(paper.exposure_offset);
    let curve = PaperChannelCurve::from_paper(paper, None, offset);
    transmittance.par_iter().map(|&t| curve.eval(t)).collect()
}

/// Spatial weighting mode for automatic print exposure and color-head metering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MeterMode {
    Center,
    Average,
    Spot,
}

/// Configuration for automatic negative metering and RA-4 color-head balancing.
#[derive(Debug, Clone, Copy)]
pub struct AutoMeterConfig {
    pub mode: MeterMode,
    pub target_reflectance: f32,
    pub color_head_strength: f32,
    /// Optional film base + fog minimum density (`D_min`) anchor (`[d_r, d_g, d_b]`,
    /// or `[d_bw; 3]` for B&W). Prevents low-key scenes from printing clear film base
    /// as milky mid-gray instead of deep paper black.
    pub base_d_min_rgb: Option<[f32; 3]>,
    /// Maximum allowed linear print reflectance for clear film base (`D_min`) when
    /// `base_d_min_rgb` is set (default `0.003` ≈ 3.8% sRGB; `<= 0.0` disables clamping).
    pub base_black_floor: f32,
}

impl Default for AutoMeterConfig {
    fn default() -> Self {
        Self {
            mode: MeterMode::Center,
            target_reflectance: 0.18,
            color_head_strength: 1.0,
            base_d_min_rgb: None,
            base_black_floor: 0.003,
        }
    }
}

#[inline]
fn meter_weight(x: u32, y: u32, width: u32, height: u32, mode: MeterMode) -> f32 {
    match mode {
        MeterMode::Average => 1.0,
        MeterMode::Center | MeterMode::Spot => {
            let sigma = match mode {
                MeterMode::Center => 0.28f32,
                MeterMode::Spot => 0.08f32,
                MeterMode::Average => 1.0,
            };
            let xn = ((x as f32) + 0.5) / (width.max(1) as f32) - 0.5;
            let yn = ((y as f32) + 0.5) / (height.max(1) as f32) - 0.5;
            let r2 = xn * xn + yn * yn;
            (-r2 / (2.0 * sigma * sigma)).exp()
        }
    }
}

fn robust_weighted_log10_mean<F>(
    width: u32,
    height: u32,
    mode: MeterMode,
    sample_t: F,
) -> f32
where
    F: Fn(usize) -> f32 + Sync,
{
    let w_usize = width as usize;
    let n = w_usize * (height as usize);
    if n == 0 {
        return 0.0;
    }

    let (sum_w, sum_wl) = (0..height)
        .into_par_iter()
        .map(|y| {
            let row_off = (y as usize) * w_usize;
            let mut rw = 0.0f64;
            let mut rwl = 0.0f64;
            for x in 0..width {
                let idx = row_off + (x as usize);
                let l = sample_t(idx).max(1e-6).log10() as f64;
                let w = meter_weight(x, y, width, height, mode) as f64;
                rw += w;
                rwl += w * l;
            }
            (rw, rwl)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

    if sum_w <= 0.0 {
        return 0.0;
    }
    let mean1 = sum_wl / sum_w;

    let sum_wvar = (0..height)
        .into_par_iter()
        .map(|y| {
            let row_off = (y as usize) * w_usize;
            let mut rvar = 0.0f64;
            for x in 0..width {
                let idx = row_off + (x as usize);
                let l = sample_t(idx).max(1e-6).log10() as f64;
                let w = meter_weight(x, y, width, height, mode) as f64;
                let d = l - mean1;
                rvar += w * d * d;
            }
            rvar
        })
        .sum::<f64>();

    let std1 = (sum_wvar / sum_w).sqrt();
    let band = (2.0 * std1).max(0.05);

    let (sum_w2, sum_wl2) = (0..height)
        .into_par_iter()
        .map(|y| {
            let row_off = (y as usize) * w_usize;
            let mut rw = 0.0f64;
            let mut rwl = 0.0f64;
            for x in 0..width {
                let idx = row_off + (x as usize);
                let l = sample_t(idx).max(1e-6).log10() as f64;
                if (l - mean1).abs() <= band {
                    let w = meter_weight(x, y, width, height, mode) as f64;
                    rw += w;
                    rwl += w * l;
                }
            }
            (rw, rwl)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

    if sum_w2 > 0.0 {
        (sum_wl2 / sum_w2) as f32
    } else {
        mean1 as f32
    }
}

fn paper_target_h(paper: &PaperProfile, channel: Option<usize>, target_reflectance: f32) -> f32 {
    let target_norm = target_reflectance.clamp(0.0005, 0.98);
    let curve = PaperChannelCurve::from_paper(paper, channel, 0.0);
    if paper.williams_clapper {
        let (mut lo, mut hi) = match &curve.model {
            PaperDensityModel::Tabulated(tab) => (tab.xs[0], tab.xs[tab.xs.len() - 1]),
            PaperDensityModel::Logistic { gamma, h_mid, .. } => {
                let span = (6.0 / gamma.max(0.25)).max(2.0);
                (h_mid - span, h_mid + span)
            }
        };
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            if curve.eval_at_h(mid) > target_norm {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return 0.5 * (lo + hi);
    }

    let r_white = (-LN_10 * paper.d_min).exp();
    let r_black = (-LN_10 * paper.d_max).exp();
    let r_phys = r_black + target_norm * (r_white - r_black);
    match &curve.model {
        PaperDensityModel::Tabulated(tab) => {
            let d_lo = tab.ys[0];
            let d_hi = tab.ys[tab.ys.len() - 1];
            let d_target = (-r_phys.max(1e-6).ln() / LN_10).clamp(d_lo + 1e-4, d_hi - 1e-4);
            let mut lo = tab.xs[0];
            let mut hi = tab.xs[tab.xs.len() - 1];
            for _ in 0..28 {
                let mid = 0.5 * (lo + hi);
                if tab.eval_density(mid) < d_target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        }
        PaperDensityModel::Logistic {
            d_min,
            d_max,
            gamma,
            h_mid,
        } => {
            let d_target = (-r_phys.max(1e-6).ln() / LN_10).clamp(d_min + 1e-4, d_max - 1e-4);
            let ratio = ((d_max - d_target) / (d_target - d_min)).max(1e-6);
            h_mid - ratio.ln() / (gamma * LN_10)
        }
    }
}

/// Solves an automatic B&W print `exposure_offset` in log10 units from negative transmittance.
pub fn solve_auto_print_exposure_bw(
    transmittance: &[f32],
    width: u32,
    height: u32,
    paper: &PaperProfile,
    cfg: AutoMeterConfig,
) -> f32 {
    let log_mean = robust_weighted_log10_mean(width, height, cfg.mode, |idx| transmittance[idx]);
    let h_target = paper_target_h(paper, None, cfg.target_reflectance);
    let mut offset = h_target - log_mean;
    if let Some(base_rgb) = cfg.base_d_min_rgb
        && cfg.base_black_floor > 0.0
    {
        let h_black = paper_target_h(paper, None, cfg.base_black_floor);
        let min_offset = h_black + base_rgb[0];
        offset = offset.max(min_offset);
    }
    offset
}

/// Solves automatic RA-4 per-channel print `exposure_offset_rgb` in log10 units from RGB negative
/// transmittance, blending full color-head neutralization with uniform exposure metering.
pub fn solve_auto_print_exposure_rgb(
    transmittance: &[[f32; 3]],
    width: u32,
    height: u32,
    paper: &PaperProfile,
    cfg: AutoMeterConfig,
) -> [f32; 3] {
    let base_offsets = paper
        .exposure_offset_rgb
        .unwrap_or([paper.exposure_offset; 3]);

    let mut neutral = [0.0f32; 3];
    for c in 0..3 {
        let log_mean =
            robust_weighted_log10_mean(width, height, cfg.mode, |idx| transmittance[idx][c]);
        let h_target = paper_target_h(paper, Some(c), cfg.target_reflectance);
        neutral[c] = h_target - log_mean;
    }

    let delta = [
        neutral[0] - base_offsets[0],
        neutral[1] - base_offsets[1],
        neutral[2] - base_offsets[2],
    ];
    let delta_uniform = 0.2126 * delta[0] + 0.7152 * delta[1] + 0.0722 * delta[2];
    let s = cfg.color_head_strength.clamp(0.0, 1.0);

    let mut solved = [
        (base_offsets[0] + delta_uniform) * (1.0 - s) + neutral[0] * s,
        (base_offsets[1] + delta_uniform) * (1.0 - s) + neutral[1] * s,
        (base_offsets[2] + delta_uniform) * (1.0 - s) + neutral[2] * s,
    ];
    if let Some(base_d_min) = cfg.base_d_min_rgb
        && cfg.base_black_floor > 0.0
    {
        let mut def = [0.0f32; 3];
        for c in 0..3 {
            let h_black = paper_target_h(paper, Some(c), cfg.base_black_floor);
            let min_off = h_black + base_d_min[c];
            def[c] = (min_off - solved[c]).max(0.0);
        }
        let uniform_lift = def[0].max(def[1]).max(def[2]);
        for c in 0..3 {
            solved[c] += uniform_lift * (1.0 - s) + def[c] * s;
        }
    }
    solved
}

/// Passes RGB negative transmittance through RA-4 color print paper curves with explicit
/// per-channel `offsets_rgb` in log10 units.
pub fn apply_print_paper_rgb_offsets(
    transmittance: &[[f32; 3]],
    paper: &PaperProfile,
    offsets_rgb: [f32; 3],
) -> Vec<[f32; 3]> {
    let c0 = PaperChannelCurve::from_paper(paper, Some(0), offsets_rgb[0]);
    let c1 = PaperChannelCurve::from_paper(paper, Some(1), offsets_rgb[1]);
    let c2 = PaperChannelCurve::from_paper(paper, Some(2), offsets_rgb[2]);

    if paper.spectral_colorimetry {
        let raw_r = |d_paper: f32| -> f32 {
            match &c0.wc_lut {
                Some((d_max_lut, lut)) => PaperChannelCurve::eval_wc_lut(d_paper, *d_max_lut, lut),
                None => (-LN_10 * d_paper).exp(),
            }
        };
        let r_white = raw_r(paper.d_min);
        let r_black = raw_r(paper.d_max);
        let denom = (r_white - r_black).max(1e-6);

        return transmittance
            .par_iter()
            .map(|px| {
                let net_c = (c0.eval_density(px[0]) - paper.d_min).max(0.0);
                let net_m = (c1.eval_density(px[1]) - paper.d_min).max(0.0);
                let net_y = (c2.eval_density(px[2]) - paper.d_min).max(0.0);
                let mut xyz = [0.0f32; 3];
                for b in 0..NUM_SPECTRAL_BANDS {
                    let d_k = paper.d_min
                        + net_c * PAPER_DYE_C_8[b]
                        + net_m * PAPER_DYE_M_8[b]
                        + net_y * PAPER_DYE_Y_8[b];
                    let r_norm = ((raw_r(d_k) - r_black) / denom).clamp(0.0, 1.0);
                    xyz[0] += CIE_D65_WEIGHTS_XYZ_8[0][b] * r_norm;
                    xyz[1] += CIE_D65_WEIGHTS_XYZ_8[1][b] * r_norm;
                    xyz[2] += CIE_D65_WEIGHTS_XYZ_8[2][b] * r_norm;
                }
                [
                    (PAPER_XYZ_TO_SRGB[0][0] * xyz[0]
                        + PAPER_XYZ_TO_SRGB[0][1] * xyz[1]
                        + PAPER_XYZ_TO_SRGB[0][2] * xyz[2])
                        .clamp(0.0, 1.0),
                    (PAPER_XYZ_TO_SRGB[1][0] * xyz[0]
                        + PAPER_XYZ_TO_SRGB[1][1] * xyz[1]
                        + PAPER_XYZ_TO_SRGB[1][2] * xyz[2])
                        .clamp(0.0, 1.0),
                    (PAPER_XYZ_TO_SRGB[2][0] * xyz[0]
                        + PAPER_XYZ_TO_SRGB[2][1] * xyz[1]
                        + PAPER_XYZ_TO_SRGB[2][2] * xyz[2])
                        .clamp(0.0, 1.0),
                ]
            })
            .collect();
    }

    transmittance
        .par_iter()
        .map(|px| [c0.eval(px[0]), c1.eval(px[1]), c2.eval(px[2])])
        .collect()
}

/// Passes RGB negative transmittance through RA-4 color print paper curves, canceling the
/// orange mask via per-channel exposure offsets and returning normalized linear RGB reflectance.
pub fn apply_print_paper_rgb(
    transmittance: &[[f32; 3]],
    paper: &PaperProfile,
    exposure_offset_override: Option<f32>,
) -> Vec<[f32; 3]> {
    let base_offsets = paper
        .exposure_offset_rgb
        .unwrap_or([paper.exposure_offset; 3]);
    let delta = exposure_offset_override.map_or(0.0, |o| o - paper.exposure_offset);
    let offsets_rgb = [
        base_offsets[0] + delta,
        base_offsets[1] + delta,
        base_offsets[2] + delta,
    ];
    apply_print_paper_rgb_offsets(transmittance, paper, offsets_rgb)
}

/// Standard IEC 61966-2-1 linear-to-sRGB transfer function.
#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    Ok(())
}

/// Writes a monochromatic `f32` buffer as an unclipped linear OpenEXR file.
pub fn write_exr_f32(path: &Path, width: u32, height: u32, data: &[f32]) -> Result<()> {
    if data.len() != (width as usize) * (height as usize) {
        bail!("EXR buffer length mismatch for {}x{}", width, height);
    }
    ensure_parent_dir(path)?;
    exr::write_rgb_file(path, width as usize, height as usize, |x, y| {
        let v = data[y * (width as usize) + x];
        (v, v, v)
    })
    .with_context(|| format!("failed to write EXR {}", path.display()))
}

/// Writes planar 3-channel `f32` RGB buffers as an unclipped linear OpenEXR file.
pub fn write_exr_rgb_f32(
    path: &Path,
    width: u32,
    height: u32,
    r: &[f32],
    g: &[f32],
    b: &[f32],
) -> Result<()> {
    let n = (width as usize) * (height as usize);
    if r.len() != n || g.len() != n || b.len() != n {
        bail!("RGB EXR buffer length mismatch for {}x{}", width, height);
    }
    ensure_parent_dir(path)?;
    exr::write_rgb_file(path, width as usize, height as usize, |x, y| {
        let idx = y * (width as usize) + x;
        (r[idx], g[idx], b[idx])
    })
    .with_context(|| format!("failed to write RGB EXR {}", path.display()))
}

/// Writes a tone-mapped sRGB 8-bit RGB preview PNG of a linear HDR irradiance buffer.
pub fn write_rgb_tonemapped_png(
    path: &Path,
    width: u32,
    height: u32,
    r: &[f32],
    g: &[f32],
    b: &[f32],
    white_ref: f32,
) -> Result<()> {
    let n = (width as usize) * (height as usize);
    if r.len() != n || g.len() != n || b.len() != n {
        bail!("RGB preview buffer length mismatch for {}x{}", width, height);
    }
    ensure_parent_dir(path)?;

    let inv_white = 1.0 / white_ref.max(1e-6);
    let mut pixels = Vec::with_capacity(n * 3);
    for idx in 0..n {
        for ch in [r[idx], g[idx], b[idx]] {
            let x = (ch * inv_white).max(0.0);
            let mapped = x / (1.0 + x);
            let srgb = (linear_to_srgb(mapped) * 255.0).round().clamp(0.0, 255.0) as u8;
            pixels.push(srgb);
        }
    }

    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(width, height, pixels).context("failed to build RGB preview PNG")?;
    img.save(path)
        .with_context(|| format!("failed to save preview PNG {}", path.display()))?;
    Ok(())
}

/// Writes the final print image as linear `.exr` or 16-bit sRGB `.png`/`.tif`/`.tiff`.
pub fn write_output_image(
    path: &Path,
    width: u32,
    height: u32,
    linear_print: &[f32],
) -> Result<()> {
    if linear_print.len() != (width as usize) * (height as usize) {
        bail!("output buffer length mismatch for {}x{}", width, height);
    }
    ensure_parent_dir(path)?;

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "exr" {
        return write_exr_f32(path, width, height, linear_print);
    }

    if !matches!(ext.as_str(), "png" | "tif" | "tiff") {
        bail!("unsupported output format '.{ext}' (use .png, .tif, .tiff, or .exr)");
    }

    let pixels_u16: Vec<u16> = linear_print
        .par_iter()
        .map(|&v| (linear_to_srgb(v) * 65535.0).round() as u16)
        .collect();

    let img: ImageBuffer<Luma<u16>, Vec<u16>> = ImageBuffer::from_raw(width, height, pixels_u16)
        .context("failed to construct 16-bit grayscale image buffer")?;
    img.save(path)
        .with_context(|| format!("failed to save output image {}", path.display()))?;
    Ok(())
}

/// Writes an interleaved `[R, G, B]` linear print image as linear `.exr` or 16-bit sRGB `.png`/`.tif`/`.tiff`.
pub fn write_output_image_rgb(
    path: &Path,
    width: u32,
    height: u32,
    linear_print: &[[f32; 3]],
) -> Result<()> {
    let n = (width as usize) * (height as usize);
    if linear_print.len() != n {
        bail!("RGB output buffer length mismatch for {}x{}", width, height);
    }
    ensure_parent_dir(path)?;

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "exr" {
        return exr::write_rgb_file(path, width as usize, height as usize, |x, y| {
            let px = linear_print[y * (width as usize) + x];
            (px[0], px[1], px[2])
        })
        .with_context(|| format!("failed to write RGB EXR {}", path.display()));
    }

    if !matches!(ext.as_str(), "png" | "tif" | "tiff") {
        bail!("unsupported output format '.{ext}' (use .png, .tif, .tiff, or .exr)");
    }

    let mut pixels_u16 = vec![0u16; n * 3];
    pixels_u16
        .par_chunks_exact_mut(3)
        .zip(linear_print.par_iter())
        .for_each(|(dst, px)| {
            dst[0] = (linear_to_srgb(px[0]) * 65535.0).round() as u16;
            dst[1] = (linear_to_srgb(px[1]) * 65535.0).round() as u16;
            dst[2] = (linear_to_srgb(px[2]) * 65535.0).round() as u16;
        });

    let img: ImageBuffer<Rgb<u16>, Vec<u16>> = ImageBuffer::from_raw(width, height, pixels_u16)
        .context("failed to construct 16-bit RGB image buffer")?;
    img.save(path)
        .with_context(|| format!("failed to save output image {}", path.display()))?;
    Ok(())
}

/// Context for exporting intermediate linear EXR diagnostic stages.
pub struct DebugDumpContext<'a> {
    pub scene: &'a IrradianceField,
    pub pre_transport_rgb: Option<&'a RgbIrradianceField>,
    pub post_transport_rgb: Option<&'a RgbIrradianceField>,
    pub halation_kernel: Option<(&'a [f32], u32)>,
    pub white_irradiance: f32,
    pub crop: CropRect,
    pub px_per_mm: f32,
    pub width: u32,
    pub height: u32,
    pub exposure_scale: f32,
    pub flared_transmittance: &'a [f32],
    pub linear_print: &'a [f32],
}

fn sample_rgb_crop(
    field: &RgbIrradianceField,
    crop: CropRect,
    px_per_mm: f32,
    width: u32,
    height: u32,
    exposure_scale: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = (width as usize) * (height as usize);
    let mut r = Vec::with_capacity(n);
    let mut g = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    let out_pixel_um = 1000.0 / px_per_mm;
    let crop_x_um = crop.x_mm * 1000.0;
    let crop_y_um = crop.y_mm * 1000.0;

    for y in 0..height {
        let py_um = crop_y_um + ((y as f32) + 0.5) * out_pixel_um;
        for x in 0..width {
            let px_um = crop_x_um + ((x as f32) + 0.5) * out_pixel_um;
            let rgb = field.sample_bilinear_rgb(px_um, py_um);
            r.push(rgb[0] * exposure_scale);
            g.push(rgb[1] * exposure_scale);
            b.push(rgb[2] * exposure_scale);
        }
    }
    (r, g, b)
}

/// Dumps intermediate linear EXR diagnostic stages (plus optical transport RGB preview) into `dir`.
pub fn write_debug_dumps(dir: &Path, ctx: &DebugDumpContext<'_>) -> Result<()> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("failed to create debug directory {}", dir.display()))?;

    let out_pixel_um = 1000.0 / ctx.px_per_mm;
    let crop_x_um = ctx.crop.x_mm * 1000.0;
    let crop_y_um = ctx.crop.y_mm * 1000.0;

    if let Some(pre_rgb) = ctx.pre_transport_rgb {
        let (r, g, b) = sample_rgb_crop(
            pre_rgb,
            ctx.crop,
            ctx.px_per_mm,
            ctx.width,
            ctx.height,
            ctx.exposure_scale,
        );
        write_exr_rgb_f32(&dir.join("01_bayer_splat.exr"), ctx.width, ctx.height, &r, &g, &b)?;
    }

    if let Some(post_rgb) = ctx.post_transport_rgb {
        let (r, g, b) = sample_rgb_crop(
            post_rgb,
            ctx.crop,
            ctx.px_per_mm,
            ctx.width,
            ctx.height,
            ctx.exposure_scale,
        );
        write_exr_rgb_f32(
            &dir.join("02_optical_transport.exr"),
            ctx.width,
            ctx.height,
            &r,
            &g,
            &b,
        )?;
        write_rgb_tonemapped_png(
            &dir.join("02_optical_transport_preview.png"),
            ctx.width,
            ctx.height,
            &r,
            &g,
            &b,
            ctx.white_irradiance,
        )?;
    }

    if let Some((kernel, side)) = ctx.halation_kernel {
        write_exr_f32(&dir.join("02_halation_kernel.exr"), side, side, kernel)?;
    }

    let mut irrad_buf = Vec::with_capacity((ctx.width as usize) * (ctx.height as usize));
    for y in 0..ctx.height {
        let py_um = crop_y_um + ((y as f32) + 0.5) * out_pixel_um;
        for x in 0..ctx.width {
            let px_um = crop_x_um + ((x as f32) + 0.5) * out_pixel_um;
            irrad_buf.push(ctx.scene.sample_bilinear(px_um, py_um) * ctx.exposure_scale);
        }
    }

    let density_buf: Vec<f32> = ctx
        .flared_transmittance
        .iter()
        .map(|&t| -t.max(1e-6).log10())
        .collect();

    write_exr_f32(&dir.join("01_irradiance.exr"), ctx.width, ctx.height, &irrad_buf)?;
    write_exr_f32(
        &dir.join("03_negative_transmittance.exr"),
        ctx.width,
        ctx.height,
        ctx.flared_transmittance,
    )?;
    write_exr_f32(
        &dir.join("03_negative_density.exr"),
        ctx.width,
        ctx.height,
        &density_buf,
    )?;
    write_exr_f32(
        &dir.join("04_print_linear.exr"),
        ctx.width,
        ctx.height,
        ctx.linear_print,
    )?;

    Ok(())
}

/// Context for exporting color negative intermediate RGB EXR diagnostic stages.
pub struct ColorDebugDumpContext<'a> {
    pub pre_transport_rgb: Option<&'a RgbIrradianceField>,
    pub post_transport_rgb: Option<&'a RgbIrradianceField>,
    pub halation_kernel: Option<(&'a [f32], u32)>,
    pub white_irradiance: f32,
    pub crop: CropRect,
    pub px_per_mm: f32,
    pub width: u32,
    pub height: u32,
    pub exposure_scale: f32,
    pub flared_transmittance: &'a [[f32; 3]],
    pub linear_print: &'a [[f32; 3]],
}

fn write_interleaved_rgb_exr(
    path: &Path,
    width: u32,
    height: u32,
    data: &[[f32; 3]],
) -> Result<()> {
    ensure_parent_dir(path)?;
    exr::write_rgb_file(path, width as usize, height as usize, |x, y| {
        let px = data[y * (width as usize) + x];
        (px[0], px[1], px[2])
    })
    .with_context(|| format!("failed to write EXR {}", path.display()))
}

/// Dumps intermediate RGB linear EXR diagnostic stages for color negative mode into `dir`.
pub fn write_debug_dumps_color(dir: &Path, ctx: &ColorDebugDumpContext<'_>) -> Result<()> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("failed to create debug directory {}", dir.display()))?;

    if let Some(pre_rgb) = ctx.pre_transport_rgb {
        let (r, g, b) = sample_rgb_crop(
            pre_rgb,
            ctx.crop,
            ctx.px_per_mm,
            ctx.width,
            ctx.height,
            ctx.exposure_scale,
        );
        write_exr_rgb_f32(&dir.join("01_bayer_splat.exr"), ctx.width, ctx.height, &r, &g, &b)?;
    }

    if let Some(post_rgb) = ctx.post_transport_rgb {
        let (r, g, b) = sample_rgb_crop(
            post_rgb,
            ctx.crop,
            ctx.px_per_mm,
            ctx.width,
            ctx.height,
            ctx.exposure_scale,
        );
        write_exr_rgb_f32(
            &dir.join("02_optical_transport.exr"),
            ctx.width,
            ctx.height,
            &r,
            &g,
            &b,
        )?;
        write_rgb_tonemapped_png(
            &dir.join("02_optical_transport_preview.png"),
            ctx.width,
            ctx.height,
            &r,
            &g,
            &b,
            ctx.white_irradiance,
        )?;
    }

    if let Some((kernel, side)) = ctx.halation_kernel {
        write_exr_f32(&dir.join("02_halation_kernel.exr"), side, side, kernel)?;
    }

    let density_buf: Vec<[f32; 3]> = ctx
        .flared_transmittance
        .iter()
        .map(|px| {
            [
                -px[0].max(1e-6).log10(),
                -px[1].max(1e-6).log10(),
                -px[2].max(1e-6).log10(),
            ]
        })
        .collect();

    write_interleaved_rgb_exr(
        &dir.join("03_negative_transmittance.exr"),
        ctx.width,
        ctx.height,
        ctx.flared_transmittance,
    )?;
    write_interleaved_rgb_exr(
        &dir.join("03_negative_density.exr"),
        ctx.width,
        ctx.height,
        &density_buf,
    )?;
    write_interleaved_rgb_exr(
        &dir.join("04_print_linear.exr"),
        ctx.width,
        ctx.height,
        ctx.linear_print,
    )?;

    Ok(())
}
