use std::f32::consts::{LN_10, SQRT_2};

use rayon::prelude::*;
use realfft::RealFftPlanner;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::profile::{OpticsProfile, SpectralProfile};
use crate::scene::RgbIrradianceField;
use crate::spectral::{NUM_SPECTRAL_BANDS, SPECTRAL_WAVELENGTHS_NM, SpectralIrradianceField};

/// Output of Stage 2 macro-scale optical transport.
#[derive(Debug, Clone)]
pub struct OpticalTransportResult {
    pub irradiance: RgbIrradianceField,
    pub halation_kernel: Vec<f32>,
    pub kernel_radius_px: usize,
}

/// Output of Stage 2 8-band spectral optical transport.
#[derive(Debug, Clone)]
pub struct SpectralOpticalTransportResult {
    /// Combined downward + base-reflected halation irradiance (for diagnostics / B&W).
    pub irradiance: SpectralIrradianceField,
    /// Downward direct + intra-emulsion Mie turbidity component.
    pub downward: SpectralIrradianceField,
    /// Upward base-reflected Fresnel + pressure-plate halation component.
    pub halation: SpectralIrradianceField,
    pub halation_kernel: Vec<f32>,
    pub kernel_radius_px: usize,
}

impl SpectralOpticalTransportResult {
    /// Projects the 8-band optical transport onto R/G/B emulsion layers using depth-resolved geometry:
    /// downward light passes top-to-bottom through the yellow filter below Blue, while base-reflected
    /// halation re-enters from *underneath* (hitting Red at full strength before attenuating upward).
    pub fn project_to_color_layers_depth_resolved(
        &self,
        spectral: &SpectralProfile,
    ) -> RgbIrradianceField {
        let len = (self.downward.width as usize) * (self.downward.height as usize);
        let mut wd_r = [0.0f32; NUM_SPECTRAL_BANDS];
        let mut wd_g = [0.0f32; NUM_SPECTRAL_BANDS];
        let mut wd_b = [0.0f32; NUM_SPECTRAL_BANDS];
        let mut wh_r = [0.0f32; NUM_SPECTRAL_BANDS];
        let mut wh_g = [0.0f32; NUM_SPECTRAL_BANDS];
        let mut wh_b = [0.0f32; NUM_SPECTRAL_BANDS];

        let atten = spectral.upward_halation_atten_rgb;
        for b in 0..NUM_SPECTRAL_BANDS {
            let t_yf = (-LN_10 * spectral.yellow_filter_od_8[b]).exp();
            wd_r[b] = t_yf * spectral.sens_r_8[b];
            wd_g[b] = t_yf * spectral.sens_g_8[b];
            wd_b[b] = spectral.sens_b_8[b];

            wh_r[b] = spectral.sens_r_8[b] * atten[0];
            wh_g[b] = spectral.sens_g_8[b] * atten[1];
            wh_b[b] = t_yf * spectral.sens_b_8[b] * atten[2];
        }

        let mut out_r = vec![0.0f32; len];
        let mut out_g = vec![0.0f32; len];
        let mut out_b = vec![0.0f32; len];
        out_r
            .par_iter_mut()
            .zip(out_g.par_iter_mut())
            .zip(out_b.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((ro, go), bo))| {
                let mut er = 0.0f32;
                let mut eg = 0.0f32;
                let mut eb = 0.0f32;
                for band in 0..NUM_SPECTRAL_BANDS {
                    let sd = self.downward.bands[band][i];
                    let sh = self.halation.bands[band][i];
                    er += sd * wd_r[band] + sh * wh_r[band];
                    eg += sd * wd_g[band] + sh * wh_g[band];
                    eb += sd * wd_b[band] + sh * wh_b[band];
                }
                *ro = er.max(0.0);
                *go = eg.max(0.0);
                *bo = eb.max(0.0);
            });

        RgbIrradianceField {
            width: self.downward.width,
            height: self.downward.height,
            frame_w_um: self.downward.frame_w_um,
            frame_h_um: self.downward.frame_h_um,
            r: out_r,
            g: out_g,
            b: out_b,
        }
    }
}

/// Wavelength-dependent base refractive index from Cauchy's dispersion equation
/// relative to 550 nm (`n(lambda) = n_550 + B * (1/lambda^2 - 1/550^2)`).
#[inline]
pub fn base_ior_for_wavelength(base_ior_550: f32, cauchy_b_nm2: f32, lambda_nm: f32) -> f32 {
    let inv_550 = 1.0 / (550.0 * 550.0);
    let inv_l = 1.0 / (lambda_nm.max(200.0) * lambda_nm.max(200.0));
    (base_ior_550 + cauchy_b_nm2 * (inv_l - inv_550)).max(1.01)
}

/// Returns the smallest even integer `>= min_len.max(2)` whose prime factors are `{2, 3, 5}`.
pub fn next_fast_fft_len(min_len: usize) -> usize {
    let mut n = min_len.max(2);
    if !n.is_multiple_of(2) {
        n += 1;
    }
    loop {
        let mut m = n;
        while m.is_multiple_of(2) {
            m /= 2;
        }
        while m.is_multiple_of(3) {
            m /= 3;
        }
        while m.is_multiple_of(5) {
            m /= 5;
        }
        if m == 1 {
            return n;
        }
        n += 2;
    }
}

/// Exact unpolarized Fresnel power reflectance at a dielectric base/air interface.
#[inline]
pub fn fresnel_unpolarized_reflectance(sin_theta: f32, n_base: f32) -> f32 {
    let sin_t = n_base * sin_theta;
    if sin_t >= 1.0 {
        return 1.0;
    }
    let cos_i = (1.0 - sin_theta * sin_theta).max(0.0).sqrt();
    let cos_t = (1.0 - sin_t * sin_t).max(0.0).sqrt();
    let rs = (n_base * cos_i - cos_t) / (n_base * cos_i + cos_t).max(1e-7);
    let rp = (cos_i - n_base * cos_t) / (cos_i + n_base * cos_t).max(1e-7);
    0.5 * (rs * rs + rp * rp)
}

/// Modified Bessel function of the first kind scaled by `exp(-x)`:
/// `exp(-x) * I_0(x)` for `x >= 0` using Abramowitz & Stegun 9.8.1 / 9.8.2.
#[inline]
pub fn exp_neg_i0(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 3.75 {
        let t = ax / 3.75;
        let t2 = t * t;
        let i0 = 1.0
            + t2 * (3.515_622_9
                + t2 * (3.089_942_4
                    + t2 * (1.206_749_2
                        + t2 * (0.265_973_2 + t2 * (0.036_076_8 + t2 * 0.004_581_3)))));
        (-ax).exp() * i0
    } else {
        let y = 3.75 / ax;
        let poly = 0.398_942_3
            + y * (0.013_285_92
                + y * (0.002_253_19
                    + y * (-0.001_575_65
                        + y * (0.009_162_81
                            + y * (-0.020_577_06
                                + y * (0.026_355_37
                                    + y * (-0.016_476_33 + y * 0.003_923_77)))))));
        (poly / ax.sqrt()).max(0.0)
    }
}

/// Builds a 2D normalized annular Fresnel base-reflection halation kernel (`(2*R+1)^2`).
pub fn build_fresnel_halation_kernel(
    pixel_um: f32,
    radius_px: usize,
    optics: &OpticsProfile,
) -> Vec<f32> {
    build_fresnel_halation_kernel_full(
        pixel_um,
        radius_px,
        optics.base_thickness_um,
        optics.base_ior,
        optics.base_absorption_per_mm,
        optics.emulsion_scatter_um,
        optics.base_bounces,
        optics.emulsion_return_reflectance,
        optics.pressure_plate_reflectance,
    )
}

/// Parameterized single-bounce 2D normalized annular Fresnel base-reflection halation kernel (`(2*R+1)^2`).
pub fn build_fresnel_halation_kernel_params(
    pixel_um: f32,
    radius_px: usize,
    base_thickness_um: f32,
    base_ior: f32,
    base_absorption_per_mm: f32,
    emulsion_scatter_um: f32,
) -> Vec<f32> {
    build_fresnel_halation_kernel_full(
        pixel_um,
        radius_px,
        base_thickness_um,
        base_ior,
        base_absorption_per_mm,
        emulsion_scatter_um,
        1,
        0.0,
        0.0,
    )
}

/// Parameterized multi-bounce 2D normalized annular Fresnel base-reflection halation kernel (`(2*R+1)^2`)
/// with exact 2D isotropic Gaussian polar Bessel-`I_0` emulsion scatter convolution.
#[allow(clippy::too_many_arguments)]
pub fn build_fresnel_halation_kernel_multibounce(
    pixel_um: f32,
    radius_px: usize,
    base_thickness_um: f32,
    base_ior: f32,
    base_absorption_per_mm: f32,
    emulsion_scatter_um: f32,
    base_bounces: u32,
    emulsion_return_reflectance: f32,
) -> Vec<f32> {
    build_fresnel_halation_kernel_full(
        pixel_um,
        radius_px,
        base_thickness_um,
        base_ior,
        base_absorption_per_mm,
        emulsion_scatter_um,
        base_bounces,
        emulsion_return_reflectance,
        0.0,
    )
}

/// Full multi-bounce Fresnel halation + camera pressure-plate bounce kernel (`(2*R+1)^2`)
/// with exact 2D isotropic Gaussian polar Bessel-`I_0` emulsion scatter convolution.
#[allow(clippy::too_many_arguments)]
pub fn build_fresnel_halation_kernel_full(
    pixel_um: f32,
    radius_px: usize,
    base_thickness_um: f32,
    base_ior: f32,
    base_absorption_per_mm: f32,
    emulsion_scatter_um: f32,
    base_bounces: u32,
    emulsion_return_reflectance: f32,
    pressure_plate_reflectance: f32,
) -> Vec<f32> {
    let abs_per_um = base_absorption_per_mm / 1000.0;
    let max_r_um = ((radius_px as f32) + 2.0) * pixel_um * SQRT_2 + 4.5 * emulsion_scatter_um;
    let radial_len = (max_r_um.ceil() as usize) + 2;
    let bounces = base_bounces.max(1);

    // 1D fine radial Fresnel profile (1 um steps) summed over internal base waveguide bounces
    let mut raw_radial = vec![0.0f32; radial_len];
    for (ri, out) in raw_radial.iter_mut().enumerate() {
        let r_um = ri as f32;
        let mut acc = 0.0f32;
        for m in 1..=bounces {
            let z_m = 2.0 * (m as f32) * base_thickness_um;
            let path_len = (r_um * r_um + z_m * z_m).sqrt();
            let sin_theta = r_um / path_len;
            let fresnel = fresnel_unpolarized_reflectance(sin_theta, base_ior);
            let bounce_refl =
                fresnel.powi(m as i32) * emulsion_return_reflectance.powi((m - 1) as i32);
            let geom = (z_m * z_m) / (path_len * path_len * path_len * path_len);
            let atten = (-abs_per_um * path_len).exp();
            acc += bounce_refl * geom * atten;

            if m == 1 && pressure_plate_reflectance > 0.0 {
                let z_pp = z_m + 160.0;
                let path_pp = (r_um * r_um + z_pp * z_pp).sqrt();
                let geom_pp = (z_pp * z_pp) / (path_pp * path_pp * path_pp * path_pp);
                acc += pressure_plate_reflectance * (1.0 - fresnel) * geom_pp * atten;
            }
        }
        *out = acc;
    }

    // Exact 2D isotropic Gaussian polar convolution via Hankel/Bessel-I_0 integral (1 um midpoint rule):
    // G_2d * f(r) = \int_0^\infty f(r') exp(-(r - r')^2 / (2 s^2)) * [exp(-r r' / s^2) I_0(r r' / s^2)] * (r' / s^2) dr'
    let s2 = emulsion_scatter_um * emulsion_scatter_um;
    let inv_2s2 = 0.5 / s2;
    let inv_s2 = 1.0 / s2;
    let blur_r = (4.0 * emulsion_scatter_um).ceil() as isize;
    let mut smooth_radial = vec![0.0f32; radial_len];
    for (ri, out) in smooth_radial.iter_mut().enumerate() {
        let r = ri as f32;
        let lo = (ri as isize - blur_r).max(0) as usize;
        let hi = ((ri as isize + blur_r) as usize).min(radial_len - 2);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for rp_i in lo..=hi {
            let rp = (rp_i as f32) + 0.5;
            let f_mid = 0.5 * (raw_radial[rp_i] + raw_radial[rp_i + 1]);
            let dr = r - rp;
            let w = (-(dr * dr) * inv_2s2).exp() * exp_neg_i0(r * rp * inv_s2) * rp * inv_s2;
            num += (w as f64) * (f_mid as f64);
            den += w as f64;
        }
        *out = if den > 0.0 {
            (num / den) as f32
        } else {
            raw_radial[ri]
        };
    }

    let sample_radial = |r_um: f32| -> f32 {
        let max_idx = (radial_len - 1) as f32;
        let u = r_um.clamp(0.0, max_idx);
        let i0 = u.floor() as usize;
        let i1 = (i0 + 1).min(radial_len - 1);
        let f = u - (i0 as f32);
        smooth_radial[i0] * (1.0 - f) + smooth_radial[i1] * f
    };

    let side = 2 * radius_px + 1;
    let mut kernel = vec![0.0f32; side * side];
    let r_i = radius_px as isize;
    let max_disk_um = (radius_px as f32) * pixel_um;

    // 2x2 sub-pixel supersampling avoids aliasing of the annular ring at coarse pixel pitches
    const SUB: [f32; 2] = [-0.25, 0.25];
    let mut sum = 0.0f64;

    for dy in -r_i..=r_i {
        for dx in -r_i..=r_i {
            let mut acc = 0.0f32;
            for &sy in &SUB {
                for &sx in &SUB {
                    let rx = ((dx as f32) + sx) * pixel_um;
                    let ry = ((dy as f32) + sy) * pixel_um;
                    let r_um = (rx * rx + ry * ry).sqrt();
                    if r_um <= max_disk_um {
                        acc += sample_radial(r_um);
                    }
                }
            }
            let val = 0.25 * acc;
            kernel[((dy + r_i) as usize) * side + ((dx + r_i) as usize)] = val;
            sum += val as f64;
        }
    }

    if sum > 0.0 {
        let inv = (1.0 / sum) as f32;
        for v in &mut kernel {
            *v *= inv;
        }
    } else {
        kernel[radius_px * side + radius_px] = 1.0;
    }

    kernel
}

/// Combines direct unscattered pass-through, intra-emulsion Mie turbidity, and Fresnel halation
/// for a single color channel.
pub fn build_channel_optical_kernel(
    pixel_um: f32,
    radius_px: usize,
    channel: usize,
    optics: &OpticsProfile,
    halation_kernel: &[f32],
    halation_multiplier: f32,
) -> Vec<f32> {
    build_band_optical_kernel(
        pixel_um,
        radius_px,
        optics.turbidity_sigma_um[channel],
        optics.turbidity_weight[channel],
        (optics.halation_strength_rgb[channel] * halation_multiplier).max(0.0),
        halation_kernel,
    )
}

/// Combines direct unscattered pass-through, intra-emulsion Mie turbidity, and Fresnel halation
/// for any scalar turbidity/halation band.
pub fn build_band_optical_kernel(
    pixel_um: f32,
    radius_px: usize,
    sigma_um: f32,
    turb_w: f32,
    hal_w: f32,
    halation_kernel: &[f32],
) -> Vec<f32> {
    let side = 2 * radius_px + 1;
    let r_i = radius_px as isize;

    let mut mie = vec![0.0f32; side * side];
    let mut mie_sum = 0.0f64;
    let max_mie_um = 6.0 * sigma_um;

    for dy in -r_i..=r_i {
        for dx in -r_i..=r_i {
            let r_um = (((dx * dx + dy * dy) as f32).sqrt()) * pixel_um;
            if r_um <= max_mie_um {
                let w = (-r_um / sigma_um).exp();
                mie[((dy + r_i) as usize) * side + ((dx + r_i) as usize)] = w;
                mie_sum += w as f64;
            }
        }
    }

    let mie_norm = if mie_sum > 0.0 {
        (1.0 / mie_sum) as f32
    } else {
        0.0
    };
    let total_inv = 1.0 / (1.0 + hal_w);

    let mut out = vec![0.0f32; side * side];
    for idx in 0..(side * side) {
        out[idx] = (turb_w * (mie[idx] * mie_norm) + hal_w * halation_kernel[idx]) * total_inv;
    }
    let center = radius_px * side + radius_px;
    out[center] += (1.0 - turb_w) * total_inv;
    out
}

fn transpose<T: Copy + Default>(src: &[T], src_w: usize, src_h: usize, dst: &mut [T]) {
    const TILE: usize = 32;
    for y0 in (0..src_h).step_by(TILE) {
        let y1 = (y0 + TILE).min(src_h);
        for x0 in (0..src_w).step_by(TILE) {
            let x1 = (x0 + TILE).min(src_w);
            for y in y0..y1 {
                for x in x0..x1 {
                    dst[x * src_h + y] = src[y * src_w + x];
                }
            }
        }
    }
}

/// Convolves a 2D image with a `(2*R+1)^2` kernel using separable `realfft` + `rustfft` + `rayon`
/// and edge-clamped replicate boundary padding.
pub fn convolve_2d_fft(
    input: &[f32],
    width: usize,
    height: usize,
    kernel: &[f32],
    kernel_radius: usize,
) -> Vec<f32> {
    assert_eq!(input.len(), width * height);
    let side = 2 * kernel_radius + 1;
    assert_eq!(kernel.len(), side * side);

    let fft_w = next_fast_fft_len(width + 2 * kernel_radius);
    let fft_h = next_fast_fft_len(height + 2 * kernel_radius);
    let spec_w = fft_w / 2 + 1;

    let mut real_planner = RealFftPlanner::<f32>::new();
    let r2c = real_planner.plan_fft_forward(fft_w);
    let c2r = real_planner.plan_fft_inverse(fft_w);

    let mut c_planner = FftPlanner::<f32>::new();
    let col_fwd = c_planner.plan_fft_forward(fft_h);
    let col_inv = c_planner.plan_fft_inverse(fft_h);

    // 1. Forward 2D FFT of wrapped kernel
    let mut k_pad = vec![0.0f32; fft_w * fft_h];
    let r_i = kernel_radius as isize;
    for dy in -r_i..=r_i {
        let ky = dy.rem_euclid(fft_h as isize) as usize;
        for dx in -r_i..=r_i {
            let kx = dx.rem_euclid(fft_w as isize) as usize;
            k_pad[ky * fft_w + kx] = kernel[((dy + r_i) as usize) * side + ((dx + r_i) as usize)];
        }
    }

    let mut k_spec = vec![Complex::new(0.0f32, 0.0); fft_h * spec_w];
    k_spec
        .par_chunks_exact_mut(spec_w)
        .zip(k_pad.par_chunks_exact_mut(fft_w))
        .for_each_init(
            || r2c.make_scratch_vec(),
            |scratch, (out_row, in_row)| {
                r2c.process_with_scratch(in_row, out_row, scratch)
                    .expect("kernel r2c");
            },
        );
    drop(k_pad);

    let mut k_col = vec![Complex::new(0.0f32, 0.0); spec_w * fft_h];
    transpose(&k_spec, spec_w, fft_h, &mut k_col);
    drop(k_spec);

    k_col.par_chunks_exact_mut(fft_h).for_each_init(
        || vec![Complex::new(0.0f32, 0.0); col_fwd.get_inplace_scratch_len()],
        |scratch, col| {
            col_fwd.process_with_scratch(col, scratch);
        },
    );

    // 2. Forward 2D FFT of replicate-padded input
    let mut in_pad = vec![0.0f32; fft_w * fft_h];
    in_pad
        .par_chunks_exact_mut(fft_w)
        .enumerate()
        .for_each(|(py, row)| {
            let sy = if py < height {
                py
            } else if py >= fft_h - kernel_radius {
                0
            } else {
                height - 1
            };
            let src_row = &input[sy * width..(sy + 1) * width];
            row[..width].copy_from_slice(src_row);
            let right_edge = src_row[width - 1];
            let left_edge = src_row[0];
            row[width..fft_w - kernel_radius].fill(right_edge);
            row[fft_w - kernel_radius..].fill(left_edge);
        });

    let mut in_spec = vec![Complex::new(0.0f32, 0.0); fft_h * spec_w];
    in_spec
        .par_chunks_exact_mut(spec_w)
        .zip(in_pad.par_chunks_exact_mut(fft_w))
        .for_each_init(
            || r2c.make_scratch_vec(),
            |scratch, (out_row, in_row)| {
                r2c.process_with_scratch(in_row, out_row, scratch)
                    .expect("input r2c");
            },
        );
    drop(in_pad);

    let mut in_col = vec![Complex::new(0.0f32, 0.0); spec_w * fft_h];
    transpose(&in_spec, spec_w, fft_h, &mut in_col);

    // 3. Column forward FFT -> pointwise multiply -> column inverse FFT
    let norm = 1.0 / ((fft_w * fft_h) as f32);
    in_col
        .par_chunks_exact_mut(fft_h)
        .zip(k_col.par_chunks_exact(fft_h))
        .for_each_init(
            || {
                let s_len = col_fwd
                    .get_inplace_scratch_len()
                    .max(col_inv.get_inplace_scratch_len());
                vec![Complex::new(0.0f32, 0.0); s_len]
            },
            |scratch, (col, k_c)| {
                col_fwd.process_with_scratch(col, scratch);
                for (a, &b) in col.iter_mut().zip(k_c.iter()) {
                    *a = (*a * b) * norm;
                }
                col_inv.process_with_scratch(col, scratch);
            },
        );
    drop(k_col);

    // 4. Transpose back -> row inverse C2R -> crop active [width x height]
    transpose(&in_col, fft_h, spec_w, &mut in_spec);
    drop(in_col);

    let mut out_pad = vec![0.0f32; fft_w * fft_h];
    out_pad
        .par_chunks_exact_mut(fft_w)
        .zip(in_spec.par_chunks_exact_mut(spec_w))
        .for_each_init(
            || c2r.make_scratch_vec(),
            |scratch, (out_row, spec_row)| {
                spec_row[0].im = 0.0;
                spec_row[spec_w - 1].im = 0.0;
                c2r.process_with_scratch(spec_row, out_row, scratch)
                    .expect("output c2r");
            },
        );

    let mut result = vec![0.0f32; width * height];
    for y in 0..height {
        let src = &out_pad[y * fft_w..y * fft_w + width];
        let dst = &mut result[y * width..(y + 1) * width];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s.max(0.0);
        }
    }
    result
}

/// Applies Stage 2 intra-emulsion Mie turbidity and annular Fresnel base-interface halation
/// across the continuous full-frame RGB irradiance field.
pub fn apply_optical_transport(
    input: &RgbIrradianceField,
    optics: &OpticsProfile,
    halation_multiplier: f32,
) -> OpticalTransportResult {
    let pixel_um = input.frame_w_um / (input.width as f32);
    let radius_px = ((optics.max_kernel_radius_mm * 1000.0) / pixel_um)
        .ceil()
        .clamp(8.0, 384.0) as usize;

    let halation_kernel = build_fresnel_halation_kernel(pixel_um, radius_px, optics);

    let w = input.width as usize;
    let h = input.height as usize;

    let k_r = build_channel_optical_kernel(
        pixel_um,
        radius_px,
        0,
        optics,
        &halation_kernel,
        halation_multiplier,
    );
    let out_r = convolve_2d_fft(&input.r, w, h, &k_r, radius_px);

    let k_g = build_channel_optical_kernel(
        pixel_um,
        radius_px,
        1,
        optics,
        &halation_kernel,
        halation_multiplier,
    );
    let out_g = convolve_2d_fft(&input.g, w, h, &k_g, radius_px);

    let k_b = build_channel_optical_kernel(
        pixel_um,
        radius_px,
        2,
        optics,
        &halation_kernel,
        halation_multiplier,
    );
    let out_b = convolve_2d_fft(&input.b, w, h, &k_b, radius_px);

    OpticalTransportResult {
        irradiance: RgbIrradianceField {
            width: input.width,
            height: input.height,
            frame_w_um: input.frame_w_um,
            frame_h_um: input.frame_h_um,
            r: out_r,
            g: out_g,
            b: out_b,
        },
        halation_kernel,
        kernel_radius_px: radius_px,
    }
}

/// Applies Stage 2 wavelength-dependent intra-emulsion Mie turbidity and Cauchy-dispersed
/// Fresnel base-interface halation sequentially across all 8 bands (400–680 nm).
pub fn apply_spectral_optical_transport(
    input: &SpectralIrradianceField,
    optics: &OpticsProfile,
    spectral: &SpectralProfile,
    halation_multiplier: f32,
) -> SpectralOpticalTransportResult {
    let pixel_um = input.frame_w_um / (input.width as f32);
    let radius_px = ((optics.max_kernel_radius_mm * 1000.0) / pixel_um)
        .ceil()
        .clamp(8.0, 384.0) as usize;
    let w = input.width as usize;
    let h = input.height as usize;

    let mut out_bands: [Vec<f32>; NUM_SPECTRAL_BANDS] = std::array::from_fn(|_| Vec::new());
    let mut down_bands: [Vec<f32>; NUM_SPECTRAL_BANDS] = std::array::from_fn(|_| Vec::new());
    let mut hal_bands: [Vec<f32>; NUM_SPECTRAL_BANDS] = std::array::from_fn(|_| Vec::new());
    let mut diag_halation_kernel = Vec::new();

    for b in 0..NUM_SPECTRAL_BANDS {
        let lam = SPECTRAL_WAVELENGTHS_NM[b];
        let ior = base_ior_for_wavelength(optics.base_ior, spectral.base_cauchy_b_nm2, lam);
        let hal_kernel = build_fresnel_halation_kernel_full(
            pixel_um,
            radius_px,
            optics.base_thickness_um,
            ior,
            spectral.base_absorption_8[b],
            optics.emulsion_scatter_um,
            optics.base_bounces,
            optics.emulsion_return_reflectance,
            optics.pressure_plate_reflectance,
        );
        let hal_w = (spectral.halation_strength_8[b] * halation_multiplier).max(0.0);
        let down_kernel = build_band_optical_kernel(
            pixel_um,
            radius_px,
            spectral.turbidity_sigma_8[b],
            spectral.turbidity_weight_8[b],
            0.0,
            &hal_kernel,
        );
        let down_scale = 1.0 / (1.0 + hal_w);
        let mut down_out = convolve_2d_fft(&input.bands[b], w, h, &down_kernel, radius_px);
        if hal_w > 0.0 {
            for v in &mut down_out {
                *v *= down_scale;
            }
            let hal_scale = hal_w * down_scale;
            let mut hal_out = convolve_2d_fft(&input.bands[b], w, h, &hal_kernel, radius_px);
            for v in &mut hal_out {
                *v *= hal_scale;
            }
            let comb = down_out
                .iter()
                .zip(hal_out.iter())
                .map(|(&d, &hl)| d + hl)
                .collect();
            out_bands[b] = comb;
            down_bands[b] = down_out;
            hal_bands[b] = hal_out;
        } else {
            out_bands[b] = down_out.clone();
            down_bands[b] = down_out;
            hal_bands[b] = vec![0.0f32; w * h];
        }
        if b == 6 {
            diag_halation_kernel = hal_kernel;
        }
    }

    SpectralOpticalTransportResult {
        irradiance: SpectralIrradianceField {
            width: input.width,
            height: input.height,
            frame_w_um: input.frame_w_um,
            frame_h_um: input.frame_h_um,
            bands: out_bands,
        },
        downward: SpectralIrradianceField {
            width: input.width,
            height: input.height,
            frame_w_um: input.frame_w_um,
            frame_h_um: input.frame_h_um,
            bands: down_bands,
        },
        halation: SpectralIrradianceField {
            width: input.width,
            height: input.height,
            frame_w_um: input.frame_w_um,
            frame_h_um: input.frame_h_um,
            bands: hal_bands,
        },
        halation_kernel: diag_halation_kernel,
        kernel_radius_px: radius_px,
    }
}
