use std::f32::consts::LN_10;

use rayon::prelude::*;

use crate::profile::{FilmMode, FilmProfile, ReadoutMode, SpectralProfile};
use crate::rng::{callier_effective_density, det_exp};
use crate::scene::{IrradianceField, RgbIrradianceField};

/// Number of discrete optical wavelength bands across the visible spectrum.
pub const NUM_SPECTRAL_BANDS: usize = 8;

/// Center wavelengths in nanometers for the 8 optical transport bands (400–680 nm, 40 nm step).
pub const SPECTRAL_WAVELENGTHS_NM: [f32; NUM_SPECTRAL_BANDS] =
    [400.0, 440.0, 480.0, 520.0, 560.0, 600.0, 640.0, 680.0];

// C-41 negative cyan/magenta/yellow dye absorption spectra across [400..680 nm]
pub const C41_DYE_C_8: [f32; NUM_SPECTRAL_BANDS] = [0.02, 0.02, 0.03, 0.05, 0.14, 0.54, 0.96, 1.00];
pub const C41_DYE_M_8: [f32; NUM_SPECTRAL_BANDS] = [0.06, 0.05, 0.16, 0.78, 1.00, 0.18, 0.03, 0.01];
pub const C41_DYE_Y_8: [f32; NUM_SPECTRAL_BANDS] = [0.76, 1.00, 0.64, 0.08, 0.02, 0.01, 0.01, 0.01];

// C-41 unexposed colored-coupler (orange mask) relative spectra across [400..680 nm]
pub const C41_MASK_C_8: [f32; NUM_SPECTRAL_BANDS] = [0.75, 0.95, 0.85, 0.95, 1.00, 0.12, 0.02, 0.00];
pub const C41_MASK_M_8: [f32; NUM_SPECTRAL_BANDS] = [0.85, 1.00, 0.72, 0.08, 0.02, 0.00, 0.00, 0.00];

// 8-band readout illuminant × filter sensitivities (normalized per [R, G, B] channel)
pub const READOUT_WEIGHTS_STATUS_M: [[f32; NUM_SPECTRAL_BANDS]; 3] = [
    [0.00, 0.00, 0.00, 0.00, 0.03, 0.22, 0.50, 0.25],
    [0.00, 0.00, 0.05, 0.42, 0.45, 0.08, 0.00, 0.00],
    [0.18, 0.56, 0.24, 0.02, 0.00, 0.00, 0.00, 0.00],
];
pub const READOUT_WEIGHTS_SCANNER_LED: [[f32; NUM_SPECTRAL_BANDS]; 3] = [
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.04, 0.88, 0.08],
    [0.00, 0.00, 0.00, 0.82, 0.18, 0.00, 0.00, 0.00],
    [0.06, 0.88, 0.06, 0.00, 0.00, 0.00, 0.00, 0.00],
];
pub const READOUT_WEIGHTS_ENLARGER: [[f32; NUM_SPECTRAL_BANDS]; 3] = [
    [0.00, 0.00, 0.00, 0.01, 0.06, 0.26, 0.44, 0.23],
    [0.00, 0.01, 0.08, 0.44, 0.39, 0.08, 0.00, 0.00],
    [0.12, 0.52, 0.32, 0.04, 0.00, 0.00, 0.00, 0.00],
];

// RA-4 print paper cyan/magenta/yellow dye spectra across [400..680 nm] (partition of unity so C=M=Y -> D65 neutral)
pub const PAPER_DYE_C_8: [f32; NUM_SPECTRAL_BANDS] = [0.00, 0.00, 0.00, 0.02, 0.12, 0.76, 0.97, 0.99];
pub const PAPER_DYE_M_8: [f32; NUM_SPECTRAL_BANDS] = [0.04, 0.06, 0.28, 0.84, 0.86, 0.24, 0.03, 0.01];
pub const PAPER_DYE_Y_8: [f32; NUM_SPECTRAL_BANDS] = [0.96, 0.94, 0.72, 0.14, 0.02, 0.00, 0.00, 0.00];

// CIE 1931 2-degree CMFs weighted by D65 spectral power, normalized so flat 1.0 reflectance -> D65 white XYZ
pub const CIE_D65_WEIGHTS_XYZ_8: [[f32; NUM_SPECTRAL_BANDS]; 3] = [
    [0.0056, 0.1458, 0.0419, 0.0268, 0.2484, 0.3775, 0.1003, 0.0042],
    [0.0002, 0.0096, 0.0609, 0.3016, 0.4163, 0.1783, 0.0317, 0.0014],
    [0.0268, 0.7332, 0.3282, 0.0008, 0.0000, 0.0000, 0.0000, 0.0000],
];

/// Evaluates polychromatic 8-band Beer-Lambert spectral negative transmittance `[T_R, T_G, T_B]`
/// from raw `[D_C, D_M, D_Y]` dye concentrations, matching `color_tile.wgsl` identically.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn spectral_dye_transmittance_rgb(
    d_cmy: [f32; 3],
    base_d_min_r: f32,
    clear_base_g: f32,
    clear_base_b: f32,
    mask_enabled: bool,
    mask_bleach: [f32; 2],
    mask_densities: [f32; 3], // [mask_c_g, mask_c_b, mask_m_b]
    callier_q: f32,
    callier_sat: f32,
    mode: ReadoutMode,
) -> [f32; 3] {
    let weights = match mode {
        ReadoutMode::StatusM | ReadoutMode::Broadband => &READOUT_WEIGHTS_STATUS_M,
        ReadoutMode::ScannerLed => &READOUT_WEIGHTS_SCANNER_LED,
        ReadoutMode::Enlarger => &READOUT_WEIGHTS_ENLARGER,
    };
    let d_c = d_cmy[0];
    let d_m = d_cmy[1];
    let d_y = d_cmy[2];
    let mc = if mask_enabled {
        det_exp(-mask_bleach[0] * d_c)
    } else {
        1.0
    };
    let mm = if mask_enabled {
        det_exp(-mask_bleach[1] * d_m)
    } else {
        1.0
    };

    let mut t_rgb = [0.0f32; 3];
    for b in 0..NUM_SPECTRAL_BANDS {
        let base_k = if b < 3 {
            clear_base_b
        } else if b < 5 {
            clear_base_g
        } else {
            base_d_min_r
        };
        let mask_k = mask_densities[0] * mc * C41_MASK_C_8[b]
            + mask_densities[2] * mm * C41_MASK_M_8[b];
        let dye_k = d_c * C41_DYE_C_8[b] + d_m * C41_DYE_M_8[b] + d_y * C41_DYE_Y_8[b];
        let d_eff = callier_effective_density(base_k + mask_k + dye_k, base_k, callier_q, callier_sat);
        let t_k = det_exp(-std::f32::consts::LN_10 * d_eff);
        t_rgb[0] += weights[0][b] * t_k;
        t_rgb[1] += weights[1][b] * t_k;
        t_rgb[2] += weights[2][b] * t_k;
    }
    t_rgb
}

// Partition-of-unity primary bases (each band sums to 1.00 so white [v, v, v] -> [v; 8]).
const BASIS_R: [f32; NUM_SPECTRAL_BANDS] = [0.00, 0.00, 0.00, 0.02, 0.12, 0.76, 0.97, 0.99];
const BASIS_G: [f32; NUM_SPECTRAL_BANDS] = [0.04, 0.06, 0.28, 0.84, 0.86, 0.24, 0.03, 0.01];
const BASIS_B: [f32; NUM_SPECTRAL_BANDS] = [0.96, 0.94, 0.72, 0.14, 0.02, 0.00, 0.00, 0.00];

// Row sums of BASIS_{R,G,B} so spectrum_8_to_rgb([v; 8]) == [v, v, v].
const BASIS_R_SUM: f32 = 2.86;
const BASIS_G_SUM: f32 = 2.36;
const BASIS_B_SUM: f32 = 2.78;

/// Continuous 8-band planar spectral irradiance field (400–680 nm, photons / um^2 per band).
#[derive(Debug, Clone)]
pub struct SpectralIrradianceField {
    pub width: u32,
    pub height: u32,
    pub frame_w_um: f32,
    pub frame_h_um: f32,
    pub bands: [Vec<f32>; NUM_SPECTRAL_BANDS],
}

/// Upsamples linear `[R, G, B]` irradiance into 8 smooth non-negative wavelength bands.
/// Preserves equal-energy white `[v, v, v] -> [v; 8]`.
#[inline]
pub fn rgb_to_spectrum_8(rgb: [f32; 3]) -> [f32; NUM_SPECTRAL_BANDS] {
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);
    let mut out = [0.0f32; NUM_SPECTRAL_BANDS];
    for i in 0..NUM_SPECTRAL_BANDS {
        out[i] = r * BASIS_R[i] + g * BASIS_G[i] + b * BASIS_B[i];
    }
    out
}

/// Integrates an 8-band spectrum back to display/diagnostic `[R, G, B]` (flat `[v; 8] -> [v, v, v]`).
#[inline]
pub fn spectrum_8_to_rgb(spec: [f32; NUM_SPECTRAL_BANDS]) -> [f32; 3] {
    let mut r = 0.0f32;
    let mut g = 0.0f32;
    let mut b = 0.0f32;
    for i in 0..NUM_SPECTRAL_BANDS {
        let s = spec[i].max(0.0);
        r += s * BASIS_R[i];
        g += s * BASIS_G[i];
        b += s * BASIS_B[i];
    }
    [r / BASIS_R_SUM, g / BASIS_G_SUM, b / BASIS_B_SUM]
}

/// Generates a narrowband or Gaussian emission spectrum centered at `center_nm` with `fwhm_nm`,
/// normalized so the average across all 8 bands equals `total_flux`.
pub fn gaussian_emission_spectrum(
    center_nm: f32,
    fwhm_nm: f32,
    total_flux: f32,
) -> [f32; NUM_SPECTRAL_BANDS] {
    let sigma = (fwhm_nm / 2.354_82_f32).max(1.0);
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut raw = [0.0f32; NUM_SPECTRAL_BANDS];
    let mut sum = 0.0f32;
    for (b, &lam) in SPECTRAL_WAVELENGTHS_NM.iter().enumerate() {
        let dl = lam - center_nm;
        let w = (-dl * dl * inv_2s2).exp();
        raw[b] = w;
        sum += w;
    }
    let scale = if sum > 0.0 {
        (NUM_SPECTRAL_BANDS as f32) * total_flux.max(0.0) / sum
    } else {
        0.0
    };
    for v in &mut raw {
        *v *= scale;
    }
    raw
}

impl SpectralIrradianceField {
    /// Upsamples a single optical wavelength band from an `RgbIrradianceField` into `out` in
    /// parallel, matching `SpectralIrradianceField::from_rgb(rgb).bands[band]`.
    pub fn rgb_to_band_into(rgb: &RgbIrradianceField, band: usize, out: &mut Vec<f32>) {
        let len = (rgb.width as usize) * (rgb.height as usize);
        out.resize(len, 0.0);
        let br = BASIS_R[band];
        let bg = BASIS_G[band];
        let bb = BASIS_B[band];
        out.par_iter_mut()
            .zip(
                rgb.r
                    .par_iter()
                    .zip(rgb.g.par_iter())
                    .zip(rgb.b.par_iter()),
            )
            .for_each(|(d, ((&r, &g), &b))| {
                *d = (r.max(0.0) * br + g.max(0.0) * bg + b.max(0.0) * bb).max(0.0);
            });
    }

    /// Upsamples an `RgbIrradianceField` into 8 optical wavelength bands in parallel.
    pub fn from_rgb(rgb: &RgbIrradianceField) -> Self {
        let len = (rgb.width as usize) * (rgb.height as usize);
        let mut bands: [Vec<f32>; NUM_SPECTRAL_BANDS] =
            std::array::from_fn(|_| vec![0.0f32; len]);
        bands.par_iter_mut().enumerate().for_each(|(b, dst)| {
            let br = BASIS_R[b];
            let bg = BASIS_G[b];
            let bb = BASIS_B[b];
            for (i, d) in dst.iter_mut().enumerate().take(len) {
                *d = (rgb.r[i].max(0.0) * br + rgb.g[i].max(0.0) * bg + rgb.b[i].max(0.0) * bb)
                    .max(0.0);
            }
        });
        Self {
            width: rgb.width,
            height: rgb.height,
            frame_w_um: rgb.frame_w_um,
            frame_h_um: rgb.frame_h_um,
            bands,
        }
    }

    /// Integrates all 8 bands back to a 3-band `RgbIrradianceField` for debug previews / EXR dumps.
    pub fn to_rgb(&self) -> RgbIrradianceField {
        let len = (self.width as usize) * (self.height as usize);
        let mut r = vec![0.0f32; len];
        let mut g = vec![0.0f32; len];
        let mut b = vec![0.0f32; len];
        r.par_iter_mut()
            .zip(g.par_iter_mut())
            .zip(b.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((ro, go), bo))| {
                let mut spec = [0.0f32; NUM_SPECTRAL_BANDS];
                for (band, slot) in spec.iter_mut().enumerate() {
                    *slot = self.bands[band][i];
                }
                let rgb = spectrum_8_to_rgb(spec);
                *ro = rgb[0];
                *go = rgb[1];
                *bo = rgb[2];
            });
        RgbIrradianceField {
            width: self.width,
            height: self.height,
            frame_w_um: self.frame_w_um,
            frame_h_um: self.frame_h_um,
            r,
            g,
            b,
        }
    }

    /// Projects the 8-band field (after optical transport) onto R/G/B emulsion actinic exposure,
    /// applying explicit wavelength-resolved yellow-filter transmittance below the top Blue layer.
    pub fn project_to_color_layers(&self, spectral: &SpectralProfile) -> RgbIrradianceField {
        let len = (self.width as usize) * (self.height as usize);
        let mut w_r = [0.0f32; NUM_SPECTRAL_BANDS];
        let mut w_g = [0.0f32; NUM_SPECTRAL_BANDS];
        let mut w_b = [0.0f32; NUM_SPECTRAL_BANDS];

        for b in 0..NUM_SPECTRAL_BANDS {
            let t_yf = (-LN_10 * spectral.yellow_filter_od_8[b]).exp();
            w_r[b] = t_yf * spectral.sens_r_8[b];
            w_g[b] = t_yf * spectral.sens_g_8[b];
            w_b[b] = spectral.sens_b_8[b];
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
                    let s = self.bands[band][i];
                    er += s * w_r[band];
                    eg += s * w_g[band];
                    eb += s * w_b[band];
                }
                *ro = er.max(0.0);
                *go = eg.max(0.0);
                *bo = eb.max(0.0);
            });

        RgbIrradianceField {
            width: self.width,
            height: self.height,
            frame_w_um: self.frame_w_um,
            frame_h_um: self.frame_h_um,
            r: out_r,
            g: out_g,
            b: out_b,
        }
    }

    /// Projects the 8-band field (after optical transport) onto panchromatic B&W actinic exposure.
    pub fn project_to_panchromatic(&self, spectral: &SpectralProfile) -> IrradianceField {
        let len = (self.width as usize) * (self.height as usize);
        let sum: f32 = spectral.panchromatic_sens_8.iter().sum::<f32>().max(1e-6);
        let mut weights = [0.0f32; NUM_SPECTRAL_BANDS];
        for (b, dst) in weights.iter_mut().enumerate() {
            *dst = spectral.panchromatic_sens_8[b] / sum;
        }

        let mut data = vec![0.0f32; len];
        data.par_iter_mut().enumerate().for_each(|(i, out)| {
            let mut acc = 0.0f32;
            for (band, &w) in weights.iter().enumerate() {
                acc += self.bands[band][i] * w;
            }
            *out = acc.max(0.0);
        });

        IrradianceField {
            width: self.width,
            height: self.height,
            frame_w_um: self.frame_w_um,
            frame_h_um: self.frame_h_um,
            data,
        }
    }

    /// Generates an 8-band spectral diagnostic target combining the 14-stop color chart with
    /// narrowband LED/laser/sodium swatches (`440, 532, 589, 640 nm`) and a tungsten halation orb.
    pub fn synthetic_spectral_chart(
        frame_w_mm: f32,
        frame_h_mm: f32,
        width: u32,
        height: u32,
    ) -> Self {
        let rgb = RgbIrradianceField::synthetic_color_chart(frame_w_mm, frame_h_mm, width, height);
        let mut field = Self::from_rgb(&rgb);

        let s440 = gaussian_emission_spectrum(440.0, 18.0, 26.0);
        let s532 = gaussian_emission_spectrum(532.0, 16.0, 26.0);
        let s589 = gaussian_emission_spectrum(589.0, 14.0, 26.0);
        let s640 = gaussian_emission_spectrum(640.0, 18.0, 26.0);
        let spectra = [s440, s532, s589, s640];

        // Place 4 narrowband swatches along a crisp band `yn in [0.45, 0.52)` and enrich the
        // right-panel halation beacon with deep-red/amber tungsten flux.
        for y in 0..height {
            let yn = (y as f32 + 0.5) / (height as f32);
            for x in 0..width {
                let xn = (x as f32 + 0.5) / (width as f32);
                let idx = (y as usize) * (width as usize) + (x as usize);
                if (0.45..0.52).contains(&yn) && (0.04..0.96).contains(&xn) {
                    let s_idx = (((xn - 0.04) / 0.92 * 4.0).floor() as usize).min(3);
                    for (b, band) in field.bands.iter_mut().enumerate() {
                        band[idx] = spectra[s_idx][b];
                    }
                } else if yn >= 0.52 && xn >= (2.0 / 3.0) {
                    let px = (xn - 2.0 / 3.0) * 3.0;
                    let py = (yn - 0.52) / 0.48;
                    let d2 = ((px - 0.52).powi(2) + (py - 0.72).powi(2)) / (0.055f32 * 0.055);
                    if d2 < 8.0 {
                        let glow = 4200.0 * (-d2 * d2).exp();
                        let tungsten = [0.18, 0.28, 0.45, 0.65, 0.85, 1.15, 1.45, 1.65];
                        for (b, band) in field.bands.iter_mut().enumerate() {
                            band[idx] += glow * tungsten[b];
                        }
                    }
                }
            }
        }
        field
    }
}

/// Adapts a `FilmProfile` for Stage-3 tiled exposure after 8-band spectral projection:
/// prevents double-applying the yellow filter in `ColorTileUniforms` while preserving each
/// sublayer's calibrated white-point gain.
pub fn prepare_profile_for_projected_spectral(profile: &FilmProfile) -> FilmProfile {
    let mut out = profile.clone();
    if out.mode == FilmMode::ColorNegative {
        let yf = profile.yellow_filter_od_rgb;
        let yf_trans = [
            (-LN_10 * yf[0]).exp(),
            (-LN_10 * yf[1]).exp(),
            (-LN_10 * yf[2]).exp(),
        ];
        out.yellow_filter_od_rgb = [0.0, 0.0, 0.0];
        for sub in &mut out.sublayers {
            let s = sub.spectral_sensitivity_rgb;
            let white_gain = if sub.receives_yellow_filter {
                s[0] * yf_trans[0] + s[1] * yf_trans[1] + s[2] * yf_trans[2]
            } else {
                s[0] + s[1] + s[2]
            };
            let mut mapped = [0.0f32; 3];
            mapped[(sub.color_layer as usize).min(2)] = white_gain;
            sub.spectral_sensitivity_rgb = mapped;
        }
    }
    out
}
