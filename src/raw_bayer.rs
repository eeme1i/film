use std::f32::consts::SQRT_2;
use std::path::Path;

use anyhow::{Context, Result, bail};
use rawler::RawImageData;
use rawler::cfa::CFAColor;
use rawler::decoders::{RawDecodeParams, RawLoader};
use rawler::rawimage::RawPhotometricInterpretation;
use rawler::rawsource::RawSource;
use rayon::prelude::*;

use crate::profile::BayerProfile;
use crate::rng::pcg_hash;
use crate::scene::RgbIrradianceField;

const XYZ_TO_SRGB: [[f32; 3]; 3] = [
    [3.240_454_2, -1.537_138_5, -0.498_531_4],
    [-0.969_266, 1.876_010_8, 0.041_556],
    [0.055_643_4, -0.204_025_9, 1.057_225_2],
];

/// Single-plane raw Bayer sensor mosaic with saturation flags and calibration metadata.
#[derive(Debug, Clone)]
pub struct RawMosaic {
    pub width: u32,
    pub height: u32,
    pub frame_w_mm: f32,
    pub frame_h_mm: f32,
    pub cfa_w: usize,
    pub cfa_h: usize,
    pub cfa_pattern: Vec<u8>,
    pub samples: Vec<f32>,
    pub clipped: Vec<u8>,
    pub wb_gains: [f32; 3],
    pub cam_to_rgb: [[f32; 3]; 3],
    pub exposure_ev: Option<f32>,
    pub exposure_time_s: Option<f32>,
}

impl RawMosaic {
    /// Returns the CFA color channel (`0 = R, 1 = G, 2 = B`) at sensor site `(x, y)`.
    #[inline]
    pub fn cfa_at(&self, x: usize, y: usize) -> usize {
        self.cfa_pattern[(y % self.cfa_h) * self.cfa_w + (x % self.cfa_w)] as usize
    }
}

/// Returns true if `path` has a recognized camera RAW / DNG extension.
pub fn is_raw_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "dng"
            | "cr2"
            | "cr3"
            | "nef"
            | "arw"
            | "raf"
            | "orf"
            | "rw2"
            | "pef"
            | "srw"
            | "dcr"
            | "kdc"
            | "mrw"
            | "3fr"
            | "iiq"
            | "rwl"
            | "erf"
            | "mef"
            | "mos"
            | "x3f"
    )
}

fn cfa_color_to_rgb_index(color: CFAColor) -> u8 {
    match color {
        CFAColor::RED => 0,
        CFAColor::GREEN | CFAColor::FUJI_GREEN => 1,
        CFAColor::BLUE => 2,
        _ => 1,
    }
}

fn build_cam_to_rgb(cam_to_xyz: [[f32; 4]; 3]) -> [[f32; 3]; 3] {
    let mut mat = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut sum = 0.0f32;
            for k in 0..3 {
                sum += XYZ_TO_SRGB[r][k] * cam_to_xyz[k][c];
            }
            mat[r][c] = sum;
        }
    }

    for row in &mut mat {
        let sum: f32 = row.iter().sum();
        if !sum.is_finite() || sum.abs() < 1e-4 {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
        for v in row.iter_mut() {
            *v /= sum;
        }
    }

    if mat.iter().flatten().any(|v| !v.is_finite()) {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    mat
}

/// Decodes a camera RAW/DNG file via `rawler` without demosaicing, preserving raw Bayer samples.
pub fn load_raw_bayer(path: &Path, frame_w_mm: f32, cfg: &BayerProfile) -> Result<RawMosaic> {
    let raw_source = RawSource::new(path)
        .with_context(|| format!("failed to open RAW file {}", path.display()))?;
    let loader = RawLoader::new();
    let decoder = loader
        .get_decoder(&raw_source)
        .with_context(|| format!("failed to find RAW decoder for {}", path.display()))?;
    let params = RawDecodeParams::default();
    let mut raw_img = decoder
        .raw_image(&raw_source, &params, false)
        .with_context(|| format!("rawler failed to decode {}", path.display()))?;
    let (exposure_ev, exposure_time_s) = decoder
        .raw_metadata(&raw_source, &params)
        .ok()
        .map(|meta| {
            let et = match meta.exif.exposure_time {
                Some(r) if r.d > 0 && r.n > 0 => Some((r.n as f64) / (r.d as f64)),
                _ => None,
            };
            let ev = et.and_then(|t| {
                let fnum = meta
                    .exif
                    .fnumber
                    .filter(|r| r.d > 0 && r.n > 0)
                    .map(|r| (r.n as f64) / (r.d as f64))
                    .unwrap_or(1.0);
                let iso = meta
                    .exif
                    .iso_speed
                    .or(meta.exif.recommended_exposure_index)
                    .or_else(|| meta.exif.iso_speed_ratings.map(u32::from))
                    .filter(|&v| v > 0)
                    .map(|v| v as f64)
                    .unwrap_or(100.0);
                let h = t * (iso / 100.0) / (fnum * fnum);
                if h > 0.0 && h.is_finite() {
                    Some(h.log2() as f32)
                } else {
                    None
                }
            });
            (ev, et.filter(|&t| t > 0.0 && t.is_finite()).map(|t| t as f32))
        })
        .unwrap_or((None, None));

    let cfa_base = match &raw_img.photometric {
        RawPhotometricInterpretation::Cfa(cfa_cfg) => cfa_cfg.cfa.clone(),
        RawPhotometricInterpretation::LinearRaw | RawPhotometricInterpretation::BlackIsZero => {
            if raw_img.cpp == 1 && raw_img.camera.cfa.width > 0 && raw_img.camera.cfa.height > 0 {
                raw_img.camera.cfa.clone()
            } else {
                bail!(
                    "RAW file {} is not a single-plane Bayer CFA image (cpp={})",
                    path.display(),
                    raw_img.cpp
                );
            }
        }
    };

    raw_img
        .apply_scaling()
        .with_context(|| format!("failed to normalize black/white levels for {}", path.display()))?;

    let full_w = raw_img.width;
    let full_h = raw_img.height;
    let (x0, y0, crop_w, crop_h) = if let Some(rect) = raw_img.crop_area.or(raw_img.active_area) {
        let rx = rect.p.x.min(full_w.saturating_sub(1));
        let ry = rect.p.y.min(full_h.saturating_sub(1));
        let rw = rect.d.w.min(full_w - rx);
        let rh = rect.d.h.min(full_h - ry);
        (rx, ry, rw, rh)
    } else {
        (0, 0, full_w, full_h)
    };

    if crop_w == 0 || crop_h == 0 {
        bail!("RAW file {} has zero-sized active area", path.display());
    }

    let cfa = cfa_base.shift(x0, y0);
    let cfa_w = cfa.width.max(1);
    let cfa_h = cfa.height.max(1);
    let mut cfa_pattern = Vec::with_capacity(cfa_w * cfa_h);
    for cy in 0..cfa_h {
        for cx in 0..cfa_w {
            cfa_pattern.push(cfa_color_to_rgb_index(cfa.cfa_color_at(cy, cx)));
        }
    }

    let raw_floats = match &raw_img.data {
        RawImageData::Float(v) => v,
        RawImageData::Integer(_) => bail!("expected float buffer after apply_scaling"),
    };

    let n = crop_w * crop_h;
    let mut samples = Vec::with_capacity(n);
    let mut clipped = Vec::with_capacity(n);
    for y in 0..crop_h {
        let src_row = (y0 + y) * full_w + x0;
        for x in 0..crop_w {
            let v = raw_floats[src_row + x].max(0.0);
            clipped.push(u8::from(v >= cfg.clip_threshold));
            samples.push(v);
        }
    }

    let wb_raw = if raw_img.wb_coeffs[0].is_finite()
        && raw_img.wb_coeffs[1].is_finite()
        && raw_img.wb_coeffs[2].is_finite()
        && raw_img.wb_coeffs[0] > 0.0
        && raw_img.wb_coeffs[1] > 0.0
        && raw_img.wb_coeffs[2] > 0.0
    {
        raw_img.wb_coeffs
    } else {
        raw_img.neutralwb()
    };

    let g_ref = wb_raw[1].max(1e-6);
    let wb_gains = [
        (wb_raw[0] / g_ref).clamp(0.25, 8.0),
        1.0,
        (wb_raw[2] / g_ref).clamp(0.25, 8.0),
    ];

    let cam_to_rgb = build_cam_to_rgb(raw_img.cam_to_xyz_normalized());
    let frame_h_mm = frame_w_mm * (crop_h as f32) / (crop_w as f32);

    Ok(RawMosaic {
        width: crop_w as u32,
        height: crop_h as u32,
        frame_w_mm,
        frame_h_mm,
        cfa_w,
        cfa_h,
        cfa_pattern,
        samples,
        clipped,
        wb_gains,
        cam_to_rgb,
        exposure_ev,
        exposure_time_s,
    })
}

/// Simulates a 12/14-bit RGGB Bayer sensor mosaic with realistic shot noise and full-well clipping.
pub fn simulate_bayer_mosaic(
    scene: &RgbIrradianceField,
    white_irradiance: f32,
    clip_threshold: f32,
    seed: u32,
) -> RawMosaic {
    let w = scene.width as usize;
    let h = scene.height as usize;
    let cfa_pattern = vec![0u8, 1u8, 1u8, 2u8]; // RGGB
    let mut samples = vec![0.0f32; w * h];
    let mut clipped = vec![0u8; w * h];

    samples
        .par_iter_mut()
        .zip(clipped.par_iter_mut())
        .enumerate()
        .for_each(|(idx, (s_out, clip_out))| {
            let x = idx % w;
            let y = idx / w;
            let c = cfa_pattern[(y & 1) * 2 + (x & 1)];
            let val = match c {
                0 => scene.r[idx],
                1 => scene.g[idx],
                _ => scene.b[idx],
            };
            let norm = (val / white_irradiance).max(0.0);

            // Deterministic Box-Muller shot noise scaled to ~12k e- full well capacity.
            let h1 = pcg_hash(seed ^ (idx as u32).wrapping_mul(747_796_405u32));
            let h2 = pcg_hash(h1 ^ 0x9E37_79B9u32);
            let u1 = (((h1 >> 8) as f32) / 16_777_216.0).max(1e-7);
            let u2 = ((h2 >> 8) as f32) / 16_777_216.0;
            let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
            let sigma = (norm / 12_000.0).sqrt();
            let noisy = (norm + z * sigma).max(0.0);

            *clip_out = u8::from(noisy >= clip_threshold);
            *s_out = noisy.min(1.0);
        });

    RawMosaic {
        width: scene.width,
        height: scene.height,
        frame_w_mm: scene.frame_w_mm_from_um(),
        frame_h_mm: scene.frame_h_mm_from_um(),
        cfa_w: 2,
        cfa_h: 2,
        cfa_pattern,
        samples,
        clipped,
        wb_gains: [1.0, 1.0, 1.0],
        cam_to_rgb: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        exposure_ev: Some(0.0),
        exposure_time_s: None,
    }
}

/// Simulates a bracketed stack of Bayer sensor mosaics at the given EV exposure offsets.
pub fn simulate_bracketed_bayer_mosaics(
    scene: &RgbIrradianceField,
    white_irradiance: f32,
    clip_threshold: f32,
    ev_offsets: &[f32],
    seed: u32,
) -> Vec<RawMosaic> {
    ev_offsets
        .iter()
        .enumerate()
        .map(|(k, &ev)| {
            let mut mosaic = simulate_bayer_mosaic(
                scene,
                white_irradiance / ev.exp2(),
                clip_threshold,
                seed ^ (k as u32).wrapping_mul(0x9E37_79B9u32),
            );
            mosaic.exposure_ev = Some(ev);
            mosaic
        })
        .collect()
}

/// Estimates the linear exposure gain ratio `other / base` from the median of overlapping
/// unclipped photosites in `[0.02, 0.85 * clip_threshold]`.
pub fn estimate_relative_exposure_gain(
    base: &RawMosaic,
    other: &RawMosaic,
    clip_threshold: f32,
) -> Option<f32> {
    let n = base.samples.len().min(other.samples.len());
    if n == 0 {
        return None;
    }
    let step = (n / 65_536).max(1);
    let max_valid = 0.85 * clip_threshold;
    let mut ratios = Vec::with_capacity((n / step).min(65_536));
    for i in (0..n).step_by(step) {
        if base.clipped[i] == 0 && other.clipped[i] == 0 {
            let vb = base.samples[i];
            let vo = other.samples[i];
            if vb >= 0.02 && vb <= max_valid && vo >= 0.02 && vo <= max_valid {
                ratios.push(vo / vb);
            }
        }
    }
    if ratios.len() < 32 {
        return None;
    }
    ratios.sort_by(|a, b| a.total_cmp(b));
    Some(ratios[ratios.len() / 2])
}

/// Merges a multi-exposure RAW/DNG bracket into a single floating-point HDR Bayer mosaic
/// normalized to the median-exposure reference frame.
pub fn merge_bracketed_mosaics(
    mosaics: &[RawMosaic],
    manual_ev_offsets: Option<&[f32]>,
    cfg: &BayerProfile,
) -> Result<(RawMosaic, Vec<f32>)> {
    if mosaics.is_empty() {
        bail!("cannot merge an empty bracket stack");
    }
    let first = &mosaics[0];
    for (idx, m) in mosaics.iter().enumerate().skip(1) {
        if m.width != first.width
            || m.height != first.height
            || m.cfa_w != first.cfa_w
            || m.cfa_h != first.cfa_h
            || m.cfa_pattern != first.cfa_pattern
        {
            bail!(
                "bracket frame {idx} geometry/CFA ({}x{}, {}x{}) does not match frame 0 ({}x{}, {}x{})",
                m.width,
                m.height,
                m.cfa_w,
                m.cfa_h,
                first.width,
                first.height,
                first.cfa_w,
                first.cfa_h
            );
        }
    }
    if let Some(evs) = manual_ev_offsets
        && evs.len() != mosaics.len()
    {
        bail!(
            "--bracket-ev count ({}) must match number of input frames ({})",
            evs.len(),
            mosaics.len()
        );
    }

    let k_len = mosaics.len();
    let (ref_idx, gains) = if let Some(evs) = manual_ev_offsets {
        for (idx, &ev) in evs.iter().enumerate() {
            if !ev.is_finite() {
                bail!("--bracket-ev[{idx}] must be finite");
            }
        }
        let mut order: Vec<usize> = (0..k_len).collect();
        order.sort_by(|&a, &b| evs[a].total_cmp(&evs[b]));
        let ref_idx = order[k_len / 2];
        let gains: Vec<f32> = evs.iter().map(|&ev| (ev - evs[ref_idx]).exp2()).collect();
        (ref_idx, gains)
    } else if mosaics.iter().all(|m| m.exposure_ev.is_some()) {
        let evs: Vec<f32> = mosaics.iter().map(|m| m.exposure_ev.unwrap()).collect();
        let mut order: Vec<usize> = (0..k_len).collect();
        order.sort_by(|&a, &b| evs[a].total_cmp(&evs[b]));
        let ref_idx = order[k_len / 2];
        let gains: Vec<f32> = evs.iter().map(|&ev| (ev - evs[ref_idx]).exp2()).collect();
        (ref_idx, gains)
    } else {
        let means: Vec<f64> = mosaics
            .iter()
            .map(|m| {
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                let step = (m.samples.len() / 65_536).max(1);
                for i in (0..m.samples.len()).step_by(step) {
                    if m.clipped[i] == 0 {
                        sum += m.samples[i] as f64;
                        cnt += 1;
                    }
                }
                if cnt > 0 { sum / (cnt as f64) } else { 1.0 }
            })
            .collect();
        let mut order: Vec<usize> = (0..k_len).collect();
        order.sort_by(|&a, &b| means[a].total_cmp(&means[b]));
        let ref_idx = order[k_len / 2];
        let mut abs_gains = vec![1.0f32; k_len];
        for j in 0..(k_len - 1) {
            let a = order[j];
            let b = order[j + 1];
            let ratio = estimate_relative_exposure_gain(&mosaics[a], &mosaics[b], cfg.clip_threshold)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "insufficient overlapping unclipped sites to align bracket frames {a} and {b} (pass --bracket-ev)"
                    )
                })?;
            abs_gains[b] = abs_gains[a] * ratio;
        }
        let ref_gain = abs_gains[ref_idx].max(1e-6);
        let gains: Vec<f32> = abs_gains.into_iter().map(|g| g / ref_gain).collect();
        (ref_idx, gains)
    };

    let resolved_evs: Vec<f32> = gains.iter().map(|&g| g.max(1e-6).log2()).collect();
    let (min_gain_idx, min_gain) = gains
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, &g)| (i, g.max(1e-6)))
        .unwrap_or((0, 1.0));

    let n = (first.width as usize) * (first.height as usize);
    let mut samples = vec![0.0f32; n];
    let mut clipped = vec![0u8; n];

    const READ_VAR: f32 = 1e-5;
    const SHOT_ALPHA: f32 = 1.0 / 12_000.0;
    let taper_band = (0.12 * cfg.clip_threshold).max(1e-4);

    samples
        .par_iter_mut()
        .zip(clipped.par_iter_mut())
        .enumerate()
        .for_each(|(idx, (s_out, clip_out))| {
            let mut sum_w = 0.0f32;
            let mut sum_ws = 0.0f32;
            for (k, m) in mosaics.iter().enumerate() {
                let v = m.samples[idx];
                if m.clipped[idx] == 0 && v < cfg.clip_threshold {
                    let g = gains[k];
                    let t_hi = ((cfg.clip_threshold - v) / taper_band).clamp(0.0, 1.0);
                    let var = READ_VAR + SHOT_ALPHA * v.max(0.0);
                    let w = (g * g / var) * (t_hi * t_hi);
                    sum_w += w;
                    sum_ws += w * (v / g);
                }
            }
            if sum_w > 0.0 {
                *s_out = sum_ws / sum_w;
                *clip_out = 0;
            } else {
                *s_out = mosaics[min_gain_idx].samples[idx] / min_gain;
                *clip_out = 1;
            }
        });

    let ref_m = &mosaics[ref_idx];
    Ok((
        RawMosaic {
            width: ref_m.width,
            height: ref_m.height,
            frame_w_mm: ref_m.frame_w_mm,
            frame_h_mm: ref_m.frame_h_mm,
            cfa_w: ref_m.cfa_w,
            cfa_h: ref_m.cfa_h,
            cfa_pattern: ref_m.cfa_pattern.clone(),
            samples,
            clipped,
            wb_gains: ref_m.wb_gains,
            cam_to_rgb: ref_m.cam_to_rgb,
            exposure_ev: Some(0.0),
            exposure_time_s: None,
        },
        resolved_evs,
    ))
}

trait SceneMmExt {
    fn frame_w_mm_from_um(&self) -> f32;
    fn frame_h_mm_from_um(&self) -> f32;
}

impl SceneMmExt for RgbIrradianceField {
    fn frame_w_mm_from_um(&self) -> f32 {
        self.frame_w_um / 1000.0
    }
    fn frame_h_mm_from_um(&self) -> f32 {
        self.frame_h_um / 1000.0
    }
}

/// Recovers clipped highlight flux from unsaturated color channels and radial slope extrapolation.
pub fn recover_clipped_highlights(mosaic: &mut RawMosaic, cfg: &BayerProfile) {
    let w = mosaic.width as usize;
    let h = mosaic.height as usize;
    let n = w * h;
    if n == 0 || !mosaic.clipped.contains(&1) {
        return;
    }

    let max_scale = cfg.max_recovery_stops.exp2();

    // Pass A: Cross-channel partial clip recovery using unsaturated sibling channels in 3x3 window.
    let orig_samples = mosaic.samples.clone();
    let mut partially_recovered = vec![false; n];
    for y in 0..h {
        let y_min = y.saturating_sub(1);
        let y_max = (y + 1).min(h - 1);
        let x_min_base = 0usize;
        for x in 0..w {
            let idx = y * w + x;
            if mosaic.clipped[idx] == 0 {
                continue;
            }
            let c = mosaic.cfa_at(x, y);
            let mut best_est = mosaic.samples[idx];
            let mut found_unclipped_other = false;

            let x_min = x.saturating_sub(1).max(x_min_base);
            let x_max = (x + 1).min(w - 1);
            let mut sum_c = [0.0f32; 3];
            let mut cnt_c = [0u32; 3];

            for ny in y_min..=y_max {
                for nx in x_min..=x_max {
                    let nidx = ny * w + nx;
                    if mosaic.clipped[nidx] == 0 {
                        let nc = mosaic.cfa_at(nx, ny);
                        sum_c[nc] += orig_samples[nidx];
                        cnt_c[nc] += 1;
                    }
                }
            }

            for oc in 0..3 {
                if oc != c && cnt_c[oc] > 0 {
                    found_unclipped_other = true;
                    let mean_oc = sum_c[oc] / (cnt_c[oc] as f32);
                    let est = mean_oc * (mosaic.wb_gains[oc] / mosaic.wb_gains[c]);
                    if est > best_est {
                        best_est = est;
                    }
                }
            }

            if found_unclipped_other {
                mosaic.samples[idx] = best_est.min(max_scale);
                partially_recovered[idx] = true;
            }
        }
    }

    // Pass B: Fully clipped core radial dome recovery via 2-pass Chamfer distance + rim slope propagation.
    let mut core_mask = vec![0u8; n];
    for idx in 0..n {
        if mosaic.clipped[idx] == 1 && !partially_recovered[idx] {
            core_mask[idx] = 1;
        }
    }

    let mut dist = vec![1e9f32; n];
    let mut slope = vec![0.08f32; n];

    // Seed distance = 0 and estimate rim slope on unsaturated pixels bordering the clipped core.
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if core_mask[idx] == 0 {
                dist[idx] = 0.0;
                let y0 = y.saturating_sub(2);
                let y1 = (y + 2).min(h - 1);
                let x0 = x.saturating_sub(2);
                let x1 = (x + 2).min(w - 1);
                let mut min_v = orig_samples[idx];
                let mut max_v = orig_samples[idx];
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let v = orig_samples[ny * w + nx];
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                }
                slope[idx] = ((max_v - min_v) * 0.45).clamp(0.06, 1.5);
            }
        }
    }

    // Forward Chamfer pass
    const FWD_OFFSETS: [(isize, isize, f32); 4] = [
        (-1, -1, SQRT_2),
        (0, -1, 1.0),
        (1, -1, SQRT_2),
        (-1, 0, 1.0),
    ];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if core_mask[idx] == 0 {
                continue;
            }
            let mut best_d = dist[idx];
            let mut best_s = slope[idx];
            for (dx, dy, step) in FWD_OFFSETS {
                let nx = (x as isize) + dx;
                let ny = (y as isize) + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    let nidx = (ny as usize) * w + (nx as usize);
                    let cand = dist[nidx] + step;
                    if cand < best_d {
                        best_d = cand;
                        best_s = slope[nidx];
                    }
                }
            }
            dist[idx] = best_d;
            slope[idx] = best_s;
        }
    }

    // Backward Chamfer pass
    const BWD_OFFSETS: [(isize, isize, f32); 4] = [
        (1, 1, SQRT_2),
        (0, 1, 1.0),
        (-1, 1, SQRT_2),
        (1, 0, 1.0),
    ];
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let idx = y * w + x;
            if core_mask[idx] == 0 {
                continue;
            }
            let mut best_d = dist[idx];
            let mut best_s = slope[idx];
            for (dx, dy, step) in BWD_OFFSETS {
                let nx = (x as isize) + dx;
                let ny = (y as isize) + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    let nidx = (ny as usize) * w + (nx as usize);
                    let cand = dist[nidx] + step;
                    if cand < best_d {
                        best_d = cand;
                        best_s = slope[nidx];
                    }
                }
            }
            dist[idx] = best_d;
            slope[idx] = best_s;
        }
    }

    let max_boost = (max_scale - 1.0).max(0.0);
    for idx in 0..n {
        if core_mask[idx] == 1 {
            let d = dist[idx].min(1024.0);
            let s = slope[idx].max(0.08);
            let boost = (s * d * (1.0 + 0.15 * d.min(16.0))).min(max_boost);
            let base = orig_samples[idx].max(1.0);
            mosaic.samples[idx] = mosaic.samples[idx].max(base + boost * base);
        }
    }
}

/// Reconstructs a continuous 3-band linear irradiance field from a Bayer mosaic via optical PSF splatting.
/// Uses a fast strip-based separable 2-pass algorithm for 2x2 Bayer patterns.
pub fn splat_bayer_to_irradiance(
    mosaic: &RawMosaic,
    cfg: &BayerProfile,
) -> Result<RgbIrradianceField> {
    if mosaic.cfa_w == 2 && mosaic.cfa_h == 2 {
        splat_bayer_separable_2x2(mosaic, cfg)
    } else {
        splat_bayer_direct(mosaic, cfg)
    }
}

/// General 2D optical PSF splat supporting arbitrary CFA dimensions (e.g. 6x6 X-Trans).
pub fn splat_bayer_direct(mosaic: &RawMosaic, cfg: &BayerProfile) -> Result<RgbIrradianceField> {
    let w = mosaic.width as usize;
    let h = mosaic.height as usize;
    if w == 0 || h == 0 {
        bail!("cannot splat empty Bayer mosaic");
    }

    let rad = (3.0 * cfg.lens_psf_wing_px).ceil().max(2.0) as i32;
    let side = (2 * rad + 1) as usize;
    let inv_2core = 0.5 / (cfg.lens_psf_core_px * cfg.lens_psf_core_px);
    let inv_2wing = 0.5 / (cfg.lens_psf_wing_px * cfg.lens_psf_wing_px);
    let w_core = 1.0 - cfg.lens_psf_wing_weight;
    let w_wing = cfg.lens_psf_wing_weight;

    let mut psf_table = vec![0.0f32; side * side];
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let r2 = ((dx * dx + dy * dy) as f32).max(0.0);
            let k = w_core * (-r2 * inv_2core).exp() + w_wing * (-r2 * inv_2wing).exp();
            psf_table[((dy + rad) as usize) * side + ((dx + rad) as usize)] = k;
        }
    }

    let n = w * h;
    let mut r_plane = vec![0.0f32; n];
    let mut g_plane = vec![0.0f32; n];
    let mut b_plane = vec![0.0f32; n];

    r_plane
        .par_chunks_exact_mut(w)
        .zip(g_plane.par_chunks_exact_mut(w))
        .zip(b_plane.par_chunks_exact_mut(w))
        .enumerate()
        .for_each(|(y, ((r_row, g_row), b_row))| {
            let yi = y as i32;
            let sy_min = (yi - rad).max(0);
            let sy_max = (yi + rad).min((h as i32) - 1);

            for x in 0..w {
                let xi = x as i32;
                let sx_min = (xi - rad).max(0);
                let sx_max = (xi + rad).min((w as i32) - 1);

                let mut num = [0.0f32; 3];
                let mut den = [0.0f32; 3];

                for sy in sy_min..=sy_max {
                    let ky = (sy - yi + rad) as usize;
                    let row_off = (sy as usize) * w;
                    let psf_row = ky * side;
                    for sx in sx_min..=sx_max {
                        let kx = (sx - xi + rad) as usize;
                        let k = psf_table[psf_row + kx];
                        let c = mosaic.cfa_at(sx as usize, sy as usize);
                        num[c] += k * mosaic.samples[row_off + (sx as usize)];
                        den[c] += k;
                    }
                }

                let cam = [
                    (num[0] / den[0].max(1e-6)) * mosaic.wb_gains[0],
                    (num[1] / den[1].max(1e-6)) * mosaic.wb_gains[1],
                    (num[2] / den[2].max(1e-6)) * mosaic.wb_gains[2],
                ];

                let m = &mosaic.cam_to_rgb;
                let rr = (m[0][0] * cam[0] + m[0][1] * cam[1] + m[0][2] * cam[2]).max(0.0);
                let gg = (m[1][0] * cam[0] + m[1][1] * cam[1] + m[1][2] * cam[2]).max(0.0);
                let bb = (m[2][0] * cam[0] + m[2][1] * cam[1] + m[2][2] * cam[2]).max(0.0);

                r_row[x] = rr * cfg.white_irradiance;
                g_row[x] = gg * cfg.white_irradiance;
                b_row[x] = bb * cfg.white_irradiance;
            }
        });

    RgbIrradianceField::new(
        mosaic.width,
        mosaic.height,
        mosaic.frame_w_mm,
        mosaic.frame_h_mm,
        r_plane,
        g_plane,
        b_plane,
    )
}

#[derive(Clone, Copy, Default)]
struct HorizRowAccum {
    num_core: [f32; 2],
    den_core: [f32; 2],
    num_wing: [f32; 2],
    den_wing: [f32; 2],
}

fn splat_bayer_separable_2x2(
    mosaic: &RawMosaic,
    cfg: &BayerProfile,
) -> Result<RgbIrradianceField> {
    const STRIP_H: usize = 128;

    let w = mosaic.width as usize;
    let h = mosaic.height as usize;
    if w == 0 || h == 0 {
        bail!("cannot splat empty Bayer mosaic");
    }

    let rad = (3.0 * cfg.lens_psf_wing_px).ceil().max(2.0) as i32;
    let side = (2 * rad + 1) as usize;
    let rad_u = rad as usize;
    let inv_2core = 0.5 / (cfg.lens_psf_core_px * cfg.lens_psf_core_px);
    let inv_2wing = 0.5 / (cfg.lens_psf_wing_px * cfg.lens_psf_wing_px);
    let w_core = 1.0 - cfg.lens_psf_wing_weight;
    let w_wing = cfg.lens_psf_wing_weight;

    let mut g_core = vec![0.0f32; side];
    let mut g_wing = vec![0.0f32; side];
    for d in -rad..=rad {
        let d2 = (d * d) as f32;
        let idx = (d + rad) as usize;
        g_core[idx] = (-d2 * inv_2core).exp();
        g_wing[idx] = (-d2 * inv_2wing).exp();
    }

    let cfa_lut = [
        [mosaic.cfa_at(0, 0), mosaic.cfa_at(1, 0)],
        [mosaic.cfa_at(0, 1), mosaic.cfa_at(1, 1)],
    ];

    let n = w * h;
    let mut r_plane = vec![0.0f32; n];
    let mut g_plane = vec![0.0f32; n];
    let mut b_plane = vec![0.0f32; n];

    let max_strip_rows = STRIP_H + 2 * rad_u;
    let mut strip_buf = vec![HorizRowAccum::default(); max_strip_rows * w];

    for y_out0 in (0..h).step_by(STRIP_H) {
        let y_out1 = (y_out0 + STRIP_H).min(h);
        let strip_h_out = y_out1 - y_out0;
        let sy0 = y_out0.saturating_sub(rad_u);
        let sy1 = (y_out1 + rad_u).min(h);
        let strip_rows = sy1 - sy0;

        // Horizontal 1D pass over [sy0..sy1)
        strip_buf[..strip_rows * w]
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(local_sy, horiz_row)| {
                let sy = sy0 + local_sy;
                let src_row = &mosaic.samples[sy * w..(sy + 1) * w];
                for (x, h_out) in horiz_row.iter_mut().enumerate().take(w) {
                    let xi = x as i32;
                    let sx_min = (xi - rad).max(0);
                    let sx_max = (xi + rad).min((w as i32) - 1);
                    let mut acc = HorizRowAccum::default();

                    for sx in sx_min..=sx_max {
                        let k_idx = (sx - xi + rad) as usize;
                        let gc = g_core[k_idx];
                        let gw = g_wing[k_idx];
                        let px = (sx as usize) & 1;
                        let s = src_row[sx as usize];
                        acc.num_core[px] += gc * s;
                        acc.den_core[px] += gc;
                        acc.num_wing[px] += gw * s;
                        acc.den_wing[px] += gw;
                    }
                    *h_out = acc;
                }
            });

        // Vertical 1D pass over output rows [y_out0..y_out1)
        let out_off = y_out0 * w;
        let out_len = strip_h_out * w;
        let strip_ref = &strip_buf[..strip_rows * w];

        r_plane[out_off..out_off + out_len]
            .par_chunks_exact_mut(w)
            .zip(g_plane[out_off..out_off + out_len].par_chunks_exact_mut(w))
            .zip(b_plane[out_off..out_off + out_len].par_chunks_exact_mut(w))
            .enumerate()
            .for_each(|(local_y, ((r_row, g_row), b_row))| {
                let y = y_out0 + local_y;
                let yi = y as i32;
                let sy_min = (yi - rad).max(0) as usize;
                let sy_max = (yi + rad).min((h as i32) - 1) as usize;

                for x in 0..w {
                    let mut num = [0.0f32; 3];
                    let mut den = [0.0f32; 3];

                    for sy in sy_min..=sy_max {
                        let ky = ((sy as i32) - yi + rad) as usize;
                        let gc = w_core * g_core[ky];
                        let gw = w_wing * g_wing[ky];
                        let h_acc = strip_ref[(sy - sy0) * w + x];
                        let py = sy & 1;

                        let c0 = cfa_lut[py][0];
                        num[c0] += gc * h_acc.num_core[0] + gw * h_acc.num_wing[0];
                        den[c0] += gc * h_acc.den_core[0] + gw * h_acc.den_wing[0];

                        let c1 = cfa_lut[py][1];
                        num[c1] += gc * h_acc.num_core[1] + gw * h_acc.num_wing[1];
                        den[c1] += gc * h_acc.den_core[1] + gw * h_acc.den_wing[1];
                    }

                    let cam = [
                        (num[0] / den[0].max(1e-6)) * mosaic.wb_gains[0],
                        (num[1] / den[1].max(1e-6)) * mosaic.wb_gains[1],
                        (num[2] / den[2].max(1e-6)) * mosaic.wb_gains[2],
                    ];

                    let m = &mosaic.cam_to_rgb;
                    let rr = (m[0][0] * cam[0] + m[0][1] * cam[1] + m[0][2] * cam[2]).max(0.0);
                    let gg = (m[1][0] * cam[0] + m[1][1] * cam[1] + m[1][2] * cam[2]).max(0.0);
                    let bb = (m[2][0] * cam[0] + m[2][1] * cam[1] + m[2][2] * cam[2]).max(0.0);

                    r_row[x] = rr * cfg.white_irradiance;
                    g_row[x] = gg * cfg.white_irradiance;
                    b_row[x] = bb * cfg.white_irradiance;
                }
            });
    }

    RgbIrradianceField::new(
        mosaic.width,
        mosaic.height,
        mosaic.frame_w_mm,
        mosaic.frame_h_mm,
        r_plane,
        g_plane,
        b_plane,
    )
}
