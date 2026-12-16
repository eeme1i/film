use std::f32::consts::PI;

/// Summary metrics extracted from a sensitometric H&D characteristic curve.
#[derive(Debug, Clone, Copy)]
pub struct SensitometryMetrics {
    pub d_min: f32,
    pub d_max: f32,
    /// Interpolated `log10(H)` where density reaches `d_min + 0.10` (ISO speed point).
    pub log_h_speed_point: Option<f32>,
    /// Average gradient (Contrast Index) across `[log_h_speed, log_h_speed + 1.5]`.
    pub contrast_index: f32,
}

/// Extracts $D_{\min}$, $D_{\max}$, ISO $0.10 + D_{\min}$ speed point, and Contrast Index
/// from an ordered `(log_h, densities)` sensitometric step-wedge curve.
pub fn measure_hd_curve(log_h: &[f32], densities: &[f32]) -> SensitometryMetrics {
    assert_eq!(log_h.len(), densities.len());
    assert!(log_h.len() >= 2);

    let d_min = densities.iter().copied().fold(f32::INFINITY, f32::min);
    let d_max = densities.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let target = d_min + 0.10;

    let mut speed_pt = None;
    for i in 0..(log_h.len() - 1) {
        let d0 = densities[i];
        let d1 = densities[i + 1];
        if (d0 <= target && d1 >= target) || (d0 >= target && d1 <= target) {
            let denom = d1 - d0;
            let frac = if denom.abs() > 1e-6 {
                ((target - d0) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            speed_pt = Some(log_h[i] + frac * (log_h[i + 1] - log_h[i]));
            break;
        }
    }

    let sample_d = |h: f32| -> f32 {
        if h <= log_h[0] {
            return densities[0];
        }
        let last = log_h.len() - 1;
        if h >= log_h[last] {
            return densities[last];
        }
        let idx = log_h
            .partition_point(|&x| x <= h)
            .saturating_sub(1)
            .min(last - 1);
        let span = (log_h[idx + 1] - log_h[idx]).max(1e-6);
        let f = ((h - log_h[idx]) / span).clamp(0.0, 1.0);
        densities[idx] * (1.0 - f) + densities[idx + 1] * f
    };

    let h_lo = speed_pt.unwrap_or(log_h[0]);
    let h_hi = (h_lo + 1.5).min(log_h[log_h.len() - 1]);
    let contrast_index = if h_hi > h_lo + 1e-4 {
        (sample_d(h_hi) - sample_d(h_lo)) / (h_hi - h_lo)
    } else {
        0.0
    };

    SensitometryMetrics {
        d_min,
        d_max,
        log_h_speed_point: speed_pt,
        contrast_index,
    }
}

/// Measures diffuse **Selwyn RMS granularity** (`sigma_D * sqrt(2 * A)`) using a circular
/// microdensitometer aperture of diameter `aperture_um` (ISO standard `48 µm`) over non-overlapping patches.
pub fn measure_selwyn_rms_granularity(
    transmittance: &[f32],
    width: u32,
    height: u32,
    px_per_mm: f32,
    aperture_um: f32,
) -> f32 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || transmittance.len() != w * h {
        return 0.0;
    }
    let px_um = 1000.0 / px_per_mm.max(1e-3);
    let r_um = 0.5 * aperture_um.max(px_um);
    let step_px = ((aperture_um / px_um).round() as usize).max(2);
    let rad_px = (r_um / px_um).ceil() as isize;

    let mut aperture_densities = Vec::new();
    let r2 = r_um * r_um;

    let mut cy = rad_px as usize;
    while cy + (rad_px as usize) < h {
        let mut cx = rad_px as usize;
        while cx + (rad_px as usize) < w {
            let mut sum_t = 0.0f64;
            let mut cnt = 0usize;
            for dy in -rad_px..=rad_px {
                let y = ((cy as isize) + dy) as usize;
                for dx in -rad_px..=rad_px {
                    let dist2 = (((dx * dx + dy * dy) as f32) * px_um * px_um).max(0.0);
                    if dist2 <= r2 {
                        let x = ((cx as isize) + dx) as usize;
                        sum_t += transmittance[y * w + x] as f64;
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                let mean_t = (sum_t / (cnt as f64)).max(1e-6);
                aperture_densities.push(-mean_t.log10());
            }
            cx += step_px;
        }
        cy += step_px;
    }

    if aperture_densities.len() < 2 {
        return 0.0;
    }
    let n = aperture_densities.len() as f64;
    let mean = aperture_densities.iter().sum::<f64>() / n;
    let var = aperture_densities
        .iter()
        .map(|&d| (d - mean) * (d - mean))
        .sum::<f64>()
        / (n - 1.0);
    let sigma_d = var.sqrt();
    let area_um2 = (PI as f64) * (r_um as f64) * (r_um as f64);
    (sigma_d * (2.0 * area_um2).sqrt()) as f32
}

/// Measures normalized spatial frequency response (MTF) `(cy/mm, mtf)` from a vertical knife-edge
/// transmittance profile via 1D LSF discrete Fourier transform.
pub fn measure_knife_edge_mtf(
    transmittance: &[f32],
    width: u32,
    height: u32,
    px_per_mm: f32,
) -> Vec<(f32, f32)> {
    let w = width as usize;
    let h = height as usize;
    if w < 4 || h < 2 || transmittance.len() != w * h {
        return Vec::new();
    }

    let y_lo = (h / 8).min(h - 1);
    let y_hi = (h - y_lo).max(y_lo + 1);
    let rows = (y_hi - y_lo) as f64;

    let mut esf = vec![0.0f64; w];
    for x in 0..w {
        let mut s = 0.0f64;
        for y in y_lo..y_hi {
            let t = transmittance[y * w + x].max(1e-6) as f64;
            s += -t.log10();
        }
        esf[x] = s / rows;
    }

    let mut lsf = Vec::with_capacity(w - 1);
    let mut lsf_sum = 0.0f64;
    for x in 0..(w - 1) {
        let diff = esf[x + 1] - esf[x];
        lsf.push(diff);
        lsf_sum += diff;
    }
    if lsf_sum.abs() < 1e-9 {
        return Vec::new();
    }
    let inv_sum = 1.0 / lsf_sum;

    let n = lsf.len();
    let max_k = (n / 2).min(48);
    let mut out = Vec::with_capacity(max_k + 1);
    for k in 0..=max_k {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        let omega = 2.0 * (std::f64::consts::PI) * (k as f64) / (n as f64);
        for (x, &v) in lsf.iter().enumerate() {
            let angle = omega * (x as f64);
            re += v * angle.cos();
            im -= v * angle.sin();
        }
        let mag = (re * re + im * im).sqrt() * inv_sum.abs();
        let freq_cy_mm = (k as f32) * px_per_mm / (n as f32);
        out.push((freq_cy_mm, mag as f32));
    }
    out
}
