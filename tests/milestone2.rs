use film::optical::{
    apply_optical_transport, apply_spectral_optical_transport,
    apply_spectral_optical_transport_streamed_color, build_fresnel_halation_kernel,
    convolve_2d_fft,
};
use film::profile::{BayerProfile, FilmProfile, OpticsProfile};
use film::raw_bayer::{
    recover_clipped_highlights, simulate_bayer_mosaic, splat_bayer_to_irradiance,
};
use film::scene::RgbIrradianceField;
use film::spectral::SpectralIrradianceField;

#[test]
fn fresnel_halation_annular_ring() {
    let optics = OpticsProfile::default();
    let pixel_um = 5.0f32;
    let radius_px = 120usize;
    let kernel = build_fresnel_halation_kernel(pixel_um, radius_px, &optics);
    let side = 2 * radius_px + 1;

    let sum: f32 = kernel.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "kernel sum={sum}");

    let center_val = kernel[radius_px * side + radius_px];

    // Critical angle radius: r_c = 2 * h * tan(asin(1 / n))
    let sin_c = 1.0 / optics.base_ior;
    let tan_c = sin_c / (1.0 - sin_c * sin_c).sqrt();
    let r_c_um = 2.0 * optics.base_thickness_um * tan_c;

    let mut max_val = 0.0f32;
    let mut max_r_um = 0.0f32;
    for dx in 0..=radius_px {
        let val = kernel[radius_px * side + (radius_px + dx)];
        if val > max_val {
            max_val = val;
            max_r_um = (dx as f32) * pixel_um;
        }
    }

    eprintln!(
        "Fresnel ring: expected r_c={r_c_um:.1} um, observed peak at {max_r_um:.1} um (peak={max_val:.6}, center={center_val:.6})"
    );
    assert!(
        (max_r_um - r_c_um).abs() <= 25.0,
        "peak radius {max_r_um} um far from critical radius {r_c_um} um"
    );
    assert!(
        max_val > 2.5 * center_val,
        "expected bright annular TIR rim (>2.5x center), got {max_val} vs {center_val}"
    );
}

#[test]
fn fft_matches_direct_convolution() {
    let w = 64usize;
    let h = 48usize;
    let radius = 7usize;
    let side = 2 * radius + 1;

    let mut input = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let fx = (x as f32) * 0.19;
            let fy = (y as f32) * 0.23;
            let spike = if x == 27 && y == 19 { 120.0 } else { 0.0 };
            input[y * w + x] = 1.5 + 0.8 * fx.sin() + 0.5 * fy.cos() + spike;
        }
    }

    let mut kernel = vec![0.0f32; side * side];
    let mut ksum = 0.0f32;
    for dy in -(radius as isize)..=(radius as isize) {
        for dx in -(radius as isize)..=(radius as isize) {
            let r = ((dx * dx + dy * dy) as f32).sqrt();
            let ring = (-((r - 4.0) * (r - 4.0)) / 3.0).exp();
            let val = if dx == 0 && dy == 0 { 0.5 + ring } else { ring };
            kernel[((dy + radius as isize) as usize) * side + ((dx + radius as isize) as usize)] = val;
            ksum += val;
        }
    }
    for v in &mut kernel {
        *v /= ksum;
    }

    // Naive direct convolution with replicate border clamping
    let mut direct = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for dy in -(radius as isize)..=(radius as isize) {
                let sy = ((y as isize) - dy).clamp(0, (h as isize) - 1) as usize;
                for dx in -(radius as isize)..=(radius as isize) {
                    let sx = ((x as isize) - dx).clamp(0, (w as isize) - 1) as usize;
                    let kv = kernel
                        [((dy + radius as isize) as usize) * side + ((dx + radius as isize) as usize)];
                    acc += input[sy * w + sx] * kv;
                }
            }
            direct[y * w + x] = acc.max(0.0);
        }
    }

    let fft_out = convolve_2d_fft(&input, w, h, &kernel, radius);
    let mut max_err = 0.0f32;
    for (a, b) in direct.iter().zip(fft_out.iter()) {
        max_err = max_err.max((a - b).abs());
    }
    eprintln!("FFT vs direct convolution max_abs_err={max_err:.6e}");
    assert!(max_err < 1e-4, "FFT convolution mismatch: {max_err}");
}

#[test]
fn bayer_psf_splat_and_highlight_recovery() {
    let w = 160u32;
    let h = 160u32;
    let white = 128.0f32;
    let n = (w as usize) * (h as usize);
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];

    // Top-left quadrant: flat midtone (0.4 * white); center-right: 8x-white bright orb (r=16 px)
    for y in 0..h {
        for x in 0..w {
            let idx = (y as usize) * (w as usize) + (x as usize);
            let dx = (x as f32) - 104.0;
            let dy = (y as f32) - 80.0;
            let d2 = (dx * dx + dy * dy) / (16.0 * 16.0);
            let orb = (8.0 * white) * (-d2).exp();
            let val = 0.4 * white + orb;
            r[idx] = val;
            g[idx] = val;
            b[idx] = val;
        }
    }

    let scene = RgbIrradianceField::new(w, h, 0.8, 0.8, r, g, b).expect("valid scene");
    let cfg = BayerProfile::default();
    let mut mosaic = simulate_bayer_mosaic(&scene, white, cfg.clip_threshold, 42);
    let clipped_n = mosaic.clipped.iter().filter(|&&c| c == 1).count();
    assert!(clipped_n > 100, "expected clipped orb core, got {clipped_n}");

    recover_clipped_highlights(&mut mosaic, &cfg);
    let splatted = splat_bayer_to_irradiance(&mosaic, &cfg).expect("PSF splat");

    // Verify flat midtone region has no Bayer checkerboard moire (std / mean < 0.015)
    let mut vals = Vec::new();
    for y in 16..48usize {
        for x in 16..48usize {
            vals.push(splatted.r[y * (w as usize) + x]);
        }
    }
    let mean = vals.iter().sum::<f32>() / (vals.len() as f32);
    let var = vals
        .iter()
        .map(|&v| (v - mean) * (v - mean))
        .sum::<f32>()
        / (vals.len() as f32);
    let rel_std = var.sqrt() / mean;
    eprintln!("Bayer splat flat midtone: mean={mean:.2}, rel_std={rel_std:.5}");
    assert!(
        rel_std < 0.015,
        "excessive Bayer spatial ripple on flat patch: rel_std={rel_std}"
    );

    // Verify clipped orb peak recovered well above sensor white (> 2.5x white)
    let center_idx = 80 * (w as usize) + 104;
    let peak = splatted.g[center_idx];
    eprintln!(
        "Bayer highlight recovery: white={white:.1}, recovered peak={peak:.1} ({:.2}x white)",
        peak / white
    );
    assert!(
        peak > 2.5 * white,
        "expected recovered peak > 2.5x white ({}), got {peak}",
        2.5 * white
    );
}

#[test]
fn optical_transport_creates_red_halation_ring() {
    let w = 240u32;
    let h = 240u32;
    let frame_mm = 1.2f32; // 5 um / px
    let n = (w as usize) * (h as usize);
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];

    // Bright white point source at center (120, 120)
    for y in 0..h {
        for x in 0..w {
            let idx = (y as usize) * (w as usize) + (x as usize);
            let dx = (x as f32) - 120.0;
            let dy = (y as f32) - 120.0;
            let r2 = dx * dx + dy * dy;
            let val = 5000.0 * (-r2 / 4.0).exp();
            r[idx] = val;
            g[idx] = val;
            b[idx] = val;
        }
    }

    let scene = RgbIrradianceField::new(w, h, frame_mm, frame_mm, r, g, b).expect("valid scene");
    let optics = OpticsProfile::default();
    let res = apply_optical_transport(&scene, &optics, 1.0);

    // Sample at critical radius (~233 um -> ~47 px away from center)
    let sin_c = 1.0 / optics.base_ior;
    let tan_c = sin_c / (1.0 - sin_c * sin_c).sqrt();
    let r_c_px = ((2.0 * optics.base_thickness_um * tan_c) / 5.0).round() as usize;
    let ring_idx = 120 * (w as usize) + (120 + r_c_px);

    let rr = res.irradiance.r[ring_idx];
    let gg = res.irradiance.g[ring_idx];
    let bb = res.irradiance.b[ring_idx];
    eprintln!(
        "Red halation ring at dx={r_c_px} px (~233 um): R={rr:.4}, G={gg:.4}, B={bb:.4}"
    );
    assert!(rr > 0.5, "expected noticeable halation intensity in red, got {rr}");
    assert!(
        rr > 4.0 * bb,
        "expected strong red-vs-blue halation ratio (>4x), got R={rr} vs B={bb}"
    );
}

#[test]
fn streamed_spectral_optics_matches_full_result() {
    let w = 96u32;
    let h = 64u32;
    let profile = FilmProfile::default_color().expect("default color");
    let scene = RgbIrradianceField::synthetic_color_chart(0.96, 0.64, w, h);
    let spec_in = SpectralIrradianceField::from_rgb(&scene);

    let full = apply_spectral_optical_transport(&spec_in, &profile.optics, &profile.spectral, 1.0);
    let full_proj = full.project_to_color_layers_depth_resolved(&profile.spectral);
    let streamed_rgb = apply_spectral_optical_transport_streamed_color(
        None,
        Some(&scene),
        &profile.optics,
        &profile.spectral,
        1.0,
    );
    let streamed_spec = apply_spectral_optical_transport_streamed_color(
        Some(&spec_in),
        None,
        &profile.optics,
        &profile.spectral,
        1.0,
    );

    let mut max_rel_rgb = 0.0f32;
    let mut max_rel_spec = 0.0f32;
    for i in 0..((w as usize) * (h as usize)) {
        for (a, b, c) in [
            (full_proj.r[i], streamed_rgb.r[i], streamed_spec.r[i]),
            (full_proj.g[i], streamed_rgb.g[i], streamed_spec.g[i]),
            (full_proj.b[i], streamed_rgb.b[i], streamed_spec.b[i]),
        ] {
            let denom = a.abs().max(1.0);
            max_rel_rgb = max_rel_rgb.max((a - b).abs() / denom);
            max_rel_spec = max_rel_spec.max((a - c).abs() / denom);
        }
    }
    eprintln!(
        "Streamed spectral optics max_rel_err: from_rgb={max_rel_rgb:.3e}, from_spec={max_rel_spec:.3e}"
    );
    assert!(max_rel_rgb < 1e-5, "from_rgb mismatch: {max_rel_rgb}");
    assert!(max_rel_spec < 1e-5, "from_spec mismatch: {max_rel_spec}");
}
