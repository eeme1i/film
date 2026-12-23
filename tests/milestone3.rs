use film::engine::FilmTileEngine;
use film::engine::cpu::CpuTileEngine;
use film::engine::wgpu_engine::WgpuTileEngine;
use film::profile::{BayerProfile, FilmProfile};
use film::raw_bayer::{
    recover_clipped_highlights, simulate_bayer_mosaic, splat_bayer_direct,
    splat_bayer_to_irradiance,
};
use film::scene::{IrradianceField, RgbIrradianceField};
use film::tiling::{CropRect, RenderConfig, render_tiled};

#[test]
fn separable_bayer_splat_matches_direct() {
    let w = 96u32;
    let h = 80u32;
    let white = 128.0f32;
    let n = (w as usize) * (h as usize);
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];

    for y in 0..h {
        for x in 0..w {
            let idx = (y as usize) * (w as usize) + (x as usize);
            let xn = (x as f32) / (w as f32);
            let yn = (y as f32) / (h as f32);
            let dx = (x as f32) - 62.0;
            let dy = (y as f32) - 44.0;
            let orb = (6.0 * white) * (-(dx * dx + dy * dy) / 140.0).exp();
            r[idx] = white * (0.15 + 0.9 * xn) + orb;
            g[idx] = white * (0.10 + 0.7 * yn) + orb * 0.9;
            b[idx] = white * (0.20 + 0.5 * xn * yn) + orb * 0.75;
        }
    }

    let scene = RgbIrradianceField::new(w, h, 0.96, 0.80, r, g, b).expect("valid scene");
    let cfg = BayerProfile::default();
    let mut mosaic = simulate_bayer_mosaic(&scene, white, cfg.clip_threshold, 19);
    recover_clipped_highlights(&mut mosaic, &cfg);

    let sep = splat_bayer_to_irradiance(&mosaic, &cfg).expect("separable splat");
    let dir = splat_bayer_direct(&mosaic, &cfg).expect("direct splat");

    let mut max_err = 0.0f32;
    let mut max_val = 1.0f32;
    for i in 0..n {
        max_val = max_val.max(dir.r[i]).max(dir.g[i]).max(dir.b[i]);
        max_err = max_err
            .max((sep.r[i] - dir.r[i]).abs())
            .max((sep.g[i] - dir.g[i]).abs())
            .max((sep.b[i] - dir.b[i]).abs());
    }
    let rel_err = max_err / max_val;
    eprintln!(
        "Separable vs direct 2x2 Bayer splat max_abs_err={max_err:.6e}, rel_err={rel_err:.6e}"
    );
    assert!(
        max_err < 1e-3 && rel_err < 1e-5,
        "separable Bayer splat mismatch against direct: abs={max_err}, rel={rel_err}"
    );
}

#[test]
fn pipelined_gpu_matches_cpu_multi_tile() {
    let profile = FilmProfile::default_bw().expect("default profile");
    let w = 256u32;
    let h = 256u32;
    let mut data = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let yn = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let xn = (x as f32 + 0.5) / (w as f32);
            let grad = (-1.0 + xn * 9.0).exp2();
            let dx = xn - 0.5;
            let dy = yn - 0.5;
            let spot = 1400.0 * (-(dx * dx + dy * dy) / 0.02).exp();
            data.push(grad + spot);
        }
    }
    let scene = IrradianceField::new(w, h, 1.0, 1.0, data).expect("valid scene");
    let crop = CropRect {
        x_mm: 0.1,
        y_mm: 0.1,
        w_mm: 0.256,
        h_mm: 0.256,
    };

    let cfg = RenderConfig {
        crop,
        px_per_mm: 250.0,
        tile_core_um: 128.0, // 2x2 = 4 tiles -> exercises 2-deep double-buffering + drain
        exposure_scale: 1.0,
        seed: 101,
        verbose: false,
    };

    let mut cpu = CpuTileEngine::new();
    let cpu_out = render_tiled(&mut cpu, &scene, &profile, cfg).expect("cpu render");

    let mut gpu = WgpuTileEngine::new().expect("wgpu adapter/device");
    let gpu_out = render_tiled(&mut gpu, &scene, &profile, cfg).expect("gpu render");

    assert_eq!(cpu_out.tiles_rendered, 4);
    assert_eq!(gpu_out.tiles_rendered, 4);
    assert_eq!(cpu_out.transmittance.len(), gpu_out.transmittance.len());

    let mut max_err = 0.0f32;
    for (a, b) in cpu_out
        .transmittance
        .iter()
        .zip(gpu_out.transmittance.iter())
    {
        max_err = max_err.max((a - b).abs());
    }

    let gpu_mb = (gpu_out.peak_gpu_bytes as f64) / (1024.0 * 1024.0);
    eprintln!(
        "Pipelined 4-tile GPU/CPU parity: readout max_err={max_err:.6e}, peak_gpu={gpu_mb:.2} MB"
    );
    assert!(
        max_err < 1e-4,
        "pipelined GPU/CPU multi-tile mismatch: {max_err}"
    );
    assert!(
        gpu_out.peak_gpu_bytes > 0 && gpu_out.peak_gpu_bytes < 100 * 1024 * 1024,
        "peak GPU memory out of bounds: {} bytes",
        gpu_out.peak_gpu_bytes
    );
}

#[test]
fn profile_timing_collects_host_and_gpu_telemetry() {
    let profile = FilmProfile::default_bw().expect("default profile");
    let scene = IrradianceField::synthetic_chart(1.0, 1.0, 128, 128);
    let crop = CropRect {
        x_mm: 0.1,
        y_mm: 0.1,
        w_mm: 0.128,
        h_mm: 0.128,
    };
    let cfg = RenderConfig {
        crop,
        px_per_mm: 250.0,
        tile_core_um: 128.0,
        exposure_scale: 1.0,
        seed: 7,
        verbose: false,
    };

    let mut gpu = WgpuTileEngine::new().expect("wgpu adapter/device");
    assert!(gpu.timing_summary().is_none());

    gpu.set_profile_timing(true);
    let out = render_tiled(&mut gpu, &scene, &profile, cfg).expect("profiled render");
    let timing = out.timing.expect("timing summary present when enabled");
    assert_eq!(timing.tiles, 1);
    assert!(timing.memory.is_some());
    if timing.gpu_timestamps_supported {
        assert!(!timing.gpu_passes.is_empty());
        let total_gpu_ms: f64 = timing.gpu_passes.iter().map(|p| p.gpu_ms).sum();
        assert!(
            total_gpu_ms > 0.0,
            "expected positive GPU pass time, got {total_gpu_ms}"
        );
    }
}
