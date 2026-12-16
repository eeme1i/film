use film::engine::FilmTileEngine;
use film::engine::cpu::CpuTileEngine;
use film::engine::wgpu_engine::WgpuTileEngine;
use film::profile::FilmProfile;
use film::readout::{
    DebugDumpContext, apply_print_paper, apply_veiling_flare, write_debug_dumps,
    write_output_image,
};
use film::scene::IrradianceField;
use film::tiling::{CropRect, RenderConfig, plan_tiles, render_tiled};

fn make_gradient_spot_scene(w_mm: f32, h_mm: f32, width: u32, height: u32) -> IrradianceField {
    let mut data = Vec::with_capacity((width as usize) * (height as usize));
    for y in 0..height {
        let yn = (y as f32 + 0.5) / (height as f32);
        for x in 0..width {
            let xn = (x as f32 + 0.5) / (width as f32);
            let grad = (-1.0 + xn * 9.0).exp2(); // 0.5 .. 256
            let dx = xn - 0.65;
            let dy = yn - 0.50;
            let spot = 1500.0 * (-(dx * dx + dy * dy) / 0.015).exp();
            data.push(grad + spot);
        }
    }
    IrradianceField::new(width, height, w_mm, h_mm, data).expect("valid test scene")
}

#[test]
fn seamless_tile_boundary() {
    let profile = FilmProfile::default_bw().expect("default profile");
    let scene = make_gradient_spot_scene(1.0, 1.0, 256, 256);
    let crop = CropRect {
        x_mm: 0.1,
        y_mm: 0.1,
        w_mm: 0.256,
        h_mm: 0.128,
    };
    let px_per_mm = 250.0; // 4 um pixels: 64x32 px

    let mut cpu = CpuTileEngine::new();
    let single = render_tiled(
        &mut cpu,
        &scene,
        &profile,
        RenderConfig {
            crop,
            px_per_mm,
            tile_core_um: 512.0,
            exposure_scale: 1.0,
            seed: 42,
            verbose: false,
        },
    )
    .expect("single tile render");

    let split = render_tiled(
        &mut cpu,
        &scene,
        &profile,
        RenderConfig {
            crop,
            px_per_mm,
            tile_core_um: 128.0,
            exposure_scale: 1.0,
            seed: 42,
            verbose: false,
        },
    )
    .expect("split tile render");

    assert_eq!(single.width, split.width);
    assert_eq!(single.height, split.height);
    assert_eq!(single.tiles_rendered, 1);
    assert_eq!(split.tiles_rendered, 2);

    let mut max_diff = 0.0f32;
    for (a, b) in single
        .transmittance
        .iter()
        .zip(split.transmittance.iter())
    {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff < 1e-5,
        "tile boundary mismatch: max_diff={max_diff}"
    );
}

#[test]
fn cpu_gpu_parity() {
    let profile = FilmProfile::default_bw().expect("default profile");
    let scene = make_gradient_spot_scene(1.0, 1.0, 256, 256);
    let crop = CropRect {
        x_mm: 0.2,
        y_mm: 0.2,
        w_mm: 0.128,
        h_mm: 0.128,
    };
    let (_, _, tiles) = plan_tiles(crop, 250.0, 256.0, &profile, true).expect("plan tile");
    assert_eq!(tiles.len(), 1);
    let tile = &tiles[0];

    let mut cpu = CpuTileEngine::new();
    let mut gpu = WgpuTileEngine::new().expect("wgpu adapter/device");
    eprintln!("Parity test GPU adapter: {}", gpu.adapter_info());

    let cpu_res = cpu
        .simulate_tile(&scene, &profile, tile, 1.0, 77)
        .expect("cpu simulate");
    let gpu_res = gpu
        .simulate_tile(&scene, &profile, tile, 1.0, 77)
        .expect("gpu simulate");

    let cpu_od = cpu_res.micron_density.as_ref().expect("cpu micron density");
    let gpu_od = gpu_res.micron_density.as_ref().expect("gpu micron density");
    assert_eq!(cpu_od.len(), gpu_od.len());

    let mut od_max = 0.0f32;
    let mut od_sum = 0.0f64;
    for (a, b) in cpu_od.iter().zip(gpu_od.iter()) {
        let diff = (a - b).abs();
        od_max = od_max.max(diff);
        od_sum += diff as f64;
    }
    let od_mean = od_sum / (cpu_od.len() as f64);

    let mut t_max = 0.0f32;
    for (a, b) in cpu_res
        .readout_transmittance
        .iter()
        .zip(gpu_res.readout_transmittance.iter())
    {
        t_max = t_max.max((a - b).abs());
    }

    eprintln!(
        "CPU/GPU parity -> micron OD max={od_max:.6e}, mean={od_mean:.6e}; readout T max={t_max:.6e}"
    );
    assert!(od_max < 1e-3, "micron OD max abs error too high: {od_max}");
    assert!(
        od_mean < 1e-5,
        "micron OD mean abs error too high: {od_mean}"
    );
    assert!(
        t_max < 1e-4,
        "readout transmittance max abs error too high: {t_max}"
    );
}

#[test]
fn end_to_end_synthetic_smoke() {
    let profile = FilmProfile::default_bw().expect("default profile");
    let scene = IrradianceField::synthetic_chart(1.0, 1.0, 400, 400);
    let crop = CropRect {
        x_mm: 0.0,
        y_mm: 0.0,
        w_mm: 1.0,
        h_mm: 1.0,
    };

    let mut gpu = WgpuTileEngine::new().expect("wgpu adapter/device");
    let render = render_tiled(
        &mut gpu,
        &scene,
        &profile,
        RenderConfig {
            crop,
            px_per_mm: 100.0,
            tile_core_um: 512.0,
            exposure_scale: 1.0,
            seed: 42,
            verbose: false,
        },
    )
    .expect("smoke render");

    let flared = apply_veiling_flare(&render.transmittance, profile.scanner.veiling_flare);
    let print = apply_print_paper(&flared, &profile.paper, None);

    // Check monotonic negative response across the top ramp (y in 5..20):
    // Left (shadow, E~0.25) must have much higher negative transmittance than midtone, which exceeds highlight (E~4096).
    let mean_patch = |x0: u32, x1: u32, y0: u32, y1: u32, buf: &[f32]| -> f32 {
        let mut s = 0.0f64;
        let mut n = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                s += buf[(y * render.width + x) as usize] as f64;
                n += 1;
            }
        }
        (s / (n as f64)) as f32
    };

    let t_shadow = mean_patch(2, 12, 5, 20, &flared);
    let t_mid = mean_patch(45, 55, 5, 20, &flared);
    let t_high = mean_patch(88, 98, 5, 20, &flared);
    assert!(
        t_shadow > t_mid && t_mid > t_high,
        "expected monotonic negative transmittance drop: shadow={t_shadow}, mid={t_mid}, high={t_high}"
    );

    let p_shadow = mean_patch(2, 12, 5, 20, &print);
    let p_mid = mean_patch(45, 55, 5, 20, &print);
    let p_high = mean_patch(88, 98, 5, 20, &print);
    assert!(
        p_shadow < p_mid && p_mid < p_high,
        "expected monotonic print reflectance rise: shadow={p_shadow}, mid={p_mid}, high={p_high}"
    );

    let tmp_dir = std::env::temp_dir().join("film_smoke_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let out_png = tmp_dir.join("smoke.png");
    let debug_dir = tmp_dir.join("debug");
    write_debug_dumps(
        &debug_dir,
        &DebugDumpContext {
            scene: &scene,
            pre_transport_rgb: None,
            post_transport_rgb: None,
            halation_kernel: None,
            white_irradiance: profile.bayer.white_irradiance,
            crop,
            px_per_mm: 100.0,
            width: render.width,
            height: render.height,
            exposure_scale: 1.0,
            flared_transmittance: &flared,
            linear_print: &print,
        },
    )
    .expect("write debug dumps");
    write_output_image(&out_png, render.width, render.height, &print).expect("write png");

    assert!(out_png.exists());
    assert!(debug_dir.join("01_irradiance.exr").exists());
    assert!(debug_dir.join("03_negative_transmittance.exr").exists());
    assert!(debug_dir.join("03_negative_density.exr").exists());
    assert!(debug_dir.join("04_print_linear.exr").exists());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
