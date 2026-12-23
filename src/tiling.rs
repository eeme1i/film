use std::str::FromStr;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::engine::color::ColorFilmTileEngine;
use crate::engine::{EngineTimingSummary, FilmTileEngine, TileSpec};
use crate::profile::FilmProfile;
use crate::scene::{IrradianceField, RgbIrradianceField};

/// Physical crop rectangle on the film plane in millimeters.
#[derive(Debug, Clone, Copy)]
pub struct CropRect {
    pub x_mm: f32,
    pub y_mm: f32,
    pub w_mm: f32,
    pub h_mm: f32,
}

impl FromStr for CropRect {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let parts: Vec<&str> = s.split(',').collect();
        if parts.len() != 4 {
            bail!("expected --crop as x,y,w,h in mm (got '{s}')");
        }
        let x_mm: f32 = parts[0].trim().parse().context("invalid crop x")?;
        let y_mm: f32 = parts[1].trim().parse().context("invalid crop y")?;
        let w_mm: f32 = parts[2].trim().parse().context("invalid crop w")?;
        let h_mm: f32 = parts[3].trim().parse().context("invalid crop h")?;
        if x_mm < 0.0 || y_mm < 0.0 || !(w_mm > 0.0 && h_mm > 0.0) {
            bail!("crop requires x,y >= 0 and w,h > 0");
        }
        Ok(Self {
            x_mm,
            y_mm,
            w_mm,
            h_mm,
        })
    }
}

/// Result of running the tiled film simulation across the requested crop.
#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub width: u32,
    pub height: u32,
    pub transmittance: Vec<f32>,
    pub total_crystals: u64,
    pub tiles_rendered: usize,
    pub peak_gpu_bytes: usize,
    pub elapsed: Duration,
    pub timing: Option<EngineTimingSummary>,
}

/// Partitions a cropped region of the film plane into seamless overlapping tiles.
pub fn plan_tiles(
    crop: CropRect,
    px_per_mm: f32,
    tile_core_um: f32,
    profile: &FilmProfile,
    return_micron_density: bool,
) -> Result<(u32, u32, Vec<TileSpec>)> {
    if !px_per_mm.is_finite() || px_per_mm <= 0.0 {
        bail!("px_per_mm must be positive");
    }
    if !tile_core_um.is_finite() || tile_core_um <= 0.0 {
        bail!("tile_um must be positive");
    }

    let out_w_total = (crop.w_mm * px_per_mm).round().max(1.0) as u32;
    let out_h_total = (crop.h_mm * px_per_mm).round().max(1.0) as u32;
    let out_pixel_um = 1000.0 / px_per_mm;
    let texel_um = profile.texel_um;

    let crop_x_um = crop.x_mm * 1000.0;
    let crop_y_um = crop.y_mm * 1000.0;

    let tile_px = (tile_core_um / out_pixel_um).round().max(1.0) as u32;
    let max_shield_cell = profile
        .sublayers
        .iter()
        .filter(|s| s.unexposed_shielding_od > 0.0)
        .map(|s| s.cell_size_um)
        .fold(0.0f32, f32::max);
    let max_dye_sigma = if profile.mode == crate::profile::FilmMode::ColorNegative {
        profile
            .chemistry
            .dye_diffusion_sigma_um
            .into_iter()
            .fold(0.0f32, f32::max)
    } else {
        0.0
    };
    let dye_margin_um = if max_dye_sigma > 0.0 {
        (3.0 * max_dye_sigma).ceil()
    } else {
        0.0
    };
    let psf_margin_um = (3.5 * profile.scanner.psf_sigma_um).ceil()
        + max_shield_cell.ceil()
        + dye_margin_um
        + 2.0 * texel_um;

    let mut tiles = Vec::new();
    let mut y0 = 0u32;
    while y0 < out_h_total {
        let th = tile_px.min(out_h_total - y0);
        let mut x0 = 0u32;
        while x0 < out_w_total {
            let tw = tile_px.min(out_w_total - x0);

            let out_origin_x_um = crop_x_um + (x0 as f32) * out_pixel_um;
            let out_origin_y_um = crop_y_um + (y0 as f32) * out_pixel_um;
            let out_end_x_um = out_origin_x_um + (tw as f32) * out_pixel_um;
            let out_end_y_um = out_origin_y_um + (th as f32) * out_pixel_um;

            let grid_ix0 = ((out_origin_x_um - psf_margin_um) / texel_um).floor() as i32;
            let grid_iy0 = ((out_origin_y_um - psf_margin_um) / texel_um).floor() as i32;
            let grid_ix1 = ((out_end_x_um + psf_margin_um) / texel_um).ceil() as i32;
            let grid_iy1 = ((out_end_y_um + psf_margin_um) / texel_um).ceil() as i32;

            let grid_origin_x_um = (grid_ix0 as f32) * texel_um;
            let grid_origin_y_um = (grid_iy0 as f32) * texel_um;
            let grid_w = (grid_ix1 - grid_ix0).max(1) as u32;
            let grid_h = (grid_iy1 - grid_iy0).max(1) as u32;

            tiles.push(TileSpec {
                out_x0: x0,
                out_y0: y0,
                out_w: tw,
                out_h: th,
                out_origin_x_um,
                out_origin_y_um,
                out_pixel_um,
                grid_origin_x_um,
                grid_origin_y_um,
                texel_um,
                grid_w,
                grid_h,
                return_micron_density,
            });

            x0 += tw;
        }
        y0 += th;
    }

    Ok((out_w_total, out_h_total, tiles))
}

/// Parameters controlling a tiled render pass.
#[derive(Debug, Clone, Copy)]
pub struct RenderConfig {
    pub crop: CropRect,
    pub px_per_mm: f32,
    pub tile_core_um: f32,
    pub exposure_scale: f32,
    pub seed: u32,
    pub verbose: bool,
}

/// Streams all planned tiles through `engine` and stitches the output transmittance image.
pub fn render_tiled(
    engine: &mut dyn FilmTileEngine,
    scene: &IrradianceField,
    profile: &FilmProfile,
    cfg: RenderConfig,
) -> Result<RenderOutput> {
    let start = Instant::now();
    let (out_w, out_h, tiles) =
        plan_tiles(cfg.crop, cfg.px_per_mm, cfg.tile_core_um, profile, false)?;
    let mut transmittance = vec![0.0f32; (out_w as usize) * (out_h as usize)];
    let mut total_crystals = 0u64;
    let n_tiles = tiles.len();

    if cfg.verbose {
        eprintln!(
            "Rendering {}x{} px ({:.2}x{:.2} mm @ {:.1} px/mm) across {} tiles using [{}]",
            out_w,
            out_h,
            cfg.crop.w_mm,
            cfg.crop.h_mm,
            cfg.px_per_mm,
            n_tiles,
            engine.name()
        );
    }

    let mut completed = 0usize;
    let mut stitch_ms = 0.0f64;
    let progress_step = if n_tiles > 256 { 128 } else if n_tiles > 64 { 32 } else { 16 };

    engine.simulate_tiles(
        scene,
        profile,
        &tiles,
        cfg.exposure_scale,
        cfg.seed,
        &mut |_idx, tile, res| {
            let t_stitch = Instant::now();
            total_crystals += res.estimated_crystals;

            for ly in 0..tile.out_h {
                let dst_row =
                    ((tile.out_y0 + ly) as usize) * (out_w as usize) + (tile.out_x0 as usize);
                let src_row = (ly as usize) * (tile.out_w as usize);
                transmittance[dst_row..dst_row + (tile.out_w as usize)].copy_from_slice(
                    &res.readout_transmittance[src_row..src_row + (tile.out_w as usize)],
                );
            }
            stitch_ms += t_stitch.elapsed().as_secs_f64() * 1000.0;

            completed += 1;
            if cfg.verbose && (completed.is_multiple_of(progress_step) || completed == n_tiles) {
                eprintln!("  tile {completed}/{n_tiles}");
            }
        },
    )?;

    let mut timing = engine.timing_summary();
    if let Some(ref mut t) = timing {
        t.host_stitch_ms = stitch_ms;
    }

    Ok(RenderOutput {
        width: out_w,
        height: out_h,
        transmittance,
        total_crystals,
        tiles_rendered: n_tiles,
        peak_gpu_bytes: engine.peak_gpu_memory_bytes(),
        elapsed: start.elapsed(),
        timing,
    })
}

/// Result of running the tiled 9-sublayer color negative simulation across the requested crop.
#[derive(Debug, Clone)]
pub struct ColorRenderOutput {
    pub width: u32,
    pub height: u32,
    pub transmittance: Vec<[f32; 3]>,
    pub total_crystals: u64,
    pub tiles_rendered: usize,
    pub peak_gpu_bytes: usize,
    pub elapsed: Duration,
    pub timing: Option<EngineTimingSummary>,
}

/// Streams all planned tiles through `engine` and stitches the RGB transmittance image.
pub fn render_tiled_color(
    engine: &mut dyn ColorFilmTileEngine,
    scene: &RgbIrradianceField,
    profile: &FilmProfile,
    cfg: RenderConfig,
) -> Result<ColorRenderOutput> {
    let start = Instant::now();
    let (out_w, out_h, tiles) =
        plan_tiles(cfg.crop, cfg.px_per_mm, cfg.tile_core_um, profile, false)?;
    let mut transmittance = vec![[0.0f32; 3]; (out_w as usize) * (out_h as usize)];
    let mut total_crystals = 0u64;
    let n_tiles = tiles.len();

    if cfg.verbose {
        eprintln!(
            "Rendering {}x{} px ({:.2}x{:.2} mm @ {:.1} px/mm) across {} tiles using [{}]",
            out_w,
            out_h,
            cfg.crop.w_mm,
            cfg.crop.h_mm,
            cfg.px_per_mm,
            n_tiles,
            engine.name()
        );
    }

    let mut completed = 0usize;
    let mut stitch_ms = 0.0f64;
    let progress_step = if n_tiles > 256 { 128 } else if n_tiles > 64 { 32 } else { 16 };

    engine.simulate_tiles(
        scene,
        profile,
        &tiles,
        cfg.exposure_scale,
        cfg.seed,
        &mut |_idx, tile, res| {
            let t_stitch = Instant::now();
            total_crystals += res.estimated_crystals;

            for ly in 0..tile.out_h {
                let dst_row =
                    ((tile.out_y0 + ly) as usize) * (out_w as usize) + (tile.out_x0 as usize);
                let src_row = (ly as usize) * (tile.out_w as usize);
                transmittance[dst_row..dst_row + (tile.out_w as usize)].copy_from_slice(
                    &res.readout_transmittance[src_row..src_row + (tile.out_w as usize)],
                );
            }
            stitch_ms += t_stitch.elapsed().as_secs_f64() * 1000.0;

            completed += 1;
            if cfg.verbose && (completed.is_multiple_of(progress_step) || completed == n_tiles) {
                eprintln!("  tile {completed}/{n_tiles}");
            }
        },
    )?;

    let mut timing = engine.timing_summary();
    if let Some(ref mut t) = timing {
        t.host_stitch_ms = stitch_ms;
    }

    Ok(ColorRenderOutput {
        width: out_w,
        height: out_h,
        transmittance,
        total_crystals,
        tiles_rendered: n_tiles,
        peak_gpu_bytes: engine.peak_gpu_memory_bytes(),
        elapsed: start.elapsed(),
        timing,
    })
}
