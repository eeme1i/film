use std::path::PathBuf;

use clap::{Parser, ValueEnum};

use crate::profile::{FilmFormat, FilmStock, ReadoutMode};
use crate::readout::MeterMode;
use crate::tiling::CropRect;

/// Execution backend for film crystal simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Backend {
    /// Apple Metal compute via wgpu.
    Gpu,
    /// Multi-core CPU reference via Rayon.
    Cpu,
}

/// Physically grounded discrete silver halide B&W film simulator.
#[derive(Debug, Parser)]
#[command(name = "film", version, about)]
pub struct Cli {
    /// Path(s) to input RAW/DNG (multiple paths for HDR bracket merge), PNG, TIFF, or linear EXR image.
    #[arg(long, num_args = 1.., conflicts_with_all = ["synthetic", "synthetic_bayer", "synthetic_bracket", "synthetic_spectral"])]
    pub input: Vec<PathBuf>,

    /// Render the built-in 14-stop synthetic diagnostic chart.
    #[arg(long, conflicts_with_all = ["synthetic_bayer", "synthetic_bracket", "synthetic_spectral"])]
    pub synthetic: bool,

    /// Render the built-in chart through a simulated clipped RGGB Bayer sensor + PSF splat.
    #[arg(long, conflicts_with_all = ["synthetic_bracket", "synthetic_spectral"])]
    pub synthetic_bayer: bool,

    /// Render the built-in chart through a simulated 3-exposure [-3, 0, +3] EV Bayer bracket.
    #[arg(long, conflicts_with = "synthetic_spectral")]
    pub synthetic_bracket: bool,

    /// Render the built-in 8-band spectral chart with narrowband LED/sodium swatches.
    #[arg(long)]
    pub synthetic_spectral: bool,

    /// Optional explicit EV offsets for each bracketed --input RAW file.
    #[arg(long, num_args = 1.., allow_hyphen_values = true)]
    pub bracket_ev: Option<Vec<f32>>,

    /// Output image path (.png, .tif, .tiff, or .exr).
    #[arg(long, alias = "out")]
    pub output: PathBuf,

    /// Optional TOML film stock profile (overrides --stock / --color / default).
    #[arg(long)]
    pub profile: Option<PathBuf>,

    /// Built-in calibrated film stock preset (`tri-x`, `hp5`, `portra400`, `gold200`, `cinestill800t`, `ektar100`, `natura1600`).
    #[arg(long, value_enum)]
    pub stock: Option<FilmStock>,

    /// Physical film gate format (`35mm`, `half-frame`, `super16`, `16mm`, `6x7`); scales grain and halation from true gate geometry.
    #[arg(long, value_enum)]
    pub format: Option<FilmFormat>,

    /// Center-crop the rendered frame to match the exact aspect ratio of `--format` (e.g., 1.37:1 for 16mm, 1.69:1 for Super 16).
    #[arg(long)]
    pub gate_crop: bool,

    /// Use the built-in 9-sublayer color negative profile (Portra 400 + DIR couplers + RA-4 paper).
    #[arg(long)]
    pub color: bool,

    /// Force 8-band (400–680 nm) spectral optical transport and yellow-filter projection.
    #[arg(long, conflicts_with = "no_spectral")]
    pub spectral: bool,

    /// Disable 8-band spectral transport and fall back to 3-band RGB transport.
    #[arg(long)]
    pub no_spectral: bool,

    /// Disable DIR coupler & developer exhaustion reaction-diffusion (A/B Mackie line toggle).
    #[arg(long)]
    pub no_dir: bool,

    /// Physical crop rectangle on the film plane in mm: x,y,w,h.
    #[arg(long)]
    pub crop: Option<CropRect>,

    /// Output scan resolution in pixels per millimeter (defaults to 150 for 35mm, 320 for 16mm, 300 for Super 16).
    #[arg(long)]
    pub px_per_mm: Option<f32>,

    /// Optional override for micron grid pitch (um per texel).
    #[arg(long)]
    pub texel_um: Option<f32>,

    /// Camera exposure adjustment in EV stops.
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pub exposure: f32,

    /// Optional override for print paper log10 exposure offset (or additive trim with --auto-print).
    #[arg(long, allow_hyphen_values = true)]
    pub print_exposure: Option<f32>,

    /// Automatically meter print exposure and RA-4 color-head filtration from the simulated negative.
    #[arg(long)]
    pub auto_print: bool,

    /// Spatial weighting mode for --auto-print metering.
    #[arg(long, value_enum, default_value_t = MeterMode::Center)]
    pub meter_mode: MeterMode,

    /// Target mid-gray print reflectance for --auto-print metering (default 0.18).
    #[arg(long, default_value_t = 0.18)]
    pub meter_target: f32,

    /// Maximum linear print reflectance for clear unexposed film base (`D_min`) under `--auto-print` (0.0 disables black anchoring).
    #[arg(long, default_value_t = 0.003)]
    pub black_floor: f32,

    /// Color-head balance strength in [0, 1] for --auto-print in color mode (1.0 = full neutralization).
    #[arg(long, default_value_t = 1.0)]
    pub color_head_strength: f32,

    /// Core tile width in micrometers (excluding PSF overlap margins).
    #[arg(long, default_value_t = 512.0)]
    pub tile_um: f32,

    /// Deterministic PRNG seed for procedural crystal generation.
    #[arg(long, default_value_t = 42)]
    pub seed: u32,

    /// Compute backend (`gpu` or `cpu`).
    #[arg(long, value_enum, default_value_t = Backend::Gpu)]
    pub backend: Backend,

    /// Disable Stage 2 macro-scale optical transport (turbidity + Fresnel halation).
    #[arg(long)]
    pub no_optics: bool,

    /// Multiplier on Fresnel halation strength (default 1.0).
    #[arg(long, default_value_t = 1.0)]
    pub halation_strength: f32,

    /// Physical shutter duration in seconds for reciprocity law failure (overrides RAW EXIF ExposureTime).
    #[arg(long)]
    pub shutter_s: Option<f32>,

    /// Disable silver halide reciprocity law failure even when RAW EXIF shutter time is present.
    #[arg(long)]
    pub no_reciprocity: bool,

    /// Disable dynamic C-41 colored-coupler orange-mask bleaching (A/B toggle).
    #[arg(long)]
    pub no_mask_bleach: bool,

    /// Enable Williams-Clapper reflective print paper internal multiple-reflection physics.
    #[arg(long)]
    pub williams_clapper: bool,

    /// Development push/pull stops (e.g. +2.0 for two-stop push, -1.0 for one-stop pull).
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pub push: f32,

    /// Optical negative readout spectral mode (`broadband`, `status-m`, `scanner-led`, `enlarger`).
    #[arg(long, value_enum)]
    pub readout: Option<ReadoutMode>,

    /// Convert RA-4 print dye densities through 8-band spectral reflectance and CIE XYZ (D65) into sRGB.
    #[arg(long)]
    pub spectral_paper: bool,

    /// Optional directory to dump intermediate linear EXR diagnostic stages.
    #[arg(long)]
    pub debug_dumps: Option<PathBuf>,

    /// Print per-stage CPU and per-pass GPU timing breakdowns (using wgpu timestamp queries when supported).
    #[arg(long)]
    pub profile_timing: bool,
}
