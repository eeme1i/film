use std::path::Path;

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

/// Default embedded Tri-X style 3-sublayer B&W film profile.
const DEFAULT_BW_TOML: &str = include_str!("../profiles/tri_x_bw.toml");

/// Embedded Ilford HP5 Plus 400 B&W profile.
const HP5_BW_TOML: &str = include_str!("../profiles/ilford_hp5.toml");

/// Default embedded Portra 400 style 9-sublayer color negative profile.
const DEFAULT_COLOR_TOML: &str = include_str!("../profiles/portra_400_color.toml");

/// Embedded Kodak Gold 200 warm C-41 consumer color negative profile.
const GOLD_200_TOML: &str = include_str!("../profiles/kodak_gold_200.toml");

/// Embedded CineStill 800T remjet-free tungsten color negative profile.
const CINESTILL_800T_TOML: &str = include_str!("../profiles/cinestill_800t.toml");

/// Embedded Kodak Ektar 100 fine-grain saturated color negative profile.
const EKTAR_100_TOML: &str = include_str!("../profiles/kodak_ektar_100.toml");

/// Embedded Fuji Natura 1600 high-speed 4th-color-layer C-41 color negative profile.
const NATURA_1600_TOML: &str = include_str!("../profiles/fuji_natura_1600.toml");

/// Built-in film stock presets calibrated from sensitometric & spectral data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FilmStock {
    TriX,
    Hp5,
    Portra400,
    Gold200,
    Cinestill800t,
    Ektar100,
    Natura1600,
}

/// Physical film gate format controlling frame dimensions (and thus grain & halation scale).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FilmFormat {
    /// Standard 35mm full frame (36.0 x 24.0 mm).
    #[value(name = "35mm")]
    Mm35,
    /// 35mm half frame (24.0 x 18.0 mm).
    #[value(name = "half-frame", alias = "half35")]
    HalfFrame,
    /// Super 16mm motion-picture gate (12.52 x 7.41 mm).
    #[value(name = "super16", alias = "s16")]
    Super16,
    /// Standard 16mm Academy gate (10.26 x 7.49 mm).
    #[value(name = "16mm", alias = "std16")]
    Mm16,
    /// Medium-format 6x7 roll film (70.0 x 56.0 mm).
    #[value(name = "6x7", alias = "120")]
    Medium6x7,
}

impl FilmFormat {
    /// Physical film gate dimensions `(width_mm, height_mm)`.
    pub fn gate_mm(self) -> (f32, f32) {
        match self {
            Self::Mm35 => (36.0, 24.0),
            Self::HalfFrame => (24.0, 18.0),
            Self::Super16 => (12.52, 7.41),
            Self::Mm16 => (10.26, 7.49),
            Self::Medium6x7 => (70.0, 56.0),
        }
    }

    /// Recommended default scan resolution in pixels per millimeter for this gate.
    pub fn default_px_per_mm(self) -> f32 {
        match self {
            Self::Mm35 => 150.0,
            Self::HalfFrame => 200.0,
            Self::Super16 => 300.0,
            Self::Mm16 => 320.0,
            Self::Medium6x7 => 80.0,
        }
    }

    /// Human-readable format name.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Mm35 => "35mm Full Frame",
            Self::HalfFrame => "35mm Half Frame",
            Self::Super16 => "Super 16mm",
            Self::Mm16 => "Standard 16mm",
            Self::Medium6x7 => "6x7 Medium Format",
        }
    }

    /// Applies physical gate dimensions and high-NA telecine scanner PSF cap to `profile`.
    pub fn apply_to_profile(self, profile: &mut FilmProfile) {
        let (w_mm, h_mm) = self.gate_mm();
        profile.frame_width_mm = w_mm;
        profile.frame_height_mm = h_mm;
        let psf_cap = match self {
            Self::HalfFrame => Some(2.6),
            Self::Super16 | Self::Mm16 => Some(1.50),
            Self::Mm35 | Self::Medium6x7 => None,
        };
        if let Some(cap) = psf_cap {
            profile.scanner.psf_sigma_um = profile.scanner.psf_sigma_um.min(cap);
        }
    }
}

/// Emulsion simulation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilmMode {
    #[default]
    Bw,
    ColorNegative,
}

/// Optical readout spectral weighting mode for scanner/densitometer/enlarger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum ReadoutMode {
    /// Legacy 3-band effective dye optical density readout.
    #[default]
    Broadband,
    /// Status M analytical color negative densitometry (8-band 400–680 nm).
    StatusM,
    /// Narrowband RGB scanner LEDs (Frontier / Noritsu style 8-band readout).
    ScannerLed,
    /// Tungsten halogen darkroom enlarger filtration (8-band readout).
    Enlarger,
}

impl ReadoutMode {
    /// Numeric enum tag matching `ColorTileUniforms.readout_mode`.
    #[inline]
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Broadband => 0,
            Self::StatusM => 1,
            Self::ScannerLed => 2,
            Self::Enlarger => 3,
        }
    }
}

/// Virtual enlarger/scanner optical readout configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScannerProfile {
    /// Gaussian scanner/enlarger lens PSF standard deviation in micrometers.
    pub psf_sigma_um: f32,
    /// Wide-angle veiling flare fraction in [0, 1).
    pub veiling_flare: f32,
    /// Callier Q-factor scaling silver scatter contrast above `base_d_min`.
    pub callier_q: f32,
    /// High-density multiple-scattering Callier saturation coefficient (>= 0.0).
    #[serde(default)]
    pub callier_saturation: f32,
    /// Heavy-tailed optical veiling flare radius in millimeters (0.0 = uniform DC flare).
    #[serde(default)]
    pub flare_sigma_mm: f32,
    /// Optical readout illuminant/filter mode (broadband vs 8-band spectral).
    #[serde(default)]
    pub readout_mode: ReadoutMode,
}

fn default_paper_base_reflectance() -> f32 {
    0.94
}

fn default_gelatin_ior() -> f32 {
    1.53
}

/// Photographic print paper sensitometric curve parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PaperProfile {
    /// Paper base white density.
    pub d_min: f32,
    /// Paper maximum black density.
    pub d_max: f32,
    /// Logistic contrast slope (gamma).
    pub gamma: f32,
    /// Print exposure offset in log10 units.
    pub exposure_offset: f32,
    /// Mid-point log10 exposure for the logistic curve.
    pub h_mid: f32,
    /// Optional per-channel RA-4 color paper gamma `[R, G, B]`.
    #[serde(default)]
    pub gamma_rgb: Option<[f32; 3]>,
    /// Optional per-channel RA-4 color paper exposure offset `[R, G, B]`.
    #[serde(default)]
    pub exposure_offset_rgb: Option<[f32; 3]>,
    /// Optional tabulated log10 exposure knots for PCHIP paper H&D curves.
    #[serde(default)]
    pub hd_log_h: Option<Vec<f32>>,
    /// Optional tabulated monochrome paper density knots matching `hd_log_h`.
    #[serde(default)]
    pub hd_density: Option<Vec<f32>>,
    /// Optional tabulated `[R, G, B]` paper density knots matching `hd_log_h`.
    #[serde(default)]
    pub hd_density_rgb: Option<[Vec<f32>; 3]>,
    /// Enable Williams-Clapper internal multiple-reflection gelatin/baryta paper physics.
    #[serde(default)]
    pub williams_clapper: bool,
    /// Diffuse reflectance of the baryta/RC paper support under the gelatin layer.
    #[serde(default = "default_paper_base_reflectance")]
    pub paper_base_reflectance: f32,
    /// Refractive index of the paper gelatin emulsion layer.
    #[serde(default = "default_gelatin_ior")]
    pub gelatin_ior: f32,
    /// Convert RA-4 C/M/Y print dye densities through 8-band spectral reflectance + CIE XYZ (D65) into sRGB.
    #[serde(default)]
    pub spectral_colorimetry: bool,
}

fn default_upward_halation_atten() -> [f32; 3] {
    [1.0, 0.52, 0.12]
}

/// 8-band (400–680 nm) spectral transport and emulsion sensitivity curves.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SpectralProfile {
    /// Whether Stage 2 & projection use full 8-band wavelength transport.
    pub enabled: bool,
    /// Cauchy glass/base dispersion coefficient B in nm^2 (`n(lambda) = n_550 + B*(1/lambda^2 - 1/550^2)`).
    pub base_cauchy_b_nm2: f32,
    /// Base absorption coefficient (mm^-1) across `[400, 440, 480, 520, 560, 600, 640, 680] nm`.
    pub base_absorption_8: [f32; 8],
    /// Relative Fresnel halation reflection weight across the 8 wavelength bands.
    pub halation_strength_8: [f32; 8],
    /// Intra-emulsion Mie turbidity exponential scale (um) across the 8 bands.
    pub turbidity_sigma_8: [f32; 8],
    /// Scattered turbidity fraction across the 8 bands.
    pub turbidity_weight_8: [f32; 8],
    /// Explicit yellow-filter optical density across the 8 bands.
    pub yellow_filter_od_8: [f32; 8],
    /// Pre-yellow-filter red-layer (cyan dye) spectral sensitivity across the 8 bands.
    pub sens_r_8: [f32; 8],
    /// Pre-yellow-filter green-layer (magenta dye) spectral sensitivity across the 8 bands.
    pub sens_g_8: [f32; 8],
    /// Top blue-layer (yellow dye) spectral sensitivity across the 8 bands.
    pub sens_b_8: [f32; 8],
    /// B&W panchromatic spectral sensitivity across the 8 bands.
    pub panchromatic_sens_8: [f32; 8],
    /// Upward base-reflected halation survival factor for `[Red (bottom), Green (mid), Blue (top)]`.
    #[serde(default = "default_upward_halation_atten")]
    pub upward_halation_atten_rgb: [f32; 3],
}

impl Default for SpectralProfile {
    fn default() -> Self {
        Self {
            enabled: false,
            base_cauchy_b_nm2: 5500.0,
            base_absorption_8: [2.4, 2.0, 1.7, 1.5, 1.35, 1.15, 0.95, 0.85],
            halation_strength_8: [0.004, 0.008, 0.015, 0.032, 0.085, 0.18, 0.28, 0.34],
            turbidity_sigma_8: [5.0, 6.0, 8.5, 11.0, 13.5, 16.0, 18.0, 19.5],
            turbidity_weight_8: [0.07, 0.08, 0.11, 0.14, 0.16, 0.18, 0.20, 0.21],
            yellow_filter_od_8: [2.20, 2.00, 1.10, 0.14, 0.04, 0.015, 0.01, 0.01],
            sens_r_8: [0.15, 0.25, 0.15, 0.03, 0.10, 0.33, 0.465, 0.10],
            sens_g_8: [0.14, 0.24, 0.18, 0.61, 0.545, 0.04, 0.005, 0.00],
            sens_b_8: [0.24, 0.46, 0.26, 0.04, 0.00, 0.00, 0.00, 0.00],
            panchromatic_sens_8: [0.11, 0.17, 0.17, 0.16, 0.16, 0.13, 0.08, 0.02],
            upward_halation_atten_rgb: default_upward_halation_atten(),
        }
    }
}

/// Raw Bayer ingestion, highlight flux recovery, and optical PSF splatting parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BayerProfile {
    /// Core Gaussian PSF sigma (Airy disk) in sensor pixels.
    pub lens_psf_core_px: f32,
    /// Aberration wing Gaussian PSF sigma in sensor pixels.
    pub lens_psf_wing_px: f32,
    /// Fraction of PSF energy in the spherical-aberration wing.
    pub lens_psf_wing_weight: f32,
    /// Normalized sensor value above which a raw well is considered clipped.
    pub clip_threshold: f32,
    /// Maximum stops above full-well capacity to extrapolate clipped highlight cores.
    pub max_recovery_stops: f32,
    /// Diffuse white irradiance scale (photons / um^2) mapped from normalized 1.0.
    pub white_irradiance: f32,
}

impl Default for BayerProfile {
    fn default() -> Self {
        Self {
            lens_psf_core_px: 0.85,
            lens_psf_wing_px: 1.70,
            lens_psf_wing_weight: 0.15,
            clip_threshold: 0.985,
            max_recovery_stops: 5.0,
            white_irradiance: 128.0,
        }
    }
}

fn default_base_bounces() -> u32 {
    3
}

fn default_emulsion_return_reflectance() -> f32 {
    0.22
}

/// Macro-scale full-frame optical transport (intra-emulsion turbidity + Fresnel halation).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OpticsProfile {
    /// Whether Stage 2 macro-scale optical transport is enabled.
    pub enabled: bool,
    /// Intra-emulsion Mie turbidity exponential scale (um) per [R, G, B].
    pub turbidity_sigma_um: [f32; 3],
    /// Scattered turbidity fraction per [R, G, B].
    pub turbidity_weight: [f32; 3],
    /// Film base thickness in micrometers (triacetate/polyester ~120-135 um).
    pub base_thickness_um: f32,
    /// Film base refractive index (triacetate/PET ~1.50 -> critical angle ~41.8 deg).
    pub base_ior: f32,
    /// Round-trip base attenuation coefficient in mm^-1.
    pub base_absorption_per_mm: f32,
    /// Emulsion scatter blur (um) smoothing the Fresnel TIR annular rim.
    pub emulsion_scatter_um: f32,
    /// Relative Fresnel halation reflection weight per [R, G, B].
    pub halation_strength_rgb: [f32; 3],
    /// Maximum optical transport kernel radius in millimeters.
    pub max_kernel_radius_mm: f32,
    /// Panchromatic emulsion spectral sensitivity weights for [R, G, B].
    pub spectral_weights_rgb: [f32; 3],
    /// Number of internal base waveguide bounces traced (`1..=8`).
    #[serde(default = "default_base_bounces")]
    pub base_bounces: u32,
    /// Effective reflectance of emulsion/gelatin interface returning light into the base.
    #[serde(default = "default_emulsion_return_reflectance")]
    pub emulsion_return_reflectance: f32,
    /// Diffuse reflectance of the camera pressure plate behind the film base (`0.0..=0.5`).
    #[serde(default)]
    pub pressure_plate_reflectance: f32,
}

impl Default for OpticsProfile {
    fn default() -> Self {
        Self {
            enabled: true,
            turbidity_sigma_um: [18.0, 11.0, 6.0],
            turbidity_weight: [0.22, 0.16, 0.10],
            base_thickness_um: 130.0,
            base_ior: 1.50,
            base_absorption_per_mm: 1.6,
            emulsion_scatter_um: 16.0,
            halation_strength_rgb: [0.24, 0.045, 0.008],
            max_kernel_radius_mm: 1.2,
            spectral_weights_rgb: [0.35, 0.45, 0.20],
            base_bounces: default_base_bounces(),
            emulsion_return_reflectance: default_emulsion_return_reflectance(),
            pressure_plate_reflectance: 0.0,
        }
    }
}

/// Kron-Halm silver halide reciprocity law failure (LIRF / HIRF) and solarization parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ReciprocityProfile {
    /// Whether reciprocity failure is active when a shutter duration is supplied.
    pub enabled: bool,
    /// Physical shutter duration in seconds (`None` = ideal reciprocity).
    pub exposure_time_s: Option<f32>,
    /// Optimal actinic flux `(photons / um^2 / s)` at peak quantum efficiency.
    pub optimal_flux: f32,
    /// Low-intensity reciprocity failure exponent (LIRF).
    pub lirf_exponent: f32,
    /// High-intensity reciprocity failure exponent (HIRF).
    pub hirf_exponent: f32,
    /// Optional per-layer `[R, G, B]` LIRF exponents for color negative crossover.
    pub lirf_exponent_rgb: Option<[f32; 3]>,
    /// Optional per-layer `[R, G, B]` HIRF exponents for color negative crossover.
    pub hirf_exponent_rgb: Option<[f32; 3]>,
    /// Absorbed photon count `lambda` above which extreme-overexposure solarization begins (`0.0` = disabled).
    pub solarization_threshold: f32,
    /// Solarization reversal steepness (`0.0` = disabled).
    pub solarization_strength: f32,
}

impl Default for ReciprocityProfile {
    fn default() -> Self {
        Self {
            enabled: true,
            exposure_time_s: None,
            optimal_flux: 2000.0,
            lirf_exponent: 0.22,
            hirf_exponent: 0.08,
            lirf_exponent_rgb: None,
            hirf_exponent_rgb: None,
            solarization_threshold: 0.0,
            solarization_strength: 0.0,
        }
    }
}

/// Dynamic C-41 colored-coupler (orange mask) bleaching parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MaskProfile {
    /// Whether colored-coupler mask densities bleach proportionally as C/M dyes form.
    pub enabled: bool,
    /// Unexposed cyan-coupler yellow/magenta mask optical density in green channel.
    pub cyan_mask_g: f32,
    /// Unexposed cyan-coupler mask optical density in blue channel.
    pub cyan_mask_b: f32,
    /// Unexposed magenta-coupler yellow mask optical density in blue channel.
    pub magenta_mask_b: f32,
    /// Bleaching rate of cyan colored coupler per unit cyan dye density `D_C`.
    pub bleach_rate_c: f32,
    /// Bleaching rate of magenta colored coupler per unit magenta dye density `D_M`.
    pub bleach_rate_m: f32,
}

impl Default for MaskProfile {
    fn default() -> Self {
        Self {
            enabled: false,
            cyan_mask_g: 0.30,
            cyan_mask_b: 0.24,
            magenta_mask_b: 0.32,
            bleach_rate_c: 0.14,
            bleach_rate_m: 0.13,
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_coupler_depletion() -> f32 {
    0.25
}

/// Local developer exhaustion & DIR coupler reaction-diffusion parameters (Mackie lines).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ChemistryProfile {
    /// Whether local developer exhaustion and DIR inhibitor diffusion are active.
    pub enabled: bool,
    /// Spatial bin size for the reaction-diffusion grid in micrometers.
    pub chem_bin_um: f32,
    /// Lateral Gaussian diffusion radius (sigma) of DIR couplers in micrometers.
    pub dir_diffusion_sigma_um: f32,
    /// Feedback strength of local exhaustion/inhibitor on dye cloud density & size.
    pub exhaustion_strength: f32,
    /// Drive the chemistry grid from discrete developed crystals rather than analytical expectation.
    #[serde(default = "default_true")]
    pub discrete_crystals: bool,
    /// Localized coupler depletion strength compressing dye cloud density/radius in dense highlights.
    #[serde(default = "default_coupler_depletion")]
    pub coupler_depletion_strength: f32,
    /// 3x3 interlayer DIR coupling matrix (`dir_matrix[target_layer][source_layer]`).
    pub dir_matrix: [[f32; 3]; 3],
    /// Development push/pull stops (`-3.0..=+4.0`): adjusts effective speed, contrast, grain clump, and fog.
    #[serde(default)]
    pub push_stops: f32,
    /// Per-layer lateral oxidized CD-4 dye-cloud diffusion sigma in micrometers (`[Red/Cyan, Green/Magenta, Blue/Yellow]`).
    #[serde(default)]
    pub dye_diffusion_sigma_um: [f32; 3],
    /// Vertical inter-layer emulsion/developer grain coupling fraction in `[0, 1]`.
    #[serde(default)]
    pub grain_coupling: f32,
    /// Meso-scale emulsion flocculation & gelatin developer clumping strength in `[0, 1]`.
    #[serde(default)]
    pub grain_clumping: f32,
}

impl Default for ChemistryProfile {
    fn default() -> Self {
        Self {
            enabled: true,
            chem_bin_um: 2.0,
            dir_diffusion_sigma_um: 12.0,
            exhaustion_strength: 0.45,
            discrete_crystals: true,
            coupler_depletion_strength: 0.25,
            dir_matrix: [
                [1.00, 0.22, 0.06],
                [0.20, 1.00, 0.20],
                [0.06, 0.22, 1.00],
            ],
            push_stops: 0.0,
            dye_diffusion_sigma_um: [0.0, 0.0, 0.0],
            grain_coupling: 0.0,
            grain_clumping: 0.0,
        }
    }
}

fn default_spectral_sensitivity() -> [f32; 3] {
    [0.35, 0.45, 0.20]
}

fn default_dye_density() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

/// Parameters for a single silver halide emulsion sublayer (Fast, Medium, or Slow).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SublayerProfile {
    /// Human-readable sublayer label.
    pub name: String,
    /// Color layer index: 0 = Red/Cyan, 1 = Green/Magenta, 2 = Blue/Yellow.
    #[serde(default)]
    pub color_layer: u32,
    /// Spectral sensitivity weights across `[R, G, B]` incident irradiance.
    #[serde(default = "default_spectral_sensitivity")]
    pub spectral_sensitivity_rgb: [f32; 3],
    /// Dye absorption spectrum across `[R, G, B]` readout bands (primary + secondary dye absorptions).
    #[serde(default = "default_dye_density")]
    pub dye_density_rgb: [f32; 3],
    /// Expected number of crystals per square micrometer.
    pub density_per_um2: f32,
    /// Spatial partition cell width in micrometers.
    pub cell_size_um: f32,
    /// Median unexposed crystal radius in micrometers.
    pub radius_median_um: f32,
    /// Log-normal standard deviation of crystal radius.
    pub radius_sigma_ln: f32,
    /// Ratio of developed silver/dye cloud radius to crystal radius.
    pub clump_radius_scale: f32,
    /// Quantum efficiency (fraction of incident photons on crystal area absorbed).
    pub quantum_efficiency: f32,
    /// Spectral/chemical sensitivity multiplier.
    pub sensitivity_gain: f32,
    /// Minimum absorbed photons `k >= T` to form a stable latent image speck.
    pub activation_threshold: u32,
    /// Spontaneous base-fog development probability per crystal.
    pub fog_probability: f32,
    /// Peak optical density at the center of a developed silver/dye cloud.
    pub peak_density: f32,
    /// Optical density contributed by each unexposed crystal shielding lower sublayers.
    #[serde(default)]
    pub unexposed_shielding_od: f32,
    /// Whether this sublayer sits below the yellow-filter layer (green/red in color negative).
    #[serde(default)]
    pub receives_yellow_filter: bool,
}

/// Complete film stock, scanner, optics, chemistry, and print paper configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilmProfile {
    /// Profile display name.
    pub name: String,
    /// B&W or 9-sublayer color negative mode.
    #[serde(default)]
    pub mode: FilmMode,
    /// Physical frame width in millimeters.
    pub frame_width_mm: f32,
    /// Physical frame height in millimeters.
    pub frame_height_mm: f32,
    /// Film base + clear emulsion minimum optical density (B&W / scalar fallback).
    pub base_d_min: f32,
    /// Optional RGB base+orange-mask minimum optical density `[R, G, B]`.
    #[serde(default)]
    pub base_d_min_rgb: Option<[f32; 3]>,
    /// Optical density of the yellow-filter layer across `[R, G, B]` incident bands.
    #[serde(default)]
    pub yellow_filter_od_rgb: [f32; 3],
    /// Micron grid resolution in micrometers per texel.
    pub texel_um: f32,
    /// Virtual scanner/enlarger optics parameters.
    pub scanner: ScannerProfile,
    /// Print paper parameters.
    pub paper: PaperProfile,
    /// Raw Bayer PSF splatting and highlight recovery parameters.
    #[serde(default)]
    pub bayer: BayerProfile,
    /// Macro-scale emulsion turbidity and Fresnel halation parameters.
    #[serde(default)]
    pub optics: OpticsProfile,
    /// Local developer exhaustion and DIR coupler chemistry parameters.
    #[serde(default)]
    pub chemistry: ChemistryProfile,
    /// Optional 8-band spectral transport and emulsion sensitivity curves.
    #[serde(default)]
    pub spectral: SpectralProfile,
    /// Silver halide reciprocity law failure parameters.
    #[serde(default)]
    pub reciprocity: ReciprocityProfile,
    /// Dynamic C-41 colored-coupler orange-mask bleaching parameters.
    #[serde(default)]
    pub mask: MaskProfile,
    /// Hard-core crystal spatial packing exclusion factor in `[0, 1]` (`0.0` = unconstrained Poisson).
    #[serde(default)]
    pub packing_exclusion: f32,
    /// Emulsion sublayers ordered from fastest/coarsest to slowest/finest.
    pub sublayers: Vec<SublayerProfile>,
}

impl FilmProfile {
    /// Loads the built-in default 3-sublayer B&W film profile.
    pub fn default_bw() -> Result<Self> {
        Self::from_stock(FilmStock::TriX)
    }

    /// Loads the built-in default 9-sublayer color negative profile.
    pub fn default_color() -> Result<Self> {
        Self::from_stock(FilmStock::Portra400)
    }

    /// Loads and validates one of the built-in calibrated film stock presets.
    pub fn from_stock(stock: FilmStock) -> Result<Self> {
        let (label, raw) = match stock {
            FilmStock::TriX => ("tri_x_bw.toml", DEFAULT_BW_TOML),
            FilmStock::Hp5 => ("ilford_hp5.toml", HP5_BW_TOML),
            FilmStock::Portra400 => ("portra_400_color.toml", DEFAULT_COLOR_TOML),
            FilmStock::Gold200 => ("kodak_gold_200.toml", GOLD_200_TOML),
            FilmStock::Cinestill800t => ("cinestill_800t.toml", CINESTILL_800T_TOML),
            FilmStock::Ektar100 => ("kodak_ektar_100.toml", EKTAR_100_TOML),
            FilmStock::Natura1600 => ("fuji_natura_1600.toml", NATURA_1600_TOML),
        };
        let profile: Self =
            toml::from_str(raw).with_context(|| format!("failed to parse embedded {label}"))?;
        profile.validate()?;
        Ok(profile)
    }

    /// Loads and validates a film profile from a TOML file.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read profile {}", path.display()))?;
        let profile: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML profile {}", path.display()))?;
        profile.validate()?;
        Ok(profile)
    }

    /// Returns the `[R, G, B]` film base + orange mask optical density.
    pub fn effective_base_d_min_rgb(&self) -> [f32; 3] {
        self.base_d_min_rgb.unwrap_or([self.base_d_min; 3])
    }

    /// Validates physical and numerical constraints on all profile parameters.
    pub fn validate(&self) -> Result<()> {
        let is_pos = |v: f32| v.is_finite() && v > 0.0;
        if !is_pos(self.frame_width_mm) || !is_pos(self.frame_height_mm) {
            bail!("frame dimensions must be positive");
        }
        if !is_pos(self.texel_um) {
            bail!("texel_um must be positive");
        }
        if !self.base_d_min.is_finite() || self.base_d_min < 0.0 {
            bail!("base_d_min must be non-negative");
        }
        if let Some(rgb) = self.base_d_min_rgb {
            for (c, &val) in rgb.iter().enumerate() {
                if !val.is_finite() || val < 0.0 {
                    bail!("base_d_min_rgb[{c}] must be non-negative");
                }
            }
        }
        for (c, &val) in self.yellow_filter_od_rgb.iter().enumerate() {
            if !val.is_finite() || val < 0.0 {
                bail!("yellow_filter_od_rgb[{c}] must be non-negative");
            }
        }
        if !is_pos(self.scanner.psf_sigma_um) {
            bail!("scanner.psf_sigma_um must be positive");
        }
        if !(0.0..1.0).contains(&self.scanner.veiling_flare) {
            bail!("scanner.veiling_flare must be in [0, 1)");
        }
        if !is_pos(self.scanner.callier_q) {
            bail!("scanner.callier_q must be positive");
        }
        if !self.scanner.callier_saturation.is_finite() || self.scanner.callier_saturation < 0.0 {
            bail!("scanner.callier_saturation must be finite and >= 0");
        }
        if !self.scanner.flare_sigma_mm.is_finite() || self.scanner.flare_sigma_mm < 0.0 {
            bail!("scanner.flare_sigma_mm must be finite and >= 0");
        }
        if !(self.paper.d_max > self.paper.d_min && self.paper.d_min >= 0.0) {
            bail!("paper.d_max must exceed paper.d_min >= 0");
        }
        if !self.paper.paper_base_reflectance.is_finite()
            || !(0.0..=1.0).contains(&self.paper.paper_base_reflectance)
            || self.paper.paper_base_reflectance <= 0.0
        {
            bail!("paper.paper_base_reflectance must be in (0, 1]");
        }
        if !self.paper.gelatin_ior.is_finite() || !(1.0..=2.5).contains(&self.paper.gelatin_ior) || self.paper.gelatin_ior <= 1.0 {
            bail!("paper.gelatin_ior must be in (1.0, 2.5]");
        }
        if !is_pos(self.paper.gamma) {
            bail!("paper.gamma must be positive");
        }
        if let Some(gammas) = self.paper.gamma_rgb {
            for g in gammas {
                if !is_pos(g) {
                    bail!("paper.gamma_rgb entries must be positive");
                }
            }
        }
        if let Some(offsets) = self.paper.exposure_offset_rgb {
            for o in offsets {
                if !o.is_finite() {
                    bail!("paper.exposure_offset_rgb entries must be finite");
                }
            }
        }
        let validate_hd_curve = |label: &str, xs: &[f32], ys: &[f32]| -> Result<()> {
            if ys.len() != xs.len() {
                bail!("paper.{label} length ({}) must match hd_log_h ({})", ys.len(), xs.len());
            }
            let mut prev_d = -1.0f32;
            for (i, &d) in ys.iter().enumerate() {
                if !d.is_finite() || !(0.0..=5.0).contains(&d) {
                    bail!("paper.{label}[{i}]={d} must be in [0, 5]");
                }
                if i > 0 && d + 1e-6 < prev_d {
                    bail!("paper.{label} must be non-decreasing");
                }
                prev_d = d;
            }
            Ok(())
        };
        if let Some(xs) = &self.paper.hd_log_h {
            if xs.len() < 2 {
                bail!("paper.hd_log_h must have at least 2 knots");
            }
            for (i, &x) in xs.iter().enumerate() {
                if !x.is_finite() {
                    bail!("paper.hd_log_h[{i}] must be finite");
                }
                if i > 0 && x <= xs[i - 1] {
                    bail!("paper.hd_log_h must be strictly increasing");
                }
            }
            if let Some(ds) = &self.paper.hd_density {
                validate_hd_curve("hd_density", xs, ds)?;
            }
            if let Some(ds_rgb) = &self.paper.hd_density_rgb {
                for (c, ds) in ds_rgb.iter().enumerate() {
                    validate_hd_curve(&format!("hd_density_rgb[{c}]"), xs, ds)?;
                }
            }
            if self.paper.hd_density.is_none() && self.paper.hd_density_rgb.is_none() {
                bail!("paper.hd_log_h requires hd_density or hd_density_rgb");
            }
        } else if self.paper.hd_density.is_some() || self.paper.hd_density_rgb.is_some() {
            bail!("paper.hd_density / hd_density_rgb require paper.hd_log_h");
        }
        if !self.spectral.base_cauchy_b_nm2.is_finite() || self.spectral.base_cauchy_b_nm2 < 0.0 {
            bail!("spectral.base_cauchy_b_nm2 must be finite and >= 0");
        }
        for b in 0..8 {
            if !self.spectral.base_absorption_8[b].is_finite()
                || self.spectral.base_absorption_8[b] < 0.0
            {
                bail!("spectral.base_absorption_8[{b}] must be >= 0");
            }
            if !self.spectral.halation_strength_8[b].is_finite()
                || self.spectral.halation_strength_8[b] < 0.0
            {
                bail!("spectral.halation_strength_8[{b}] must be >= 0");
            }
            if !is_pos(self.spectral.turbidity_sigma_8[b]) {
                bail!("spectral.turbidity_sigma_8[{b}] must be positive");
            }
            if !(0.0..=1.0).contains(&self.spectral.turbidity_weight_8[b]) {
                bail!("spectral.turbidity_weight_8[{b}] must be in [0, 1]");
            }
            if !self.spectral.yellow_filter_od_8[b].is_finite()
                || self.spectral.yellow_filter_od_8[b] < 0.0
            {
                bail!("spectral.yellow_filter_od_8[{b}] must be >= 0");
            }
            for (name, arr) in [
                ("sens_r_8", &self.spectral.sens_r_8),
                ("sens_g_8", &self.spectral.sens_g_8),
                ("sens_b_8", &self.spectral.sens_b_8),
                ("panchromatic_sens_8", &self.spectral.panchromatic_sens_8),
            ] {
                if !arr[b].is_finite() || arr[b] < 0.0 {
                    bail!("spectral.{name}[{b}] must be >= 0");
                }
            }
        }
        for (name, arr) in [
            ("sens_r_8", &self.spectral.sens_r_8),
            ("sens_g_8", &self.spectral.sens_g_8),
            ("sens_b_8", &self.spectral.sens_b_8),
            ("panchromatic_sens_8", &self.spectral.panchromatic_sens_8),
        ] {
            if !is_pos(arr.iter().sum()) {
                bail!("spectral.{name} sum must be positive");
            }
        }
        if !is_pos(self.bayer.lens_psf_core_px) || !is_pos(self.bayer.lens_psf_wing_px) {
            bail!("bayer PSF sigmas must be positive");
        }
        if !(0.0..=1.0).contains(&self.bayer.lens_psf_wing_weight) {
            bail!("bayer.lens_psf_wing_weight must be in [0, 1]");
        }
        if !(0.5..=1.0).contains(&self.bayer.clip_threshold) {
            bail!("bayer.clip_threshold must be in [0.5, 1.0]");
        }
        if !self.bayer.max_recovery_stops.is_finite() || self.bayer.max_recovery_stops < 0.0 {
            bail!("bayer.max_recovery_stops must be >= 0");
        }
        if !is_pos(self.bayer.white_irradiance) {
            bail!("bayer.white_irradiance must be positive");
        }
        if !is_pos(self.optics.base_thickness_um)
            || !self.optics.base_ior.is_finite()
            || self.optics.base_ior <= 1.0
        {
            bail!("optics.base_thickness_um must be > 0 and optics.base_ior must be > 1.0");
        }
        if !self.optics.base_absorption_per_mm.is_finite()
            || self.optics.base_absorption_per_mm < 0.0
        {
            bail!("optics.base_absorption_per_mm must be >= 0");
        }
        if !is_pos(self.optics.emulsion_scatter_um) || !is_pos(self.optics.max_kernel_radius_mm) {
            bail!("optics.emulsion_scatter_um and max_kernel_radius_mm must be positive");
        }
        if !(1..=8).contains(&self.optics.base_bounces) {
            bail!("optics.base_bounces must be in 1..=8");
        }
        if !self.optics.emulsion_return_reflectance.is_finite()
            || !(0.0..=0.95).contains(&self.optics.emulsion_return_reflectance)
        {
            bail!("optics.emulsion_return_reflectance must be in [0, 0.95]");
        }
        if !self.optics.pressure_plate_reflectance.is_finite()
            || !(0.0..=0.5).contains(&self.optics.pressure_plate_reflectance)
        {
            bail!("optics.pressure_plate_reflectance must be in [0, 0.5]");
        }
        for (c, &v) in self.spectral.upward_halation_atten_rgb.iter().enumerate() {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                bail!("spectral.upward_halation_atten_rgb[{c}] must be in [0, 1]");
            }
        }
        if !self.chemistry.push_stops.is_finite()
            || !(-3.0..=4.0).contains(&self.chemistry.push_stops)
        {
            bail!("chemistry.push_stops must be in [-3, 4]");
        }
        if !self.reciprocity.solarization_threshold.is_finite()
            || self.reciprocity.solarization_threshold < 0.0
        {
            bail!("reciprocity.solarization_threshold must be >= 0");
        }
        if !self.reciprocity.solarization_strength.is_finite()
            || self.reciprocity.solarization_strength < 0.0
        {
            bail!("reciprocity.solarization_strength must be >= 0");
        }
        if !self.packing_exclusion.is_finite() || !(0.0..=1.0).contains(&self.packing_exclusion) {
            bail!("packing_exclusion must be in [0, 1]");
        }
        if let Some(t) = self.reciprocity.exposure_time_s
            && !is_pos(t)
        {
            bail!("reciprocity.exposure_time_s must be positive");
        }
        if !is_pos(self.reciprocity.optimal_flux) {
            bail!("reciprocity.optimal_flux must be positive");
        }
        if !self.reciprocity.lirf_exponent.is_finite() || self.reciprocity.lirf_exponent < 0.0 {
            bail!("reciprocity.lirf_exponent must be >= 0");
        }
        if !self.reciprocity.hirf_exponent.is_finite() || self.reciprocity.hirf_exponent < 0.0 {
            bail!("reciprocity.hirf_exponent must be >= 0");
        }
        if let Some(rgb) = self.reciprocity.lirf_exponent_rgb {
            for (c, &v) in rgb.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    bail!("reciprocity.lirf_exponent_rgb[{c}] must be >= 0");
                }
            }
        }
        if let Some(rgb) = self.reciprocity.hirf_exponent_rgb {
            for (c, &v) in rgb.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    bail!("reciprocity.hirf_exponent_rgb[{c}] must be >= 0");
                }
            }
        }
        for (label, v) in [
            ("cyan_mask_g", self.mask.cyan_mask_g),
            ("cyan_mask_b", self.mask.cyan_mask_b),
            ("magenta_mask_b", self.mask.magenta_mask_b),
            ("bleach_rate_c", self.mask.bleach_rate_c),
            ("bleach_rate_m", self.mask.bleach_rate_m),
        ] {
            if !v.is_finite() || v < 0.0 {
                bail!("mask.{label} must be finite and >= 0");
            }
        }
        if self.mask.enabled && self.mode == FilmMode::ColorNegative {
            let base_rgb = self.effective_base_d_min_rgb();
            if self.mask.cyan_mask_g > base_rgb[1] + 1e-4 {
                bail!(
                    "mask.cyan_mask_g ({}) must not exceed base_d_min_rgb[1] ({})",
                    self.mask.cyan_mask_g,
                    base_rgb[1]
                );
            }
            if self.mask.cyan_mask_b + self.mask.magenta_mask_b > base_rgb[2] + 1e-4 {
                bail!(
                    "mask.cyan_mask_b + mask.magenta_mask_b ({}) must not exceed base_d_min_rgb[2] ({})",
                    self.mask.cyan_mask_b + self.mask.magenta_mask_b,
                    base_rgb[2]
                );
            }
        }
        for c in 0..3 {
            if !is_pos(self.optics.turbidity_sigma_um[c]) {
                bail!("optics.turbidity_sigma_um[{c}] must be positive");
            }
            if !(0.0..=1.0).contains(&self.optics.turbidity_weight[c]) {
                bail!("optics.turbidity_weight[{c}] must be in [0, 1]");
            }
            if !self.optics.halation_strength_rgb[c].is_finite()
                || self.optics.halation_strength_rgb[c] < 0.0
            {
                bail!("optics.halation_strength_rgb[{c}] must be >= 0");
            }
            if !self.optics.spectral_weights_rgb[c].is_finite()
                || self.optics.spectral_weights_rgb[c] < 0.0
            {
                bail!("optics.spectral_weights_rgb[{c}] must be >= 0");
            }
        }
        let spec_sum: f32 = self.optics.spectral_weights_rgb.iter().sum();
        if !is_pos(spec_sum) {
            bail!("optics.spectral_weights_rgb sum must be positive");
        }
        if !is_pos(self.chemistry.chem_bin_um) || !is_pos(self.chemistry.dir_diffusion_sigma_um) {
            bail!("chemistry.chem_bin_um and dir_diffusion_sigma_um must be positive");
        }
        for (c, &s) in self.chemistry.dye_diffusion_sigma_um.iter().enumerate() {
            if !s.is_finite() || !(0.0..=12.0).contains(&s) {
                bail!("chemistry.dye_diffusion_sigma_um[{c}] must be finite and in [0, 12]");
            }
        }
        if !self.chemistry.grain_coupling.is_finite()
            || !(0.0..=1.0).contains(&self.chemistry.grain_coupling)
        {
            bail!("chemistry.grain_coupling must be finite and in [0, 1]");
        }
        if !self.chemistry.grain_clumping.is_finite()
            || !(0.0..=1.0).contains(&self.chemistry.grain_clumping)
        {
            bail!("chemistry.grain_clumping must be finite and in [0, 1]");
        }
        if !self.chemistry.exhaustion_strength.is_finite()
            || self.chemistry.exhaustion_strength < 0.0
        {
            bail!("chemistry.exhaustion_strength must be >= 0");
        }
        if !self.chemistry.coupler_depletion_strength.is_finite()
            || self.chemistry.coupler_depletion_strength < 0.0
        {
            bail!("chemistry.coupler_depletion_strength must be >= 0");
        }
        for row in &self.chemistry.dir_matrix {
            for &v in row {
                if !v.is_finite() || v < 0.0 {
                    bail!("chemistry.dir_matrix entries must be finite and >= 0");
                }
            }
        }
        if self.sublayers.is_empty() {
            bail!("profile must define at least one sublayer");
        }
        for (idx, sub) in self.sublayers.iter().enumerate() {
            if sub.color_layer >= 3 {
                bail!("sublayer {idx} ({}) color_layer must be 0, 1, or 2", sub.name);
            }
            for c in 0..3 {
                if !sub.spectral_sensitivity_rgb[c].is_finite()
                    || sub.spectral_sensitivity_rgb[c] < 0.0
                {
                    bail!(
                        "sublayer {idx} ({}) spectral_sensitivity_rgb[{c}] must be >= 0",
                        sub.name
                    );
                }
                if !sub.dye_density_rgb[c].is_finite() || sub.dye_density_rgb[c] < 0.0 {
                    bail!(
                        "sublayer {idx} ({}) dye_density_rgb[{c}] must be >= 0",
                        sub.name
                    );
                }
            }
            if !is_pos(sub.density_per_um2) {
                bail!("sublayer {idx} ({}) density_per_um2 must be > 0", sub.name);
            }
            if !is_pos(sub.cell_size_um) {
                bail!("sublayer {idx} ({}) cell_size_um must be > 0", sub.name);
            }
            if !is_pos(sub.radius_median_um) {
                bail!(
                    "sublayer {idx} ({}) radius_median_um must be > 0",
                    sub.name
                );
            }
            if !sub.radius_sigma_ln.is_finite() || sub.radius_sigma_ln < 0.0 {
                bail!(
                    "sublayer {idx} ({}) radius_sigma_ln must be >= 0",
                    sub.name
                );
            }
            if !is_pos(sub.clump_radius_scale) {
                bail!(
                    "sublayer {idx} ({}) clump_radius_scale must be > 0",
                    sub.name
                );
            }
            if !(0.0..=1.0).contains(&sub.quantum_efficiency) {
                bail!(
                    "sublayer {idx} ({}) quantum_efficiency must be in [0, 1]",
                    sub.name
                );
            }
            if !is_pos(sub.sensitivity_gain) {
                bail!(
                    "sublayer {idx} ({}) sensitivity_gain must be > 0",
                    sub.name
                );
            }
            if sub.activation_threshold < 1 {
                bail!(
                    "sublayer {idx} ({}) activation_threshold must be >= 1",
                    sub.name
                );
            }
            if !(0.0..=1.0).contains(&sub.fog_probability) {
                bail!(
                    "sublayer {idx} ({}) fog_probability must be in [0, 1]",
                    sub.name
                );
            }
            if !(0.0..=16.0).contains(&sub.peak_density) {
                bail!(
                    "sublayer {idx} ({}) peak_density must be in [0, 16]",
                    sub.name
                );
            }
            if !sub.unexposed_shielding_od.is_finite()
                || !(0.0..=4.0).contains(&sub.unexposed_shielding_od)
            {
                bail!(
                    "sublayer {idx} ({}) unexposed_shielding_od must be in [0, 4]",
                    sub.name
                );
            }
        }
        Ok(())
    }
}
