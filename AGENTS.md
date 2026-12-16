# Film Physics Simulator — Agent Guidelines & Architecture

## Project Roadmap
- **Milestone 1 (Completed)**: Discrete silver halide crystal cloud B&W film simulator with tiled GPU/CPU execution, log-normal crystal sizes, discrete Poisson quantum activation threshold (`k >= T`), Callier + Beer-Lambert scanner PSF readout, logistic print paper curves, `--crop`, `--debug-dumps`, and linear EXR / 16-bit PNG/TIFF export.
- **Milestone 2 (Completed)**: Raw Bayer PSF splatting without standard demosaicing (`rawler`), clipped highlight flux recovery, and macro-scale full-frame optical transport (intra-emulsion turbidity + annular Fresnel base-interface halation via `realfft` + `rustfft` + `rayon`).
- **Milestone 3 (Completed)**: Full-frame 35mm profiling and throughput optimization on Apple M1 (8 GB unified memory).
- **Milestone 4 (Completed)**: 9-sublayer color negative chemistry (Fast/Medium/Slow × R/G/B + yellow filter), C/M/Y dye clouds, local developer exhaustion, DIR couplers (Mackie lines), and measured print paper curves.

## Apple M1 (8 GB Unified Memory) & Agent Guardrails
1. **CPU Reference Parity**: Always maintain `CpuTileEngine` implementing the exact same tile math and deterministic stateless 32-bit PCG RNG as `src/shaders/bw_tile.wgsl`. Every shader or physics change must pass `cargo test` parity (`128×128 µm` tile: micron optical density max abs error `< 1e-3`, mean `< 1e-5`; readout transmittance max abs error `< 1e-4`).
2. **Low Peak VRAM & Watchdog Safety**: Keep peak GPU memory per tile `< 100 MB` (default `512 µm` core tile, `0.5 µm` micron texels, single reused sublayer cell buffer). Submit **one command buffer per tile** with explicit `device.poll(wgpu::PollType::Wait { .. })` to avoid macOS GPU watchdog kills and unified memory spikes.
3. **Zero WGSL Float Atomics**: Use spatial cell-partitioned crystal generation (`generate_and_expose_cells`) followed by a `3×3` neighborhood gather per micron texel (`accumulate_sublayer_density`).
4. **Strict Uniform Struct Alignment**: `TileUniforms` must use **only scalar `f32`/`u32`/`i32` fields**, `#[repr(C)]`, `bytemuck::Pod + Zeroable`, padded to a multiple of 16 bytes with compile-time `size_of` and `offset_of!` assertions. Never use `vec2` or `vec3` in uniform structs.
5. **Trait Abstraction**: Keep GPU execution behind `FilmTileEngine` (`src/engine/mod.rs`).
6. **Fast Iteration Flags**: Always preserve `--crop x,y,w,h` (mm) and `--debug-dumps <dir>`.
7. **Verification Gate**: Before finishing any change, run with `DEVELOPER_DIR=/Library/Developer/CommandLineTools`:
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test`
