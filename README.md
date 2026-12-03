# Aether Engine // Vulkan 1.3 Zorah-Class Real-Time Path Tracing & Simulation

A custom C++20 / Vulkan 1.3 (`VK_KHR_ray_query`, `VK_KHR_acceleration_structure`, Dynamic Rendering, BDA, VMA, embedded `glslang`) hardware ray-traced game, simulation, and photorealistic rendering engine.

## Renderer Verification

[Reproduce linear-reference transport checks](docs/renderer-conformance/README.md) and view the native matched captures. The verified offline Reference uses explicit fixture lighting and can export scene-linear PFM. Realtime denoising and temporal stability are separate from that offline test.

## Rendering Architecture (Zorah Real-Time & Offline Reference)

1. **Separated G-Buffer Primary Visibility (`gbuffer.comp`)**
   - Traces 1 primary ray per pixel against the TLAS/BLAS hierarchy, outputting world position/depth, geometric normal, shading normal, procedural/textured PBR albedo/roughness, motion vectors, and object IDs.
2. **Spatiotemporal ReSTIR DI (`restir_di.comp`)**
   - Pass 0 draws 16 unshadowed direct-lighting candidates (Sun + Emissive CDF triangles) via Weighted Reservoir Sampling (WRS), traces 1 visibility shadow ray for the chosen sample, and merges temporally using motion vectors + geometric validation.
   - Pass 1 reuses 4 spatial neighbors and outputs direct irradiance.
3. **World-Space Hash-Grid Neural-Style Radiance Cache (`cache_resolve.comp` + `pathtrace.comp`)**
   - 262,144 hash-grid cells quantize indirect bounce positions and directions. Secondary bounce paths terminate early (`bounce >= 2`) by querying cached radiance while training cells via fixed-point `atomicAdd` deposits resolved per frame.
4. **Calibrated SI Radiometry & ISO 2720 Physical Camera (`auto_exposure.comp` + `tonemap.comp`)**
   - Direct physical light units (Sunny-16 Sun ~ `88,000 lux`, sky zenith ~ `3,400 cd/m^2`, calibrated interior lamps `1,600–6,800 cd/m^2`).
   - Real camera settings (`f/stop`, `shutterSpeedInv`, `ISO`, `SensorFormat`, manual/GPU center-weighted `EV100`) mapped cleanly via AgX direct-to-sRGB display transform.
5. **Dual-Mode Fidelity**
   - `--zorah` (Interactive Default): G-Buffer + ReSTIR DI + Hash-Grid Radiance Cache + SVGF Temporal/A-Trous Denoiser + Dynamic Render Scale for 60+ FPS real-time performance.
   - `--reference`: Multi-sample progressive unbiased path tracing with NEE + MIS + Spectral Dispersion (`--samples N`).

## Camera & Gameplay Controls

- **`F1` — Orbit Inspector Rig**: `LMB Drag` orbit around target, `MMB` / `Shift+LMB` pan, `Wheel` dolly, `F` frame pivot, `C` physics-raycast autofocus.
- **`F2` — Cinema / FPV Drone Rig**: `RMB Drag` free look, `WASD` thrust, `Space/E` ascend, `Ctrl/Q` descend, `Shift` turbo, `Wheel` cruise speed, banked roll + inertia damping.
- **`F3` / `Tab` — Interactive Play Rig**: `WASD` move, `Space` jump, `LMB` fire physically simulated glass/gold/emissive balls, `RMB` grab objects.
- **`F5`**: Hot-reload all GLSL 4.60 shaders -> SPIR-V 1.6 | **`F12`**: Save PNG | **`P`**: Pause Physics | **`R`**: Reset Scene.

## CLI Usage

```powershell
# Self-test (ECS, physics, meshes, ISO 2720 EV100 math, compile all 10 GLSL shaders)
aether_engine.exe --self-test

# Real-time Zorah 1-SPP GPU benchmark (per-pass timings + average FPS)
aether_engine.exe --benchmark --scene courtyard --width 1280 --height 720 --scale 0.75 --frames 120

# Headless Zorah real-time single-frame capture vs Unbiased multi-sample reference
aether_engine.exe --headless --zorah --scene courtyard --width 1280 --height 720 --samples 1 --render-frame renders\courtyard_realtime.png
aether_engine.exe --headless --reference --scene courtyard --width 1280 --height 720 --samples 192 --render-frame renders\courtyard.png
```
