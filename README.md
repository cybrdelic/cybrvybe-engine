# CYBRVYBE Engine

**Pure Vulkan 1.3 Real-Time Path Tracer & Interactive Game Engine** — zero rasterizer, 1-SPP hardware ray tracing, ReSTIR DI/GI + world-space radiance cache, Ada Hardware Opacity Micromaps, NVIDIA DLSS 4.5 Ray Reconstruction & DLSS 4 Frame Generation, NVIDIA Reflex, and a full playable character + physics loop in C++20.

<p align="center">
  <img src="docs/media/showcase_neon.jpg" alt="CYBRVYBE Engine — Cyberpunk Neon Midnight Sponza rendered in real time at 1 SPP" width="100%" />
  <br />
  <sub><b>Cyberpunk Neon Midnight Sponza (10.8M+ triangles, volumetric spotlights, neon tubes &amp; velvet drapes)</b> &middot; 1-SPP Real-Time Path Tracing on an RTX 4060 Laptop GPU</sub>
</p>

---

## Live Real-Time Captures (1080p, 1-SPP, RTX 4060 Laptop GPU)

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/sponza_neon.gif" alt="Cyberpunk Neon Midnight Sponza low floor-skim" width="100%" /><br />
      <sub><b>Cyberpunk Neon Midnight Sponza</b><br />Low floor-skim through crossing cyan/magenta volumetric spotlights &amp; specular tile reflections</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/sponza_crane.gif" alt="Intel New Sponza golden-hour crane dive" width="100%" /><br />
      <sub><b>Intel New Sponza &mdash; Golden-Hour Crane Dive</b><br />2nd-floor ivy arches, velvet drapes &amp; live rotating chiaroscuro sunbeams</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/sponza_fast_lighting.gif" alt="Fast dynamic lighting and GI whip in Sponza" width="100%" /><br />
      <sub><b>Fast Dynamic Lighting &amp; GI Whip</b><br />180&deg; sun whip &rarr; hard 1-frame midnight cut &rarr; high-speed cyan/amber lights (155 FPS w/ DLSS 4 FG)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/sponza_glass_jewels.gif" alt="1,000 refractive dispersive crystal glass spheres in Sponza" width="100%" /><br />
      <sub><b>1,000 Dispersive Crystal Jewels</b><br />Real-time rigid-body cascade of clear, emerald, sapphire &amp; amber refractive glass spheres</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/cars_showroom.gif" alt="5-Car Automotive Showroom low-angle tracking shot" width="100%" /><br />
      <sub><b>5-Car Automotive Showroom (Clearcoat RT)</b><br />Low 46 mm tracking sweep past 1969 Dodge Charger R/T, Lancia Stratos &amp; Lotus Seven</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/firearms_macro.gif" alt="Dark Armory Macro Studio tracking shot" width="100%" /><br />
      <sub><b>Dark Armory Macro Studio</b><br />52 mm telephoto glide across anodized metals, optics &amp; softbox reflections (116&ndash;187 FPS w/ DLSS 4 FG)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/jungle_ruins.gif" alt="Intel Jungle Ruins rising canopy crane reveal" width="100%" /><br />
      <sub><b>Intel Jungle Ruins (6M+ Tris + 19 Ada OMMs)</b><br />Rising canopy crane unveiling the mossy Mayan pyramid with live sunbeams (132 FPS w/ DLSS 4 FG)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/sponza_gameplay.gif" alt="3rd-person playable character running through Sponza" width="100%" /><br />
      <sub><b>Playable Character &amp; Real-Time Gameplay</b><br />Skeletal animation, glass orb physics, hair OMM filter &amp; live cloth (82 avg / 143 peak FPS real)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/firebending_sponza.gif" alt="Real-time Firebending flame jet, fireballs, nova and vortex scattering physics orbs in Sponza" width="100%" /><br />
      <sub><b>Firebending Powers &amp; Coupled Physics</b><br />Volumetric flame jet, swept-BVH fireballs, ground nova &amp; helical vortex scattering glass orbs in rain</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/raindrop_follow.gif" alt="Slow-motion tracking shot following a single 3D refractive raindrop into a mirror puddle" width="100%" /><br />
      <sub><b>Single-Raindrop Optical Tracking (1-SPP)</b><br />1.333 IOR 3D droplet refracting arches &amp; curtains into a 10-bead puddle splash crown</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="docs/media/sponza_shelter_rain.gif" alt="Hardware ray-queried shelter-aware rain keeping vaulted colonnades dry" width="66%" /><br />
      <sub><b>Shelter-Aware Volumetric Rain &amp; Chaotic Braziers</b><br />Hardware ray-queried sky occlusion keeps vaulted roofs dry while courtyard puddles ripple &amp; glisten</sub>
    </td>
  </tr>
</table>

---

## Gallery (1080p Real-Time 1-SPP Stills)

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/firebending_sponza.jpg" alt="Helical Fire Vortex tearing across rainy Sponza courtyard" width="100%" /><br />
      <sub><b>Firebending Vortex &mdash; Intel New Sponza</b> &middot; Jagged 3D blackbody fire ribbons, rising soot &amp; falling rain</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/raindrop_macro.jpg" alt="Macro study of 3D refractive water droplets clinging to a wet carved stone ledge" width="100%" /><br />
      <sub><b>Macro Puddle &amp; Ripples Study</b> &middot; Path-traced concentric rain ripples reflecting courtyard braziers &amp; banners</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/firebending_jungle.jpg" alt="Firebending vortex erupting in front of mossy Mayan pyramid steps in rain" width="100%" /><br />
      <sub><b>Firebending &mdash; Intel Jungle Ruins</b> &middot; Tropical storm rain, Ada OMM foliage &amp; volumetric fire vortex</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/showcase_glass.jpg" alt="1,000 Refractive Crystal Spheres in Sponza" width="100%" /><br />
      <sub><b>1,000 Dispersive Crystal Spheres</b> &middot; Multi-bounce refraction, internal reflections &amp; spectral dispersion</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/showcase_cars.jpg" alt="1969 Dodge Charger R/T and Lancia Stratos in Automotive Showroom" width="100%" /><br />
      <sub><b>Automotive Showroom</b> &middot; OpenPBR clearcoat, chrome reflections &amp; satin floor</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/showcase_firearms.jpg" alt="Dark Armory Firearms Studio" width="100%" /><br />
      <sub><b>Dark Armory Studio</b> &middot; Anodized metals, precision optics &amp; slate softbox reflections</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/showcase_jungle.jpg" alt="Intel Jungle Ruins Mayan Pyramid" width="100%" /><br />
      <sub><b>Intel Jungle Ruins</b> &middot; Towering mossy Mayan pyramid &amp; hardware OMM tropical canopy</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/hero_sponza.jpg" alt="Intel New Sponza Golden-Hour Crane Overlook" width="100%" /><br />
      <sub><b>Intel New Sponza &mdash; 2nd-Floor Ivy Overlook</b> &middot; Chiaroscuro multi-bounce GI across arches &amp; velvet drapes</sub>
    </td>
  </tr>
</table>

---

## Two Paths Through the Same Scene

| | **Realtime** (`--realtime`) | **Reference** (`--reference`) |
| --- | --- | --- |
| **Designed for** | Interactive gameplay, live relighting, 60–150+ FPS exploration | Unbiased multi-sample ground truth & linear-light material checks |
| **Rendering pipeline** | 1-stage `VK_KHR_ray_tracing_pipeline` (`rgen`-only) + `VK_KHR_ray_query`, ReSTIR DI & GI, world-space radiance cache, DLSS 4.5 RR or native SVGF/TSR | Progressive multi-bounce path tracing with explicit NEE + MIS and linear accumulation |
| **Upscaling & latency** | DLSS 4.5 Ray Reconstruction / Super Resolution, DLSS 4 Frame Gen (2x), native TSR, live DRS, NVIDIA Reflex (`VK_NV_low_latency2`) | Native resolution (`1.0x`), progressive accumulation |

---

## Key Engine Capabilities

- **Pure Ray-Traced Vulkan 1.3 Core**: Hardware RT RayGen pipelines (`VK_KHR_ray_tracing_pipeline`, `maxRecursion = 0`) for primary G-Buffer, dedicated specular/refraction/dispersion, and checkerboard/full-res cloth diffuse GI, with automatic `VK_KHR_ray_query` compute fallback.
- **Ada Hardware Opacity Micromaps (`VK_EXT_opacity_micromap`)**: Automatic 4-state OMM baking with a smart `>= 35%` HW-resolved gate (accelerates dense foliage by 69–88% while automatically skipping wispy low-resolution hair/brow cards).
- **Lighting & Materials**: OpenPBR BSDF (dielectric glass + spectral dispersion, metallic GGX + Kulla-Conty energy compensation, clearcoat, velvet Charlie sheen, random-walk SSS, thin-walled foliage translucency), analytic sun + atmospheric sky, preserved authored HDR domes, dynamic point/spot/flashlight lights, and volumetric fog/god rays.
- **Denoising, Upscaling & Low Latency**: NVIDIA DLSS 4.5 Ray Reconstruction (Transformer Preset E), DLSS 4.5 Super Resolution, DLSS 4 Frame Generation (2x), native YCoCg variance-clipped SVGF + A-Trous + TSR, FG-aware Dynamic Resolution Scaling (DRS), and NVIDIA Reflex (`VK_NV_low_latency2`) with live PC latency telemetry & FPS capping.
- **Fast Asset Pipeline**: Cooked `.aether` binary scene packs + BC1/BC3 compressed textures + SPIR-V disk cache (~0.9 s warm scene load).
- **3D Fluid Fire, Firebending & Shelter-Aware Rain**: Real-time 3D Navier-Stokes fire & dark smoke simulation with chaotic blackbody flicker, interactive Firebending forces (swept-BVH fireballs, dragon-breath flame jet, ground fire nova, spinning fire vortex) driving rigid bodies & XPBD cloth, thin-lens iris DoF bokeh, and hardware ray-queried shelter-aware storm rain, mirror puddles, concentric ripples, and 3D refractive droplets.
- **Gameplay, Animation & Physics**: glTF skeletal animation with 4-bone Linear Blend Skinning (LBS) + in-place BLAS/TLAS refit, capsule-vs-BVH playable character controller (1st/3rd-person Play Mode), XPBD cloth & rigid-body projectiles, plus an optional 76-muscle Active Ragdoll bridge.

---

## Performance (NVIDIA GeForce RTX 4060 Laptop GPU, 1080p `0.50x` DLSS 4.5 RR)

*Pure real-rendered frame times (no Frame Generation; enabling DLSS 4 FG doubles displayed FPS):*

| Showcase Scene | Avg / Peak Real-Rendered FPS | Highlights |
| --- | --- | --- |
| **Firearms Studio** (Orbit) | **93.6 FPS** avg (peak **151.8 FPS**) | Anodized metals, optics, studio softboxes |
| **5-Car Automotive Showroom** (Orbit) | **83–105 FPS** | Stratified clearcoat + base specular reflections |
| **Full-Fledged Sponza** (Gameplay + Character) | **81.7 FPS** avg (peak **143.2 FPS**) | 5.7M+ tris, curtains, ivy, animated character, glass physics |
| **Intel Jungle Ruins** (Static / Foliage) | **62.9–67.2 FPS** | 6M+ tris, 19 Ada OMM foliage meshes, live DRS |

---

## Quick Start

### Prerequisites
- Windows 10/11 (x64), CMake 3.24+, Visual Studio 2022 (C++20)
- Vulkan 1.3 GPU supporting `VK_KHR_acceleration_structure` and `VK_KHR_ray_query` (NVIDIA RTX 40-series unlocks Ada OMM, DLSS 4.5 RR/SR, DLSS 4 FG, and Reflex)

### Build
```powershell
cmake -B build
cmake --build build --config Release --target cybrvybe_engine cybrvybe_studio -- /m
```

### Run
```powershell
# Verify ECS, physics, skeletal skinning, and compile all 24 GLSL/RT shaders
.\build\Release\cybrvybe_engine.exe --self-test

# Launch interactive CYBRVYBE Studio (windowed GUI, DLSS 4.5 RR + DLSS 4 FG + Reflex)
.\build\Release\cybrvybe_studio.exe

# Run a 1080p real-time benchmark
.\build\Release\cybrvybe_engine.exe --scene sponza --realtime --dlss rr --scale 0.50 --width 1920 --height 1080 --benchmark --frames 120

# Render a headless reference PNG
.\build\Release\cybrvybe_engine.exe --headless --reference --scene courtyard --width 1280 --height 720 --samples 192 --render-frame renders\courtyard_reference.png

# Run the automated RTX regression & quality suite
python scripts/verify_rtx.py
```

### Standalone Engine Module Examples (`examples/`)

Zero-asset, world-agnostic C++20 examples demonstrating each core subsystem (interactive live Vulkan 1.3 RT Studio when double-clicked, or `--headless --render-frame` for automated GPU verification):

| # | Executable / Source | Subsystem Exercised | Mode |
|---:|---|---|---|
| 01 | `cybrvybe_ex01_minimal_world_plugin` (`examples/01_minimal_world_plugin.cpp`) | `IWorldModule` + `WorldRegistry` + custom catalog entry | Interactive RT / Headless PNG |
| 02 | `cybrvybe_ex02_pbr_materials_and_camera` (`examples/02_pbr_materials_and_camera.cpp`) | OpenPBR BSDFs (matte/metal/glass/clearcoat/SSS) + ISO 2720 `PhysicalCamera` | Interactive RT / Headless PNG |
| 03 | `cybrvybe_ex03_headless_stream_callback` (`examples/03_headless_stream_callback.cpp`) | Callback-driven `Renderer::runHeadlessSession(...)` external simulation streaming | Headless RT Stream -> PNG |
| 04 | `cybrvybe_ex04_structural_dsm_jolt_collapse` (`examples/04_structural_dsm_jolt_collapse.cpp`) | `BlueprintRegistry` + CSR 3D Timoshenko DSM + Jolt v5.2.0 6-DOF hinge collapse | Pure-CPU (< 1 s) |
| 05 | `cybrvybe_ex05_volumetric_fire_fluid` (`examples/05_volumetric_fire_fluid.cpp`) | 3D Navier-Stokes fire braziers, dark smoke & froxel volumetric fog | Interactive RT / Headless PNG |
| 06 | `cybrvybe_ex06_skeletal_and_spawner` (`examples/06_skeletal_and_spawner.cpp`) | 15-bone 4-bone LBS skinned Sentinel + `spawnCatalogAsset` + BVH ray pick | Interactive RT / Headless PNG |

```powershell
# Configure & build all 6 standalone examples
cmake -S . -B build-examples -G Ninja -DCMAKE_BUILD_TYPE=Release -DAETHER_BUILD_APPS=OFF -DAETHER_BUILD_EXAMPLES=ON
cmake --build build-examples --parallel

# Run all 6 examples headlessly and verify outputs in examples/out/
pwsh -File examples/run_all.ps1

# Optional (Windows): install branded Desktop shortcuts under Desktop\CYBR Examples\03 Cybrvybe-Engine\
pwsh -File examples/install_desktop_shortcuts.ps1
```

### Studio Controls
| Key / Action | Function |
| --- | --- |
| **WASD** / **Drag** | Move camera / look around |
| **F1 / F2 / F3** | Orbit / Drone / Playable Character mode (**Tab** exits Play Mode) |
| **V** / **F** / **E** / **LMB** | Toggle 1st/3rd-person / Flashlight / Wave emote / Throw physics orb |
| **1/B**, **2/Q**, **3/X**, **4/Z** | Cast Fireball / Dragon-Breath Flame Jet / Fire Nova / Fire Vortex |
| **F5** / **F12** | Hot-reload all shaders / Save PNG screenshot |

---

## Project Layout & Docs

- [`shaders/`](shaders/) — Vulkan 1.3 GLSL 4.60 path tracing, Hardware RT `.rgen`, ReSTIR DI/GI, radiance cache, SVGF/A-Trous, DLSS prep, bloom & AgX/HDR tonemapping.
- [`src/gpu/`](src/gpu/) — Vulkan context, swapchain, Reflex, VMA resources, BLAS/TLAS/OMM acceleration structures, render graph, and DLSS 4.5/FG integration.
- [`src/renderer/`](src/renderer/) — Realtime & Reference frame orchestration, DRS, benchmark & raw video capture.
- [`src/scene/`](src/scene/) — Scene ECS, glTF loader, `.aether` pack cooker, skeletal animation, and built-in showcases.
- [`src/gameplay/`](src/gameplay/) & [`src/physics/`](src/physics/) — Physical camera, playable character capsule controller, rigid/XPBD physics, and Active Ragdoll bridge.
- [`scripts/verify_rtx.py`](scripts/verify_rtx.py) — One-command self-test + RTX performance & visual stability gate.
- [`docs/sponza-reference.md`](docs/sponza-reference.md) & [`docs/sponza-realtime.md`](docs/sponza-realtime.md) — Calibrated authored-HDR Intel New Sponza reproduction & sunlight transport notes.
