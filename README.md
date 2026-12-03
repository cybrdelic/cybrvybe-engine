# Aether Engine

A C++20 and Vulkan 1.3 renderer with two paths through the same scene: **Zorah** for interactive lighting and **Reference** for converged comparisons you can measure in linear light.

<p align="center">
  <a href="https://github.com/cybrdelic/singularity-caustics/blob/fix/caustics-repro-media/media/aether-reference.mp4">
    <img src="https://raw.githubusercontent.com/cybrdelic/cybrvybe-engine/a0f4dc4f0e62c62eda4b65ddc7a2c223ec6802de/docs/renderer-conformance/paired-light-transport.png" alt="Matched Aether and CYBR LIGHT renders of controlled light-transport scenes" width="100%" />
  </a><br />
  <sub><b>Reference renders</b> &middot; Measured light transport from matched scenes<br />
  <a href="https://github.com/cybrdelic/singularity-caustics/blob/fix/caustics-repro-media/media/aether-reference.mp4">Watch Aether render the Singularity lens (MP4)</a> &middot;
  <a href="https://github.com/cybrdelic/cybrvybe-engine/blob/a0f4dc4f0e62c62eda4b65ddc7a2c223ec6802de/docs/renderer-conformance/README.md">Inspect the stills and measurements</a></sub>
</p>

The stills above are the controlled fixtures, not frames from the linked lens film. In the film, Aether renders the glass and room; a separately traced caustic supplies the receiver.

**Render evidence and checks:** [Aether Reference review branch](https://github.com/cybrdelic/cybrvybe-engine/tree/audit/verified-aether-radiance). The linear-light fixture controls and PFM command documented here live on that branch, not in default `main`.

## Two render modes

| | Zorah | Reference |
| --- | --- | --- |
| **Use it for** | Moving the camera and exploring the scene | Offline lighting checks and high-sample output |
| **How it works** | Ray-traced visibility, ReSTIR direct illumination, a world-space radiance cache, and temporal/spatial denoising | Progressive path tracing with explicit light sampling and scene-linear output |
| **What to compare** | Frame times and visual stability on your hardware | Geometry, materials, lighting and exposure with an independent reference |

- **Build a fixture you can measure.** The neutral glTF import preserves authored emitters without inserting daylight. Run the emitter-off, indirect-only or dielectric controls and inspect the before-tone-mapping PFM.
- **Move through the same scene.** Hit **F1** to orbit or **F2** for the cinema camera. **F12** saves a PNG; **F5** reloads the shaders.

## Quick start

Build with [CMake](https://github.com/cybrdelic/cybrvybe-engine/blob/a0f4dc4f0e62c62eda4b65ddc7a2c223ec6802de/CMakeLists.txt) and a Vulkan 1.3 GPU with ray-query and acceleration-structure support. From the executable’s runtime directory:

```powershell
aether_engine.exe --self-test
aether_engine.exe --headless --zorah --scene courtyard --width 1280 --height 720 --samples 1 --render-frame renders\courtyard_realtime.png
aether_engine.exe --headless --reference --scene courtyard --width 1280 --height 720 --samples 192 --render-frame renders\courtyard_reference.png
```

## Project layout

- [`shaders/`](https://github.com/cybrdelic/cybrvybe-engine/tree/a0f4dc4f0e62c62eda4b65ddc7a2c223ec6802de/shaders/) — path tracing, direct lighting, temporal accumulation, and display.
- [`src/renderer/`](https://github.com/cybrdelic/cybrvybe-engine/tree/a0f4dc4f0e62c62eda4b65ddc7a2c223ec6802de/src/renderer/) — Vulkan renderer and frame pipeline.
- [`src/scene/`](https://github.com/cybrdelic/cybrvybe-engine/tree/a0f4dc4f0e62c62eda4b65ddc7a2c223ec6802de/src/scene/) — scene setup and glTF import.
- [`tests/renderer-conformance/`](https://github.com/cybrdelic/cybrvybe-engine/tree/a0f4dc4f0e62c62eda4b65ddc7a2c223ec6802de/tests/renderer-conformance/) — independent numerical probes and commands.

## Verification

The [render checks](https://github.com/cybrdelic/cybrvybe-engine/blob/a0f4dc4f0e62c62eda4b65ddc7a2c223ec6802de/docs/renderer-conformance/README.md) match camera, geometry and authored lighting within each fixture. They are not performance measurements. Sponza’s realtime brightness drift is still open; the tests do not establish a full Intel Jungle Ruins match.
