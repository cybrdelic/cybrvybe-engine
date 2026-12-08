# Zorah: authored HDR sunlight transport

Zorah real-time mode supports preserved authored HDR domes (`--neutral-gltf --authored-hdr`) without adding an analytic sun. It partitions the sun-bearing 2° cone around the HDR peak direction (explicit `--hdr-peak-dir` or automatically detected rotated peak centroid) from the remaining sky dome:

- **Direct light (`restir_di.comp`)**: runs 12-candidate Resampled Importance Sampling (RIS) inside the authored HDR cone with a single visibility ray across all non-delta opaque surfaces (regardless of `metallicRoughnessTexture` metallic values), accumulating diffuse direct light and rough-surface specular direct light when no dedicated specular ray is traced.
- **Indirect bounce (`pathtrace.comp`)**: excludes first-hit diffuse sky misses inside the owned cone (avoiding double-counting with DI), runs 6-candidate RIS cone NEE at secondary opaque bounces (populating both indirect bounce radiance and the world-space radiance cache), and excludes BSDF sky misses inside the cone after a bounce that already ran cone NEE.
- Built-in showcase skies, smooth specular rays, and transmission/SSS paths keep their stock handling.

Use the input assets and camera in [Sponza Reference](sponza-reference.md). For real-time Zorah captures, pass `--headless --zorah` with `--neutral-gltf --authored-hdr ...` (the legacy `--reference --zorah` combination is also accepted). For a raw real-time moving capture, replace `--samples` / `--render-frame` with `--frames 48 --record-raw sponza-zorah.rgba`.

Verified on an NVIDIA GeForce RTX 4060 Laptop GPU (all 11 compute shaders compiled, `--self-test` passed, showcase Sponza Base regression checked, static 16-spp and 1-SPP moving captures verified against 256-spp Reference, and rotated-HDR auto peak-dir alignment verified). Camera-return temporal drift and general denoiser tuning remain outside the scope of this lighting fix.
