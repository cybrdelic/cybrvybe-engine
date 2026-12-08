# Zorah: authored HDR diffuse direct light

This branch extends the Sponza Reference source in the parent commit. It samples the actual sun-bearing portion of the authored HDR dome in Zorah's diffuse direct-light pass, with a visibility ray. The matching first-hit diffuse escape to that portion is excluded from GI to avoid assigning the same path to both passes. It adds no analytic sun. Built-in skies, specular and transmission paths retain their existing handling.

Use the input assets and camera in [Sponza Reference](sponza-reference.md). For the recorded real-time variant, use both `--reference --zorah` in headless mode (authored scene loading followed by the Zorah preset), remove the offline `--samples` and `--render-frame` options, and pass `--frames 48 --record-raw sponza-zorah.rgba`. This is a raw renderer capture, not encoded video.

On the archived RTX capture, the HDR sun stripe returned while the shaded floor luminance changed negligibly in the matched still. That was an isolated lighting test, not a fix for camera-return drift or a general firefly/denoiser rewrite. All compute stages on this branch were compiled with glslang 15.0.0; the archived GPU capture was not rerun on this branch.
