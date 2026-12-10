# Intel New Sponza: CYBRVYBE Reference

This reproduces the camera, lighting and display settings of the archived 1920×1080, 256-sample offline frame. The source rig is a calibrated recreation of Intel's composition, not Intel's Arnold/V-Ray output. The HDR dome contributes the sunlight: do not add an analytic sun. The default renderer and showcase entry points are not switched to this recipe.

Inputs are intentionally not vendored. Use the staged [Intel New Sponza base and curtains](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html) with its adjacent buffers and textures (448 primitives, 5,744,384 triangles, 80 textures) and the fitted HDR dome:

| Archived input | SHA-256 |
| --- | --- |
| `intel-full-hdri-only-for-aether.gltf` | `12dad5e8fa9afdac51619bb7555201b3dade2ffe33e0575fd8f220d664356ca6` |
| `Sponza-Repositioned-Sun-2k.hdr` | `1f7d9f3e7408357524781ead38c82ba8a7cdca8787e8ede4324cc8726cffe464` |

From a checkout with the shaders available, pass the staged asset and fitted dome paths:

```powershell
& $Cybrvybe --headless --reference --gltf $Scene --neutral-gltf `
  --authored-hdr $Dome --hdr-rotation-deg -105.8154714 --hdr-strength 1 `
  --hdr-peak-dir '0.14774684,0.96437476,0.21943607' --lens-shift-up-ndc 0.35362795 `
  --cam-pos '-8.80743,1.59221947,-0.85825783' `
  --cam-target '-7.82478949,1.59221947,-0.67273794' --focal 21.42228976 `
  --scene-exposure-scale 16 --scale 1 --width 1920 --height 1080 --samples 256 `
  --render-frame sponza-reference.png
```

Neutral glTF mode applies its own manual exposure. Do not add the old f/32 override. The fitted dome repositions the sun within the environment rather than relighting the scene with an extra emitter. `--hdr-peak-dir` is optional: when omitted, the renderer automatically computes the rotated HDRI peak centroid. The archived image was rendered on an RTX 4060 Laptop GPU. CYBRVYBE Engine keeps the stock RNG seed, so individual grain pixels are not expected to match that archived image byte for byte.
