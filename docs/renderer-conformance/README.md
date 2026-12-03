# Renderer conformance

Use the offline Reference mode as a numerical test, not a guarantee that two renderers share a BSDF, spectral response or display transform. The Aether patch is based on `fe943c2fdec9ddb9274dd7d47c2da8cded9efa3d`.

![Actual path-traced transport comparisons for six controlled fixtures](paired-light-transport.png)

The figure uses native Aether Vulkan RGB and CYBR LIGHT CPU spectral renders of independently generated test scenes. Within each panel, geometry, camera, emitter and the display transform are matched; exposures vary across different fixtures. This is not a performance comparison.

- In opt-in neutral glTF tests, authored emission is preserved and injected daylight is disabled.
- Offline Reference does not clip path samples or run the realtime SVGF pipeline. `--linear-pfm` captures its scene-linear RGB accumulation before tone mapping. Realtime retains its existing clamp.
- The matching emitter-off and removed-bounce fixtures are black. The indirect-only surface measured 0.004240 relative radiance in Aether (independent expected 0.004259). The clear slab measured 92.291% transfer in Aether versus 92.308% near-normal Fresnel expectation. These checks do not establish general equivalence for full scenes or complex dielectrics.
- The matched Sponza work uses separately sourced Intel New Sponza and the Colorful Curtains add-on. No Intel scene bytes, textures, or renders are redistributed here. A patched Zorah experiment recovered directional light on the floor without raising shade luminance. The exact same camera revisited in a real motion capture still shows about 21/255 of darkening on a shaded floor region, present before and after the experimental light patch. This remains an open temporal regression, not a finished match. The full Intel Jungle Ruins composition and motion are not validated by these figures or by the existing power-of-two/texture budget controls.

## Reproduce the independent matte probe

Build Aether with the normal CMake/Vulkan settings. From the checkout on Windows:

```powershell
pwsh -File tests/renderer-conformance/run-aether.ps1 -Checkout . -AetherExe <built-executable> -Output <scratch-output>
```

The probe renders three levels (emitter off, normal, and above the old clamp). It compares a central 9 × 9 patch against deterministic area integration. Output is relative linear radiance, not lux. NumPy is required. To score any matching Aether PFM independently:

```sh
python tests/renderer-conformance/matte_probe.py verify <frame.pfm> --model aether_direct --strength 4
python tests/renderer-conformance/compile_shaders.py shaders
```

The second command is a Linux Vulkan 1.3 SPIR-V smoke test requiring a system shaderc library. It does not launch rendering. Aether's rough dielectric and CYBR LIGHT's Lambert/spectral test profiles use separate oracles; do not compare native PNG code values numerically.
