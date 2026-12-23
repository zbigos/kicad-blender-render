# kicad-blender-render

Render a KiCad STEP export in Blender (Cycles): woven FR4 substrate, solder-mask look with
traces showing through and exposed silver pads/vias, black matte surface, warm light.

## Install

```sh
pip install -e ".[dev]"   # numpy, opencv, cadquery-ocp, bpy; ruff + mypy for development
```

## Use

Export the board from KiCad with copper and, if your version has it, the solder mask:

```sh
kicad-cli pcb export step --subst-models --include-tracks --include-pads --include-zones \
    --include-soldermask -o board.step board.kicad_pcb
```

Then:

```sh
python -m kicad_blender_render board.step out/ --views angle top bottom --scale 0.5 --samples 16
python -m kicad_blender_render board.step out/ --device gpu --scale 1 --samples 128   # final quality
```

`--device gpu` tries OptiX, CUDA, HIP, oneAPI and Metal in that order and falls back to CPU.
It has not been tested on a real GPU yet.

The stages can also be run separately:

| Stage | Module | Output |
| --- | --- | --- |
| STEP to coloured meshes | `kicad_blender_render.convert` | `.mesh.pkl` |
| Outer copper to solder-mask texture | `kicad_blender_render.mask` | `.mask.png`, `.scene.pkl` |
| Blender scene and render | `kicad_blender_render.render` | PNGs |

## Notes

- Outer-layer copper is painted into a texture instead of rendered as geometry. Pads and vias
  show as bare metal and tracks and pours as lighter green under the mask. Which copper is
  exposed comes from the `--include-soldermask` layer. Without it the code falls back to a height
  heuristic (KiCad 10 puts tracks 5 um inside the pad plane) that does not work on KiCad 9 exports,
  where everything is one height and all copper would look like bare metal.
- Copper pours only appear if the STEP export includes zones.
- The mesher expects KiCad's body names, `<board>_copper` and `<board>_PCB`.
- Each view rebuilds the Blender scene, so views can be mixed freely in one run.

## Development

```sh
ruff format . && ruff check . && mypy kicad_blender_render
```
