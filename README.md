# kicad-blender-render

![Arduino UNO rendered from its KiCad design](docs/img/arduino_uno.png)

<sub>[sabogalc/KiCad-Arduino-Boards](https://github.com/sabogalc/KiCad-Arduino-Boards) Arduino UNO
(WTFPL), exported with `kicad-cli` and rendered with `--views angle`.</sub>

Render a KiCad STEP export in Blender (Cycles): solder-mask green board with traces showing
through and exposed silver pads and vias, black matte surface, warm light.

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

![Arduino UNO rendered from its KiCad design](docs/img/arduino_uno.png)

<sub>Example: the Arduino UNO from [sabogalc/KiCad-Arduino-Boards](https://github.com/sabogalc/KiCad-Arduino-Boards)
(WTFPL), exported with the `kicad-cli` command above and rendered with `--views angle`
(CPU, 48 samples).</sub>

### Field overlay

The renderer can show the output of [kicad-openEMS-tools](https://github.com/zbigos/kicad-openEMS-tools)
(a `<net>.npz` from a run with `fields: true`). The simulated field is painted onto the copper, so
traces glow where the field under them is strong. Orange is positive, blue is negative.

![Field on a differential pair at the strongest frame](docs/img/field_peak.png)

Rendering a run of frames gives the signal travelling along the traces (draft quality, CPU):

![Pulse travelling along a trace pair](docs/img/field_flow.gif)

<sub>Both from the `blender_demo` board in kicad-openEMS-tools, net A, with
`--light 0.15 --field-strength 10 --bloom 0.35`. The GIF is frames 24 to 80, about 0.3 to 1.0 ns
of simulated time. Turn a frame sequence into a video with
`ffmpeg -framerate 15 -pattern_type glob -i 'out/*_f*.png' -pix_fmt yuv420p flow.mp4`.</sub>

```sh
python -m kicad_blender_render blender_demo.step out/ --views top angle \
    --field results/A.npz --frames peak 30 44 58
```

One render is made per view and frame, named like `blender_demo_top_A_f044.png`. `peak` is the
frame with the largest total field. Brightness is relative to the strongest field in the whole
file, so a weakly excited layer (for example B.Cu while a top trace is driven) stays dark.
`--gain` (default 3) scales it and `--field-strength` (default 2) is the emission strength in Blender.
`--light` scales all the lights and `--bloom` adds glow around the bright copper (0 turns it off).
For a dark board with glowing traces try `--light 0.15 --field-strength 10 --bloom 0.35`.
Only `F.Cu` and `B.Cu` are drawn, on the top and bottom side of the board. Use the `bottom` view
for B.Cu. The board must be exported from KiCad with the same coordinates the simulation used.

The stages can also be run separately:

| Stage | Module | Output |
| --- | --- | --- |
| STEP to coloured meshes | `kicad_blender_render.convert` | `.mesh.pkl` |
| Outer copper to solder-mask texture | `kicad_blender_render.mask` | `.mask.png`, `.scene.pkl` |
| openEMS field frame to emission texture | `kicad_blender_render.field` | `field_<net>_f<frame>.png` |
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
