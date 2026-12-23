"""Flatten the outer copper layers into a solder-mask texture.

KiCad exports copper as real 3D bodies. Rendering tracks as geometry 35 um proud of the board
looks like bare copper, so instead the outer-layer copper is rasterised into a texture the PCB
material uses as solder-mask openings, and the flat copper triangles are dropped from the mesh.

The texture holds the top side in its left half and the bottom side in its right half.
Channels: R = any copper (shows through the mask), G = exposed metal (pads and vias).

Exposed metal comes from the real solder-mask layer if the STEP was exported with
``--include-soldermask``. Otherwise it falls back to a height heuristic that only holds for
newer KiCad exports (pads on the outermost plane, tracks and zones 5 um inside it).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from .common import Scene, Tris, Verts, load_parts, save_scene

SUPERSAMPLE = 2
SHIFT = 4  # fillConvexPoly sub-pixel bits
TRACK_INSET = 0.005  # mm: KiCad puts tracks this far inside the pad plane
FACE_TOL = 0.002
MAX_SIDE_PX = 4096
MAX_PPM = 200.0

Mask = npt.NDArray[np.uint8]


def rasterise(xy: npt.NDArray[np.int32], tris: Tris, shape: tuple[int, int]) -> Mask:
    canvas: Mask = np.zeros(shape, np.uint8)
    for tri in xy[tris]:
        cv2.fillConvexPoly(canvas, tri, 255, cv2.LINE_8, SHIFT)
    return canvas


def flatten(parts_path: Path, mask_out: Path, scene_out: Path, ppm: float | None = None) -> Scene:
    parts = load_parts(parts_path)
    boards = [v for (g, _), (v, _) in parts.items() if g == "pcb"]
    # a STEP of a single module or part has no PCB body: frame whatever there is, skip the texture
    outline = np.concatenate(boards or [v for v, _ in parts.values()])
    x0, y0 = (float(a) for a in outline[:, :2].min(0))
    x1, y1 = (float(a) for a in outline[:, :2].max(0))
    z_lo, z_hi = float(outline[:, 2].min()), float(outline[:, 2].max())
    copper_keys = [k for k in parts if k[0] == "copper"]
    if not boards or not copper_keys:
        cv2.imwrite(str(mask_out), np.zeros((1, 2, 3), np.uint8))
        blank: Scene = {
            "parts": {k: b for k, b in parts.items() if k[0] != "mask"},
            "bounds": (x0, y0, x1, y1),
            "z_range": (z_lo, z_hi),
            "ppm": 1.0,
        }
        save_scene(scene_out, blank)
        return blank
    if ppm is None:
        ppm = min(MAX_PPM, MAX_SIDE_PX / max(x1 - x0, y1 - y0))
    width, height = int((x1 - x0) * ppm), int((y1 - y0) * ppm)

    copper_key = copper_keys[0]
    v, t = parts[copper_key]
    z = v[:, 2][t]
    top = (z > z_hi - 0.01).all(1)
    bottom = (z < z_lo + 0.005).all(1)
    big_shape = (height * SUPERSAMPLE, width * SUPERSAMPLE)

    def to_pixels(verts: Verts) -> npt.NDArray[np.int32]:
        scaled = (verts[:, :2] - (x0, y0)) * ppm * SUPERSAMPLE * (1 << SHIFT)
        return np.round(scaled).astype(np.int32)

    xy = to_pixels(v)
    mid = (z_lo + z_hi) / 2
    mask_bodies = [body for (g, _), body in parts.items() if g == "mask"]

    def mask_cover(top_side: bool) -> Mask | None:
        """Solder mask on one side as a raster, or None if the STEP has no mask layer."""
        if not mask_bodies:
            return None
        canvas: Mask = np.zeros(big_shape, np.uint8)
        for mv, mt in mask_bodies:
            mz = mv[:, 2][mt]
            flat = np.ptp(mz, axis=1) < FACE_TOL
            side = (mz.mean(1) > mid) == top_side
            canvas |= rasterise(to_pixels(mv), mt[flat & side], big_shape)
        return canvas

    sides: list[Mask] = []
    for top_side, face, level, inset in (
        (True, top, float(v[:, 2].max()), -TRACK_INSET),
        (False, bottom, float(v[:, 2].min()), TRACK_INSET),
    ):

        def at(lv: float, face: npt.NDArray[np.bool_] = face) -> Tris:
            return t[face & (np.abs(z - lv) < FACE_TOL).all(1)]

        pads = rasterise(xy, at(level), big_shape)
        tracks = rasterise(xy, at(level + inset), big_shape)
        copper = pads | tracks
        cover = mask_cover(top_side)
        if cover is not None:
            pads = copper & ~cover  # copper not under mask
            print(f"mask covers {100 * (cover > 0).mean():.1f}% of the board bounds")
        small = [
            cv2.resize(a, (width, height), interpolation=cv2.INTER_AREA)
            for a in (np.zeros_like(copper), pads, copper)  # B, G, R after the merge below
        ]
        merged: Mask = np.ascontiguousarray(cv2.merge(small)[::-1])  # rows run bottom-up in Blender
        sides.append(merged)
        print(f"copper coverage {100 * (copper > 0).mean():.1f}%")
    cv2.imwrite(str(mask_out), np.hstack(sides))

    flat_parts = {k: body for k, body in parts.items() if k[0] != "mask"}
    flat_parts[copper_key] = (v, t[~(top | bottom)])
    scene: Scene = {
        "parts": flat_parts,
        "bounds": (x0, y0, x1, y1),
        "z_range": (z_lo, z_hi),
        "ppm": ppm,
    }
    save_scene(scene_out, scene)
    return scene


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parts", type=Path, help="mesh file from kicad_blender_render.convert")
    ap.add_argument("mask", type=Path, help="output solder-mask texture (.png)")
    ap.add_argument("scene", type=Path, help="output scene file (.pkl) for the renderer")
    ap.add_argument("--ppm", type=float, default=None, help="texture pixels per mm")
    args = ap.parse_args()
    flatten(args.parts, args.mask, args.scene, args.ppm)


if __name__ == "__main__":
    main()
