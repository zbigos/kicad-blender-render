"""Paint openEMS field frames onto the copper as an emission texture.

Input is a ``<net>.npz`` written by kicad-openEMS-tools with ``fields: true``: the vertical
electric field Ez under each signal layer over time, as int8 plus a scale per layer. One frame
is placed on the board, multiplied by the copper of the solder-mask texture so that only
traces, pads and pours glow, and written as a 16-bit PNG with the same layout as the mask:
top side in the left half, bottom side in the right half. Positive field is orange, negative
is blue. Brightness is relative to the strongest field in the whole file, so a weakly excited
layer stays dark.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from .common import load_scene

FloatArray = npt.NDArray[np.float32]
POSITIVE = np.array([1.0, 0.42, 0.06], np.float32)  # RGB
NEGATIVE = np.array([0.08, 0.55, 1.0], np.float32)
# Which side of the board each simulated layer is on, and the sign that makes polarity
# comparable: openEMS records B.Cu with its plane above it, so its sign is flipped.
LAYERS = {"F.Cu": (True, 1.0), "B.Cu": (False, -1.0)}


@dataclass(frozen=True)
class Fields:
    layers: dict[str, FloatArray]  # name -> [time, y, x] in V/m, rows top of board first
    x_mm: tuple[float, float]  # KiCad board coordinates of the frame edges
    y_mm: tuple[float, float]
    time_ps: FloatArray

    @property
    def frames(self) -> int:
        return min(len(a) for a in self.layers.values())


def load_fields(path: Path) -> Fields:
    data = np.load(path)
    layers: dict[str, FloatArray] = {}
    for name, (_, sign) in LAYERS.items():
        if name in data.files:
            layers[name] = sign * data[name].astype(np.float32) * float(data[f"{name}.scale"])
    if not layers:
        raise ValueError(f"{path} has none of {sorted(LAYERS)}; was it made with `fields: true`?")
    first = next(iter(layers))
    x, y = data["x_mm"], data["y_mm"]
    return Fields(
        layers, (float(x[0]), float(x[1])), (float(y[0]), float(y[1])), data[f"{first}.time_ps"]
    )


def peak_frame(fields: Fields) -> int:
    """Frame where the total field magnitude over all layers is greatest."""
    n = fields.frames
    energy = sum(np.abs(a[:n]).sum((1, 2)) for a in fields.layers.values())
    return int(np.argmax(energy))


def compose(
    fields: Fields,
    frame: int,
    bounds: tuple[float, float, float, float],
    ppm: float,
    copper: npt.NDArray[np.uint8],
    gain: float,
) -> npt.NDArray[np.uint16]:
    """RGB emission texture for one frame. ``copper`` is the mask texture's red channel."""
    x0, _, _, y1 = bounds
    height, double_width = copper.shape
    width = double_width // 2
    norm = max(float(np.abs(a).max()) for a in fields.layers.values()) or 1.0
    # board coordinates are KiCad's with y negated; file row 0 is the top (largest y)
    left = round((fields.x_mm[0] - x0) * ppm)
    top = round((y1 + fields.y_mm[0]) * ppm)
    size = (
        round((fields.x_mm[1] - fields.x_mm[0]) * ppm),
        round((fields.y_mm[1] - fields.y_mm[0]) * ppm),
    )
    out = np.zeros((height, double_width, 3), np.float32)
    for name, a in fields.layers.items():
        top_side = LAYERS[name][0]
        placed = np.zeros((height, width), np.float32)
        patch = cv2.resize(a[frame], size, interpolation=cv2.INTER_LINEAR)
        r0, c0 = max(top, 0), max(left, 0)
        r1, c1 = min(top + size[1], height), min(left + size[0], width)
        placed[r0:r1, c0:c1] = patch[r0 - top : r1 - top, c0 - left : c1 - left]
        level = np.clip(gain * placed / norm, -1, 1)
        glow = (
            np.clip(level, 0, 1)[..., None] * POSITIVE + np.clip(-level, 0, 1)[..., None] * NEGATIVE
        )
        cols = slice(0, width) if top_side else slice(width, double_width)
        out[:, cols] += glow * (copper[:, cols, None] / 255.0)
    return np.round(np.clip(out, 0, 1) * 65535).astype(np.uint16)


def write_frames(
    scene_path: Path,
    mask_path: Path,
    npz_path: Path,
    out_dir: Path,
    frames: list[str],
    gain: float,
) -> list[Path]:
    scene = load_scene(scene_path)
    mask = cv2.imread(str(mask_path))
    if mask is None:
        raise FileNotFoundError(mask_path)
    copper: npt.NDArray[np.uint8] = np.ascontiguousarray(
        mask[..., 2]
    )  # the mask is stored as B=0, G=exposed, R=copper
    fields = load_fields(npz_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for token in frames:
        k = peak_frame(fields) if token == "peak" else int(token)
        if not 0 <= k < fields.frames:
            raise ValueError(f"frame {k} is outside 0..{fields.frames - 1}")
        rgb = compose(fields, k, scene["bounds"], scene["ppm"], copper, gain)
        path = out_dir / f"field_{npz_path.stem}_f{k:03d}.png"
        cv2.imwrite(str(path), rgb[..., ::-1])  # OpenCV wants BGR
        print(f"{path.name}: frame {k} at {fields.time_ps[k]:.0f} ps")
        written.append(path)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", type=Path, help="scene file from kicad_blender_render.mask")
    ap.add_argument("mask", type=Path, help="solder-mask texture from kicad_blender_render.mask")
    ap.add_argument("fields", type=Path, help="<net>.npz from kicad-openEMS-tools")
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--frames", nargs="+", default=["peak"], help="frame numbers, or 'peak'")
    ap.add_argument("--gain", type=float, default=3.0, help="brightness multiplier")
    args = ap.parse_args()
    write_frames(args.scene, args.mask, args.fields, args.outdir, args.frames, args.gain)


if __name__ == "__main__":
    main()
