"""``python -m kicad_blender_render board.step outdir``: STEP to rendered PNGs in one go."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .field import write_frames


def run(module: str, *args: str | Path) -> None:
    subprocess.run(
        [sys.executable, "-m", f"kicad_blender_render.{module}", *map(str, args)], check=True
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--views", nargs="+", default=["angle", "top", "bottom"])
    ap.add_argument("--scale", default="0.5")
    ap.add_argument("--samples", default="16")
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--field", type=Path, help="<net>.npz from kicad-openEMS-tools (fields: true)")
    ap.add_argument("--frames", nargs="+", default=["peak"], help="field frames, or 'peak'")
    ap.add_argument("--gain", default="3", help="field brightness multiplier")
    ap.add_argument("--field-strength", default="2", help="emission strength in Blender")
    ap.add_argument("--light", default="1", help="multiplier on all lights")
    ap.add_argument("--bloom", default="0.8", help="glow around the field, 0 = off")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = args.step.stem
    mesh, scene, mask = (
        args.outdir / f"{stem}{ext}" for ext in (".mesh.pkl", ".scene.pkl", ".mask.png")
    )
    # separate processes: OCP and bpy should not share an interpreter
    run("convert", args.step, mesh)
    run("mask", mesh, mask, scene)
    textures: list[Path] = []
    if args.field:  # numpy and OpenCV only, so safe to run in this process
        textures = write_frames(scene, mask, args.field, args.outdir, args.frames, float(args.gain))
    extra: list[str | Path] = ["--field-textures", *textures] if textures else []
    run(
        "render",
        scene,
        mask,
        args.outdir,
        "--prefix",
        stem,
        "--views",
        *args.views,
        "--scale",
        args.scale,
        "--samples",
        args.samples,
        "--device",
        args.device,
        "--field-strength",
        args.field_strength,
        "--light",
        args.light,
        "--bloom",
        args.bloom,
        *extra,
    )


if __name__ == "__main__":
    main()
