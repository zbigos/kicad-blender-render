"""``python -m kicad_blender_render board.step outdir``: STEP to rendered PNGs in one go."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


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
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = args.step.stem
    mesh, scene, mask = (
        args.outdir / f"{stem}{ext}" for ext in (".mesh.pkl", ".scene.pkl", ".mask.png")
    )
    # separate processes: OCP and bpy should not share an interpreter
    run("convert", args.step, mesh)
    run("mask", mesh, mask, scene)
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
    )


if __name__ == "__main__":
    main()
