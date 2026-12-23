"""Data types and (de)serialisation shared by the pipeline stages."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import numpy.typing as npt

Opaque = Any
"""Handle from an untyped binding (OpenCascade or Blender)."""
Colour = tuple[float, float, float]
Verts = npt.NDArray[np.float32]
Tris = npt.NDArray[np.int32]
GroupKey = tuple[str, Colour]
"""(group, colour); group is ``"copper"``, ``"pcb"``, ``"mask"`` or ``"comp"``."""
Parts = dict[GroupKey, tuple[Verts, Tris]]


class Scene(TypedDict):
    """Meshes after the outer copper has been flattened into a texture."""

    parts: Parts
    bounds: tuple[float, float, float, float]
    """Board outline bounding box (x0, y0, x1, y1) in mm, KiCad STEP coordinates."""
    z_range: tuple[float, float]
    """Bottom and top surface of the PCB substrate in mm."""
    ppm: float
    """Pixels per mm of the solder-mask texture."""


def save_parts(path: Path, parts: Parts) -> None:
    with path.open("wb") as f:
        pickle.dump(parts, f)


def load_parts(path: Path) -> Parts:
    with path.open("rb") as f:
        parts: Parts = pickle.load(f)
    return parts


def save_scene(path: Path, scene: Scene) -> None:
    with path.open("wb") as f:
        pickle.dump(scene, f)


def load_scene(path: Path) -> Scene:
    with path.open("rb") as f:
        scene: Scene = pickle.load(f)
    return scene
