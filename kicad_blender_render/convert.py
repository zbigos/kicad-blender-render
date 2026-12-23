"""Mesh a KiCad STEP export into coloured triangle groups.

Faces are grouped by (copper | pcb | mask | component, colour) so that Blender can give each
group its own material. KiCad names the board bodies ``<board>_copper``, ``<board>_PCB`` and,
when exported with ``--include-soldermask``, ``<board>_soldermask``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool

from .common import Colour, GroupKey, Opaque, Parts, save_parts

try:
    from OCP.TDF import TDF_LabelSequence
except ImportError:  # older/newer OCP builds expose the sequence elsewhere
    from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence  # type: ignore[no-redef]

FALLBACK_COLOUR: Colour = (0.2, 0.2, 0.2)


class StepMesher:
    """Walks the STEP assembly tree and accumulates triangles per (group, colour)."""

    def __init__(self, path: Path, deflection: float) -> None:
        # keep the document alive: the shape and colour tools only borrow its labels
        self.doc = doc = TDocStd_Document(TCollection_ExtendedString("d"))
        reader = STEPCAFControl_Reader()
        reader.SetColorMode(True)
        reader.SetNameMode(True)
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            raise RuntimeError(f"could not read STEP file {path}")
        reader.Transfer(doc)
        self.shapes: Opaque = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        self.colours: Opaque = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
        self.deflection = deflection
        self.verts: dict[GroupKey, list[tuple[float, float, float]]] = {}
        self.tris: dict[GroupKey, list[tuple[int, int, int]]] = {}
        self.uncoloured: dict[str, int] = {}

    def name(self, label: Opaque) -> str:
        attr = TDataStd_Name()
        if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
            return str(attr.Get().ToExtString())
        return ""

    def colour(self, shape: Opaque) -> Colour | None:
        c = Quantity_Color()
        for kind in (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen):
            if self.colours.GetColor(shape, kind, c):
                return (c.Red(), c.Green(), c.Blue())
        return None

    def add_faces(self, shape: Opaque, loc: Opaque, group: str, base: Colour | None) -> None:
        explorer = TopExp_Explorer(shape, TopAbs_FACE)
        while explorer.More():
            face = TopoDS.Face(explorer.Current())
            explorer.Next()
            face_loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, face_loc)
            if tri is None:
                continue
            col = self.colour(face) or base
            if col is None:
                self.uncoloured[group] = self.uncoloured.get(group, 0) + 1
                col = FALLBACK_COLOUR
            key: GroupKey = (group, (round(col[0], 3), round(col[1], 3), round(col[2], 3)))
            verts = self.verts.setdefault(key, [])
            tris = self.tris.setdefault(key, [])
            transform = loc.Multiplied(face_loc).Transformation()
            offset = len(verts)
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(transform)
                verts.append((p.X(), p.Y(), p.Z()))
            reversed_face = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                if reversed_face:
                    b, c = c, b
                tris.append((offset + a - 1, offset + b - 1, offset + c - 1))

    def emit(self, shape: Opaque, loc: Opaque, group: str, inherited: Colour | None) -> None:
        # Colours live on the un-located prototype shape, so mesh that and move vertices after.
        BRepMesh_IncrementalMesh(shape, self.deflection, False, 0.4, True)
        explorer = TopExp_Explorer(shape, TopAbs_SOLID)
        solids = 0
        while explorer.More():
            solid = explorer.Current()
            explorer.Next()
            self.add_faces(solid, loc, group, self.colour(solid) or inherited)
            solids += 1
        if not solids:
            self.add_faces(shape, loc, group, inherited)

    def walk(self, label: Opaque, loc: Opaque, group: str, inherited: Colour | None) -> None:
        if self.shapes.IsReference_s(label):
            ref = TDF_Label()
            self.shapes.GetReferredShape_s(label, ref)
            inherited = self.colour(self.shapes.GetShape_s(label)) or inherited
            loc = loc.Multiplied(self.shapes.GetLocation_s(label))
            label = ref
        name = self.name(label)
        if name.endswith("_copper"):
            group = "copper"
        elif name.endswith("_PCB"):
            group = "pcb"
        elif name.endswith("_soldermask"):
            group = "mask"
        inherited = self.colour(self.shapes.GetShape_s(label)) or inherited
        if self.shapes.IsAssembly_s(label):
            children = TDF_LabelSequence()
            self.shapes.GetComponents_s(label, children)
            for i in range(1, children.Length() + 1):
                self.walk(children.Value(i), loc, group, inherited)
        else:
            self.emit(self.shapes.GetShape_s(label), loc, group, inherited)

    def run(self) -> Parts:
        roots = TDF_LabelSequence()
        self.shapes.GetFreeShapes(roots)
        for i in range(1, roots.Length() + 1):
            self.walk(roots.Value(i), TopLoc_Location(), "comp", None)
        return {
            key: (np.array(v, np.float32), np.array(self.tris[key], np.int32))
            for key, v in self.verts.items()
            if self.tris[key]
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", type=Path, help="STEP file exported from KiCad")
    ap.add_argument("out", type=Path, help="output mesh file (.pkl)")
    ap.add_argument("--deflection", type=float, default=0.03, help="mesh tolerance in mm")
    args = ap.parse_args()

    mesher = StepMesher(args.step, args.deflection)
    parts = mesher.run()
    save_parts(args.out, parts)
    for (group, colour), (v, t) in parts.items():
        if group != "comp":
            print(group, colour, len(t), "triangles, z", v[:, 2].min(), "to", v[:, 2].max())
    print(len(parts), "groups,", sum(len(t) for _, t in parts.values()), "triangles")
    if mesher.uncoloured:
        print("faces without a colour:", mesher.uncoloured)


if __name__ == "__main__":
    main()
