"""Render a flattened KiCad scene with Blender (the ``bpy`` module).

Black matte surface, warm key light, woven-FR4 substrate with solder-mask openings.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .common import Opaque, Scene, load_scene

FloatArray = npt.NDArray[np.float64]
MASK_GREEN = (0.16, 0.46, 0.085, 1.0)  # solder mask over copper
EXPOSED_METAL = (0.72, 0.75, 0.72, 1.0)  # bare pads and vias
GPU_BACKENDS = ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL")


@dataclass(frozen=True)
class View:
    elevation: float  # degrees above the board plane
    azimuth: float  # degrees
    lens: float  # mm
    width: int
    height: int
    flip: bool = False  # turn the board over to show the bottom side
    margin: float = 1.05  # >1 leaves room around the board
    fit_board: bool = False  # make the frame's aspect ratio follow the board's


VIEWS: dict[str, View] = {
    "angle": View(48, -28, 75, 2400, 1800),
    "top": View(89.9, 0, 100, 2000, 1850, margin=1.15, fit_board=True),
    "bottom": View(89.9, 0, 100, 2000, 1850, flip=True, margin=1.15, fit_board=True),
}


@dataclass(frozen=True)
class Options:
    scale: float = 0.5  # resolution multiplier
    samples: int = 16
    gpu: bool = False
    field: Path | None = None  # emission texture from kicad_blender_render.field
    field_strength: float = 2.0
    light: float = 1.0  # multiplier on all lights
    bloom: float = 0.0  # compositor glow around bright areas, 0 = off


def make_material(
    name: str, colour: tuple[float, float, float], metal: float, rough: float
) -> Opaque:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    return mat


def floor_material() -> Opaque:
    mat = make_material("floor", (0.002, 0.002, 0.002), 0.0, 0.9)
    mat.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.12
    return mat


def weave_images(pitch: float, n: int = 128) -> tuple[FloatArray, FloatArray]:
    """Colour and height maps of a plain glass weave (one period is 2x2 crossings)."""
    y, x = np.mgrid[0:n, 0:n] / n * 2
    warp_profile = np.sin(np.pi * (x % 1)) ** 0.6
    weft_profile = np.sin(np.pi * (y % 1)) ** 0.6
    over = np.cos(np.pi * x) * np.cos(np.pi * y)
    warp = warp_profile * (0.55 + 0.45 * over)
    weft = weft_profile * (0.55 - 0.45 * over)
    warp_on_top = warp > weft
    height = np.maximum(warp, weft)
    filaments = np.where(warp_on_top, np.sin(2 * np.pi * x * 9), np.sin(2 * np.pi * y * 9))
    shade = 0.88 + 0.2 * height + 0.025 * filaments + np.where(warp_on_top, 0.04, -0.03)
    colour = np.clip(np.array([0.001, 0.13, 0.055]) * shade[..., None], 0, 1)
    return colour, height


def fr4_material(
    mask_path: Path,
    field: tuple[Path, float] | None = None,
    pitch: float = 0.75,
    n: int = 128,
) -> Opaque:
    colour, height = weave_images(pitch, n)

    def image(name: str, rgb: FloatArray, data: bool) -> Opaque:
        im = bpy.data.images.new(name, n, n, alpha=True, float_buffer=True)
        if data:
            im.colorspace_settings.name = "Non-Color"
        rgba = np.dstack([rgb, np.ones((n, n))]).astype(np.float32)
        im.pixels.foreach_set(rgba.ravel())
        im.pack()
        return im

    mat = make_material("pcb", (0, 0, 0), 0.0, 0.32)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]

    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1 / (2 * pitch),) * 3
    links.new(nodes.new("ShaderNodeTexCoord").outputs["Object"], mapping.inputs["Vector"])

    def sample(im: Opaque) -> Opaque:
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = im
        tex.projection = "BOX"
        links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        return tex.outputs["Color"]

    weave = sample(image("weave", colour, False))
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.07
    links.new(sample(image("height", np.dstack([height] * 3), True)), bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # solder-mask texture: R = copper under the mask, G = exposed metal
    mask = nodes.new("ShaderNodeTexImage")
    mask.image = bpy.data.images.load(str(mask_path))
    mask.image.colorspace_settings.name = "Non-Color"
    mask.extension = "EXTEND"
    uv_map = nodes.new("ShaderNodeUVMap")
    links.new(uv_map.outputs["UV"], mask.inputs["Vector"])
    channels = nodes.new("ShaderNodeSeparateColor")
    links.new(mask.outputs["Color"], channels.inputs["Color"])

    def blend(factor: Opaque, base: Opaque, over: tuple[float, float, float, float]) -> Opaque:
        node = nodes.new("ShaderNodeMix")
        node.data_type = "RGBA"
        links.new(factor, node.inputs[0])
        links.new(base, node.inputs[6])
        node.inputs[7].default_value = over
        return node.outputs[2]

    if field is not None:  # light emitted by the copper where the simulated field is strong
        glow = nodes.new("ShaderNodeTexImage")
        glow.image = bpy.data.images.load(str(field[0]))
        glow.image.colorspace_settings.name = "Non-Color"
        glow.extension = "EXTEND"
        links.new(uv_map.outputs["UV"], glow.inputs["Vector"])
        links.new(glow.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = field[1]

    over_copper = blend(channels.outputs["Red"], weave, MASK_GREEN)
    links.new(
        blend(channels.outputs["Green"], over_copper, EXPOSED_METAL), bsdf.inputs["Base Color"]
    )
    links.new(channels.outputs["Green"], bsdf.inputs["Metallic"])
    bsdf.inputs["Roughness"].default_value = 0.26
    return mat


def enable_gpu() -> bool:
    """Switch Cycles to the first GPU backend that has a device. Returns False if none."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in GPU_BACKENDS:
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type != "CPU"]
        if gpus:
            for d in prefs.devices:
                d.use = d.type != "CPU"
            print("using", kind, [d.name for d in gpus])
            return True
    return False


def build_scene(scene: Scene, mask_path: Path, flip: bool, opts: Options) -> tuple[Opaque, float]:
    """Fresh Blender scene with the board centred at the origin. Returns (scene, floor height)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    x0, y0, x1, y1 = scene["bounds"]
    z_lo, z_hi = scene["z_range"]
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0], np.float32)

    def place(v: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        v = v - centre
        if flip:  # half-turn about the Y axis, then back onto z = 0..thickness
            v = v * np.array([-1, 1, -1], np.float32) + np.array([0, 0, z_hi - z_lo], np.float32)
        return v

    placed = {k: place(v) for k, (v, _) in scene["parts"].items()}
    floor_z = min(float(v[:, 2].min()) for v in placed.values()) - 0.02
    field = None if opts.field is None else (opts.field, opts.field_strength)
    pcb_material = fr4_material(mask_path, field)
    side_split = (z_lo + z_hi) / 2

    for i, ((group, colour), (v, tris)) in enumerate(scene["parts"].items()):
        mesh = bpy.data.meshes.new(f"{group}{i}")
        mesh.from_pydata(placed[(group, colour)].tolist(), [], tris.tolist())
        mesh.update()
        if group == "copper":
            mat = make_material("cu", colour, 1.0, 0.3)
        elif group == "pcb":
            mat = pcb_material
        else:
            metal = max(colour) > 0.5
            mat = make_material(f"c{i}", colour, 1.0 if metal else 0.0, 0.34 if metal else 0.42)
        mesh.materials.append(mat)
        if group == "pcb":  # UVs in un-flipped board coordinates so the mask follows the board
            uv = mesh.uv_layers.new(name="UVMap").data
            p = v[tris]
            u = (p[..., 0] - x0) / (x1 - x0)
            w = (p[..., 1] - y0) / (y1 - y0)
            bottom_face = (p[..., 2].mean(1) < side_split)[:, None]
            uv.foreach_set("uv", np.dstack([(u + bottom_face) * 0.5, w]).astype(np.float32).ravel())
        sc.collection.objects.link(bpy.data.objects.new(mesh.name, mesh))

    bpy.ops.mesh.primitive_plane_add(size=5000, location=(0, 0, floor_z))
    bpy.context.object.data.materials.append(floor_material())

    world = bpy.data.worlds.new("world")
    sc.world = world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs[0].default_value = (0.8, 0.75, 0.7, 1.0)
    background.inputs[1].default_value = 0.3 * opts.light
    add_sun(sc, 38, -35, 5.0 * opts.light, 12, (1.0, 0.72, 0.46))
    add_sun(sc, -50, 40, 1.2 * opts.light, 40, (1.0, 0.86, 0.72))

    sc.render.engine = "CYCLES"
    sc.cycles.device = "GPU" if opts.gpu else "CPU"
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = 0.8
    if opts.field is not None and opts.bloom > 0:
        add_bloom(sc, opts.bloom)
    return sc, floor_z


def add_bloom(sc: Opaque, strength: float) -> None:
    """Glow around very bright pixels, via a compositor glare node."""
    if hasattr(sc.render, "compositor_device"):
        sc.render.compositor_device = "CPU"  # the GPU compositor needs a display
    if hasattr(sc, "compositing_node_group"):  # Blender 5
        tree = bpy.data.node_groups.new("bloom", "CompositorNodeTree")
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        out = tree.nodes.new("NodeGroupOutput")
        out_socket = out.inputs["Image"]
    else:
        sc.use_nodes = True
        tree = sc.node_tree
        tree.nodes.clear()
        out = tree.nodes.new("CompositorNodeComposite")
        out_socket = out.inputs["Image"]
    layers = tree.nodes.new("CompositorNodeRLayers")
    glare = tree.nodes.new("CompositorNodeGlare")
    if "Type" in glare.inputs:
        glare.inputs["Type"].default_value = "Bloom"
        glare.inputs["Threshold"].default_value = 0.9
        glare.inputs["Strength"].default_value = strength
        glare.inputs["Size"].default_value = 0.7
        glare.inputs["Quality"].default_value = "High"
    else:
        glare.glare_type = "BLOOM"
        glare.threshold = 0.6
        glare.mix = strength - 1.0
        glare.size = 8
    tree.links.new(layers.outputs["Image"], glare.inputs["Image"])
    tree.links.new(glare.outputs["Image"], out_socket)
    if hasattr(sc, "compositing_node_group"):
        sc.compositing_node_group = tree


def add_sun(
    sc: Opaque,
    rx: float,
    ry: float,
    energy: float,
    angle: float,
    colour: tuple[float, float, float],
) -> None:
    light = bpy.data.lights.new("sun", "SUN")
    light.energy = energy
    light.color = colour
    light.angle = math.radians(angle)
    obj = bpy.data.objects.new("sun", light)
    obj.rotation_euler = (math.radians(rx), math.radians(ry), 0)
    sc.collection.objects.link(obj)


def camera_distance(view: View, board_w: float, board_h: float, thickness: float) -> float:
    """Distance at which the board fits the frame for this lens and aspect ratio."""
    short_side = min(view.width, view.height) / max(view.width, view.height)
    half_long = math.atan(18.0 / view.lens)  # 36 mm sensor across the longer image side
    half_short = math.atan(18.0 * short_side / view.lens)
    half_h, half_v = (
        (half_long, half_short) if view.width >= view.height else (half_short, half_long)
    )
    if view.elevation >= 85:
        need_h, need_v = board_w / 2, board_h / 2
    else:
        radius = math.hypot(board_w, board_h) / 2
        need_h = radius
        need_v = radius * math.sin(math.radians(view.elevation)) + 2 * thickness + 0.1 * radius
    return view.margin * max(need_h / math.tan(half_h), need_v / math.tan(half_v))


def render_view(scene: Scene, mask_path: Path, view: View, out: Path, opts: Options) -> None:
    sc, _ = build_scene(scene, mask_path, view.flip, opts)
    x0, y0, x1, y1 = scene["bounds"]
    if view.fit_board:  # 15 % of room on the long side is already in the margin
        aspect = min(max((y1 - y0) / (x1 - x0), 0.4), 1.25)
        view = replace(view, height=round(view.width * aspect * 1.15))
    z_lo, z_hi = scene["z_range"]
    dist = camera_distance(view, x1 - x0, y1 - y0, z_hi - z_lo)
    el, az = math.radians(view.elevation), math.radians(view.azimuth)
    pos = Vector((math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el))) * dist

    cam_data = bpy.data.cameras.new("cam")
    cam_data.clip_end = 10 * dist
    cam_data.lens = view.lens
    cam = bpy.data.objects.new("cam", cam_data)
    cam.location = pos
    cam.rotation_euler = (-pos).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam

    sc.render.resolution_x = int(view.width * opts.scale)
    sc.render.resolution_y = int(view.height * opts.scale)
    sc.cycles.samples = opts.samples
    sc.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", type=Path, help="scene file from kicad_blender_render.mask")
    ap.add_argument("mask", type=Path, help="solder-mask texture from kicad_blender_render.mask")
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--views", nargs="+", choices=sorted(VIEWS), default=["angle", "top"])
    ap.add_argument("--prefix", default="board", help="output file name prefix")
    ap.add_argument("--scale", type=float, default=0.5, help="resolution multiplier")
    ap.add_argument("--samples", type=int, default=16, help="Cycles samples per pixel")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument(
        "--field-textures",
        nargs="+",
        type=Path,
        default=[],
        help="emission textures from kicad_blender_render.field; one render per view and texture",
    )
    ap.add_argument("--field-strength", type=float, default=2.0, help="emission strength")
    ap.add_argument("--light", type=float, default=1.0, help="multiplier on all lights")
    ap.add_argument("--bloom", type=float, default=0.8, help="glow around the field, 0 = off")
    args = ap.parse_args()

    gpu = args.device == "gpu" and enable_gpu()
    if args.device == "gpu" and not gpu:
        print("no GPU backend found, falling back to CPU")
    scene = load_scene(args.scene)
    args.outdir.mkdir(parents=True, exist_ok=True)
    textures: list[Path | None] = [t.resolve() for t in args.field_textures] or [None]
    for name in args.views:
        for texture in textures:
            suffix = "" if texture is None else f"_{texture.stem.removeprefix('field_')}"
            opts = Options(
                args.scale,
                args.samples,
                gpu,
                texture,
                args.field_strength,
                args.light,
                args.bloom,
            )
            out = args.outdir / f"{args.prefix}_{name}{suffix}.png"
            render_view(scene, args.mask.resolve(), VIEWS[name], out, opts)


if __name__ == "__main__":
    main()
