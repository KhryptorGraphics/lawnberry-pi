"""W4 synthetic data generator (Isaac Sim, on either GPU machine).

    python3 -m gpu_host run synthetic-pictures -- scripts/isaacsim-headless.sh \
        workshop/isaac_sdg.py \
        --assets workshop/sdg_assets.generated.json --out /data/sdg/<version> --frames 500 --seed 1

A targeted run, which is what the two classes that matter need (26 classes over 1-8 objects a
frame rarely draws a given pair, and the camera's +-25 degree lens drops half of a +-50 degree
spawn arc):

    python3 -m gpu_host run synthetic-pictures -- scripts/isaacsim-headless.sh \
        workshop/isaac_sdg.py \
        --assets workshop/sdg_assets.generated.json --out /data/sdg/trash_stump \
        --frames 400 --classes trash,stump --min-distance 2.5 --max-distance 8.0 \
        --max-bearing 20

Measured on the Thor (driver 595.113, Isaac 6.1.0-rc.26 arm64). Two findings decide the batch:
the spawn window, and the label mode.
- The window: 10 frames at 0.8-15 m / +-50 degrees labelled 5 instances, all in one frame;
  the same classes at 2.5-8 m / +-20 degrees labelled every spawned object.
- The mode: ``--labels idpass`` is the one that works over many frames. The native annotators
  returned data for the first frame only and nothing after it (4 frames, 0 labels), while the
  ID pass labelled 6/6, 7/8, 3/3, 1/1 in the same window. The ID pass costs ~2.5 s/frame more,
  ~12 s/frame total.

``--assets`` is ``workshop/sdg_assets.json`` or the Objaverse-merged config from
``workshop.build_assets_json``; ``/data`` is the data folder, on both machines (the launcher).
Hose and sprinkler-head instances are also generated procedurally (``PROCEDURAL``).

Per frame:
1. Randomise: sun elevation/azimuth (time of day), sky intensity, ground tint,
   which classes appear, their count, distance, bearing, yaw and scale, and the
   mower camera's yaw and pitch.
2. Beauty pass: RT 2.0 RGB averaged over ``--accum`` frames (on the V100 there is
   no DLSS/NGX, so averaging is the denoiser), or ``--renderer PathTracing`` at ``--spp``
   (it crashes on the V100).
3. Labels. ``idpass`` (default, see ``workshop/idpass.py``): every labelled instance gets a
   flat emissive ID material; lights, GI, mesh lights, AA, auto-exposure and tonemapping are
   off. ``native``: Replicator ``bounding_box_2d_tight`` and ``instance_id_segmentation`` of
   the beauty render (``idpass.native_boxes``); neither machine has them for more than one
   frame. Both give exact visible (occlusion-aware) boxes.
4. Write ``images/NNNNNN.jpg``, YOLO ``labels/NNNNNN.txt`` (class index =
   ``workshop.classes``), and ``manifest.json`` with per-class instance counts.

Camera geometry approximates the mower's front camera (height ``--cam-height``,
looking ahead and slightly down). Replace with the measured mount when W3 lands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

from workshop.sdg_target import distance_limits, select_classes

ap = argparse.ArgumentParser()
ap.add_argument("--assets", required=True, help="JSON: class name -> list of USD paths/URLs")
ap.add_argument("--out", required=True)
ap.add_argument("--frames", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--accum", type=int, default=16, help="beauty frames averaged per image")
ap.add_argument("--max-objects", type=int, default=8)
ap.add_argument(
    "--classes",
    default=None,
    help="comma-separated classes to spawn (default: every known class). A targeted run "
    "needs this: 26 classes over a handful of objects per frame rarely draws the two you "
    "want, which looks like a spawner failure.",
)
ap.add_argument(
    "--min-distance",
    type=float,
    default=0.8,
    help="nearest spawn distance in metres",
)
ap.add_argument(
    "--max-bearing",
    type=float,
    default=50.0,
    help="half-width in degrees of the spawn arc around the camera heading. The lens "
    "sees about +-25 degrees horizontally, so the default half-wastes every frame on "
    "objects that cannot be in it; a targeted run wants 20.",
)
ap.add_argument(
    "--max-distance",
    type=float,
    default=15.0,
    help="furthest spawn distance in metres. The camera is 0.8 m up looking 5-20 degrees "
    "down, so anything past ~6 m is a few pixels on the horizon and the annotator drops "
    "it: a small class needs a shorter window to be labelled at all.",
)
ap.add_argument("--cam-height", type=float, default=0.8)
ap.add_argument("--save-id", action="store_true", help="also write raw ID-pass images (debug)")
ap.add_argument(
    "--dump-stage",
    action="store_true",
    help="after the first frame, print every prim under /World with the material it renders "
    "with, so a leaked ID binding can be named instead of guessed",
)
ap.add_argument(
    "--labels",
    choices=("native", "idpass", "both"),
    default="idpass",
    help="idpass: emissive ID pass; native: Replicator annotators (sm_75+, i.e. not the V100; "
    "on the Thor for the first frame only); both: native labels/ plus ID-pass labels_idpass/ for "
    "comparison",
)
ap.add_argument(
    "--renderer", choices=("RealTimePathTracing", "PathTracing"), default="RealTimePathTracing"
)
ap.add_argument(
    "--cover-all",
    action="store_true",
    help="deterministic coverage run: one object per frame, cycling --classes in order, so a "
    "34-class set is exercised in 34 frames instead of sampled with replacement",
)
ap.add_argument("--spp", type=int, default=64, help="PathTracing samples per pixel")
ap.add_argument(
    "--local-assets",
    action="store_true",
    help="use the local Isaac asset pack under /data; files it lacks still come from S3",
)
args = ap.parse_args()
#: Advanced once per frame by a ``--cover-all`` run.
_COVER_CURSOR = [0]


def in_data(path: str) -> str:
    """``/data/...`` as this machine has it: a mount in the container, ``LB_DATA`` without one."""
    root = os.environ.get("LB_DATA", "/data")
    return root + path.removeprefix("/data") if path.startswith("/data/") else path


args.out = in_data(args.out)
LOCAL_ASSETS = in_data("/data/isaac-assets/6.0")  # must not contain /Isaac/
# Isaac Sim 6.0.0's default (S3) asset root, the fallback for files the local pack lacks.
S3_ASSETS = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0"
# PathTracing: Replicator renders totalSpp // spp subframes per captured step (measured ~20 ms
# overhead each), and RTX clamps spp per subframe to /rtx/pathtracing/clampSpp (default 64).
PT_SUBFRAME_SPP = min(args.spp, 64)
if args.renderer == "PathTracing" and args.spp % PT_SUBFRAME_SPP:
    ap.error(f"--spp must be a multiple of {PT_SUBFRAME_SPP}")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp(
    {
        "headless": True,
        "width": args.width,
        "height": args.height,
        # Set at launch: a runtime /rtx/rendermode switch was once silently ignored (the setting
        # read PathTracing, the frames were RT 2.0).
        "renderer": args.renderer,
        "samples_per_pixel_per_frame": PT_SUBFRAME_SPP,
        # V100 has no RT cores: RTX skips "non-RTX" GPUs unless told otherwise.
        "extra_args": ["--/renderer/gpuEnumeration/rtxRequired=false"]
        + ([f"--/persistent/isaac/asset_root/default={LOCAL_ASSETS}"] if args.local_assets else []),
    }
)

import carb.settings  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
import warp as wp  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

sys.path.insert(0, os.getcwd())
from workshop import idpass  # noqa: E402
from workshop.classes import NAMES  # noqa: E402

rng = random.Random(args.seed)
settings = carb.settings.get_settings()
stage = omni.usd.get_context().get_stage()
assets_root = get_assets_root_path()
asset_cfg: dict[str, list[str]] = json.load(open(args.assets))
unknown = sorted(set(asset_cfg) - set(NAMES))
if unknown:
    raise SystemExit(f"asset config has classes not in workshop.classes: {unknown}")
asset_cfg = {k: v for k, v in asset_cfg.items() if v}


remote_root = S3_ASSETS if args.local_assets else assets_root
ASSETS_BASE = remote_root.rsplit("/Isaac/", 1)[0]  # .../Assets
_asset_frame: dict[str, tuple[float, str]] = {}
_resolved: dict[str, str] = {}
asset_sources = {"local": 0, "s3": 0}  # distinct asset files used, by where they resolved


def resolve(path: str) -> str:
    """``/Isaac/...`` is relative to the Isaac assets root; other ``/...`` to Assets/.

    URLs and ``/workspace`` (repo mount) pass through, ``/data`` is the data folder. With
    ``--local-assets`` a file present in the local pack (``Isaac/``, or ``NVIDIA/Assets/`` for
    the rest) is used from there; anything it lacks (ArchVis, Vegetation) falls back to S3.
    """
    if "://" in path or path.startswith(("/workspace/", "/data/")):
        return in_data(path)
    if path not in _resolved:
        isaac = path.startswith("/Isaac/")
        local = LOCAL_ASSETS + (path if isaac else "/NVIDIA/Assets" + path)
        if args.local_assets and os.path.exists(local):
            _resolved[path] = local
            asset_sources["local"] += 1
        else:
            _resolved[path] = remote_root + path if isaac else ASSETS_BASE + path
            asset_sources["s3"] += 1
    return _resolved[path]


def asset_frame(url: str) -> tuple[float, str]:
    """(metersPerUnit, upAxis) of an asset; ArchVis/Vegetation assets are cm and often Y-up."""
    if url not in _asset_frame:
        s = Usd.Stage.Open(url, load=Usd.Stage.LoadNone)
        _asset_frame[url] = (UsdGeom.GetStageMetersPerUnit(s), UsdGeom.GetStageUpAxis(s))
    return _asset_frame[url]


# ---- static scene ---------------------------------------------------------
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
UsdGeom.Xform.Define(stage, "/World")
ground = UsdGeom.Mesh.Define(stage, "/World/Ground")
S = 60.0
ground.CreatePointsAttr([(-S, -S, 0), (S, -S, 0), (S, S, 0), (-S, S, 0)])
ground.CreateFaceVertexCountsAttr([4])
ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateAngleAttr(0.53)
sun_xf = UsdGeom.Xformable(sun).AddRotateXYZOp()

cam = UsdGeom.Camera.Define(stage, "/World/MowerCam")
cam.CreateFocalLengthAttr(18.0)  # wide FOV, roughly a 120-degree mower camera on 36 mm aperture
cam.CreateClippingRangeAttr((0.05, 500.0))
cam_xf = UsdGeom.Xformable(cam).AddTransformOp()
rp = rep.create.render_product(str(cam.GetPath()), (args.width, args.height))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
rgb.attach(rp)
if args.labels != "idpass":
    # Measured in Isaac Sim 6.0 with prims rebuilt every frame: instance_segmentation keeps
    # only frame 0's instances, so visible-pixel counts come from the per-mesh ids instead.
    tight = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight")
    inst = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
    tight.attach(rp)
    inst.attach(rp)


def pt_spp(per_subframe: int, total: int) -> None:
    settings.set_int("/rtx/pathtracing/spp", per_subframe)
    settings.set_int("/rtx/pathtracing/totalSpp", total)


if args.renderer == "PathTracing":
    pt_spp(1, 1)
    for _ in range(10):  # measured: without this the first PT frame comes out black
        rep.orchestrator.step(rt_subframes=1)

F3, C3, B = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Color3f, Sdf.ValueTypeNames.Bool


def omnipbr(mpath: str, inputs: dict) -> tuple[UsdShade.Material, UsdShade.Shader]:
    mat = UsdShade.Material.Define(stage, mpath)
    sh = UsdShade.Shader.Define(stage, mpath + "/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset("OmniPBR.mdl", "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    for name, (vtype, value) in inputs.items():
        sh.CreateInput(name, vtype).Set(value)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat, sh


# Rough grass-coloured ground; colour randomised per frame.
ground_material, ground_shader = omnipbr(
    "/World/Looks/Ground",
    {
        "diffuse_color_constant": (C3, (0.2, 0.35, 0.1)),
        "reflection_roughness_constant": (F3, 0.95),
        "specular_level": (F3, 0.1),
    },
)
UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(ground_material)

# ID-pass materials are created once per palette id and reused across frames.
_id_materials: dict[int, UsdShade.Material] = {}


def id_material(iid: int) -> UsdShade.Material:
    if iid not in _id_materials:
        _id_materials[iid], _ = omnipbr(
            f"/World/IdLooks/id_{iid}",
            {
                "diffuse_color_constant": (C3, (0.0, 0.0, 0.0)),
                "specular_level": (F3, 0.0),
                "reflection_roughness_constant": (F3, 1.0),
                "metallic_constant": (F3, 0.0),
                "enable_emission": (B, True),
                "emissive_color": (C3, idpass.id_to_emissive(iid)),
                "emissive_intensity": (F3, idpass.EMISSIVE_INTENSITY),
            },
        )
    return _id_materials[iid]


ID_SETTINGS = {
    "/rtx/post/tonemap/op": 0,
    "/rtx/post/histogram/enabled": False,
    "/rtx/post/aa/op": 0,
    "/rtx/indirectDiffuse/enabled": False,
    "/rtx/reflections/enabled": False,
    "/rtx/translucency/enabled": False,
    "/rtx/ambientOcclusion/enabled": False,
    "/rtx/directLighting/enabled": False,
    "/rtx/sceneDb/ambientLightIntensity": 0.0,
    "/rtx-transient/meshlights/forceDisable": True,
    "/rtx/post/lensFlares/enabled": False,
    "/rtx/post/motionblur/enabled": False,
    "/rtx/post/dof/enabled": False,
}
if args.renderer == "PathTracing":
    ID_SETTINGS["/rtx/rendermode"] = "RealTimePathTracing"  # the ID pass is calibrated in RT 2.0
BEAUTY_SETTINGS = {k: settings.get(k) for k in ID_SETTINGS}


def apply(values: dict) -> None:
    for k, v in values.items():
        if v is not None:
            settings.set(k, v)


# ---- procedural classes ------------------------------------------------------
# Objaverse has only two hoses and two sprinklers; these build randomised USD
# geometry (metres, Z-up) under ``<obj>/asset`` instead of referencing a file.
# The structures below (house..dropoff) have no asset in any config at all — see
# PROCEDURAL at the end of this block.
def _torus_mesh(path: str, major: float, minor: float, nu: int = 48, nv: int = 12) -> UsdGeom.Mesh:
    """Torus lying in the XY plane, centred on the origin, as a quad mesh."""
    pts, idx = [], []
    for i in range(nu):
        u = 2 * math.pi * i / nu
        for j in range(nv):
            v = 2 * math.pi * j / nv
            ring = major + minor * math.cos(v)
            pts.append((ring * math.cos(u), ring * math.sin(u), minor * math.sin(v)))
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            idx += [a, b, ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4] * (nu * nv))
    mesh.CreateFaceVertexIndicesAttr(idx)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def _cylinder(
    path: str, radius: float, height: float, centre: tuple[float, float, float] | None = None
) -> UsdGeom.Cylinder:
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(radius)
    cyl.CreateHeightAttr(height)
    cyl.CreateAxisAttr(UsdGeom.Tokens.z)
    if centre is not None:
        UsdGeom.Xformable(cyl).AddTranslateOp().Set(Gf.Vec3d(*centre))
    return cyl


def _bind_colour(prim_path: str, colour: tuple[float, float, float]) -> None:
    mat, _ = omnipbr(
        prim_path + "/Looks/Mat",
        {
            "diffuse_color_constant": (C3, colour),
            "reflection_roughness_constant": (F3, 0.6),
        },
    )
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(prim_path)).Bind(mat)


def _spawn_hose(root: str, r: random.Random) -> None:
    """Loose garden-hose coil: 5-9 tori jittered in XY plus a tipped nozzle."""
    UsdGeom.Xform.Define(stage, root)
    for n in range(r.randint(5, 9)):
        minor = r.uniform(0.008, 0.011)
        coil = _torus_mesh(f"{root}/coil_{n}", r.uniform(0.06, 0.12), minor)
        xf = UsdGeom.Xformable(coil)
        xf.AddTranslateOp().Set(Gf.Vec3d(r.uniform(-0.05, 0.05), r.uniform(-0.05, 0.05), minor))
        xf.AddRotateXYZOp().Set(Gf.Vec3f(r.uniform(-10, 10), r.uniform(-10, 10), 0.0))
    nozzle = UsdGeom.Xformable(_cylinder(f"{root}/nozzle", 0.012, 0.08))
    nozzle.AddTranslateOp().Set(Gf.Vec3d(r.uniform(0.1, 0.16), 0.0, 0.012))
    nozzle.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 90.0, r.uniform(-30, 30)))  # lying on its side
    _bind_colour(root, r.choice([(0.05, 0.3, 0.08), (0.6, 0.05, 0.05), (0.1, 0.1, 0.12)]))


def _spawn_sprinkler(root: str, r: random.Random) -> None:
    """Pop-up sprinkler head; riser height varies with how far it has popped up."""
    UsdGeom.Xform.Define(stage, root)
    h = r.uniform(0.05, 0.14)
    UsdGeom.Xformable(_cylinder(f"{root}/riser", 0.03, h)).AddTranslateOp().Set(
        Gf.Vec3d(0.0, 0.0, h / 2)
    )
    UsdGeom.Xformable(_cylinder(f"{root}/cap", 0.045, 0.02)).AddTranslateOp().Set(
        Gf.Vec3d(0.0, 0.0, h + 0.01)
    )
    _bind_colour(root, r.choice([(0.03, 0.12, 0.04), (0.02, 0.02, 0.02), (0.05, 0.08, 0.05)]))


def _box(path: str, size: tuple[float, float, float], centre=(0.0, 0.0, 0.0)) -> UsdGeom.Cube:
    """Axis-aligned box with full extents ``size`` (metres) centred on ``centre``."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*centre))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    return cube


def _gable(path: str, width: float, depth: float, height: float) -> UsdGeom.Mesh:
    """Triangular prism roof: rectangular base at z=0, ridge along Y at z=height."""
    hw, hd = width / 2, depth / 2
    pts = [
        (-hw, -hd, 0),
        (hw, -hd, 0),
        (hw, hd, 0),
        (-hw, hd, 0),
        (0, -hd, height),
        (0, hd, height),
    ]
    faces = [(0, 1, 4), (3, 2, 5), (0, 4, 5, 3), (1, 2, 5, 4), (0, 3, 2, 1)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    return mesh


def _spawn_house(root: str, r: random.Random) -> None:
    """Detached house: body plus a gabled roof, 5-9 m wide."""
    UsdGeom.Xform.Define(stage, root)
    w, d = r.uniform(5.0, 9.0), r.uniform(4.0, 7.0)
    h = r.uniform(2.8, 4.2)
    _box(f"{root}/body", (w, d, h), (0.0, 0.0, h / 2))
    roof = _gable(f"{root}/roof", w * 1.05, d * 1.05, r.uniform(1.2, 2.4))
    UsdGeom.Xformable(roof).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, h))
    _bind_colour(root, r.choice([(0.72, 0.70, 0.66), (0.55, 0.42, 0.32), (0.62, 0.58, 0.52)]))


def _spawn_shed(root: str, r: random.Random) -> None:
    """Garden shed: small body, shallow roof, 2-3.5 m wide."""
    UsdGeom.Xform.Define(stage, root)
    w, d = r.uniform(2.0, 3.5), r.uniform(1.6, 2.8)
    h = r.uniform(1.9, 2.5)
    _box(f"{root}/body", (w, d, h), (0.0, 0.0, h / 2))
    roof = _gable(f"{root}/roof", w * 1.08, d * 1.08, r.uniform(0.3, 0.7))
    UsdGeom.Xformable(roof).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, h))
    _bind_colour(root, r.choice([(0.38, 0.30, 0.22), (0.45, 0.47, 0.45), (0.30, 0.36, 0.28)]))


def _spawn_wall(root: str, r: random.Random) -> None:
    """Boundary wall: long, tall, thin."""
    UsdGeom.Xform.Define(stage, root)
    w = r.uniform(3.0, 6.5)
    h = r.uniform(1.5, 2.2)
    _box(f"{root}/wall", (w, r.uniform(0.15, 0.30), h), (0.0, 0.0, h / 2))
    _bind_colour(root, r.choice([(0.55, 0.45, 0.38), (0.60, 0.60, 0.58), (0.42, 0.30, 0.26)]))


def _spawn_bed(root: str, r: random.Random) -> None:
    """Flower bed: a low soil box with a few loosely placed plants."""
    UsdGeom.Xform.Define(stage, root)
    w, d = r.uniform(1.2, 3.0), r.uniform(0.8, 1.6)
    _box(f"{root}/soil", (w, d, r.uniform(0.10, 0.22)), (0.0, 0.0, 0.08))
    for n in range(r.randint(3, 7)):
        h = r.uniform(0.15, 0.45)
        plant = UsdGeom.Xformable(_cylinder(f"{root}/plant_{n}", r.uniform(0.08, 0.18), h))
        plant.AddTranslateOp().Set(
            Gf.Vec3d(r.uniform(-w / 2.4, w / 2.4), r.uniform(-d / 2.4, d / 2.4), h / 2 + 0.15)
        )
    _bind_colour(root, (0.22, 0.14, 0.08))


def _spawn_edging(root: str, r: random.Random) -> None:
    """Lawn edging strip along the ground."""
    UsdGeom.Xform.Define(stage, root)
    _box(
        f"{root}/strip",
        (r.uniform(2.0, 5.0), r.uniform(0.08, 0.14), r.uniform(0.06, 0.12)),
        (0.0, 0.0, 0.05),
    )
    _bind_colour(root, r.choice([(0.35, 0.33, 0.30), (0.50, 0.50, 0.48), (0.30, 0.22, 0.16)]))


def _spawn_flat(root_name: str, size: tuple[float, float], height: float, colour) -> None:
    UsdGeom.Xform.Define(stage, root_name)
    _box(f"{root_name}/slab", (size[0], size[1], height), (0.0, 0.0, height / 2))
    _bind_colour(root_name, colour)


def _spawn_stump(root: str, r: random.Random) -> None:
    """Tree stump: a cut trunk standing proud of the grass, with a flared root collar.

    Geometry, not an asset: no Objaverse stump was curated, and a class with no instance is a
    class the model never predicts. A cylinder with a wider collar at the ground is what a cut
    trunk looks like from a mower's height.
    """
    UsdGeom.Xform.Define(stage, root)
    radius = r.uniform(0.09, 0.26)
    height = r.uniform(0.12, 0.45)
    trunk = UsdGeom.Xformable(_cylinder(f"{root}/trunk", radius, height))
    trunk.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, height / 2))
    collar = UsdGeom.Xformable(_cylinder(f"{root}/collar", radius * 1.45, r.uniform(0.04, 0.10)))
    collar.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.03))
    _bind_colour(root, r.choice([(0.28, 0.20, 0.12), (0.34, 0.26, 0.17), (0.22, 0.16, 0.11)]))


def _spawn_trash(root: str, r: random.Random) -> None:
    """Trash bag: a filled, slumped bag on the ground with a tied neck.

    Geometry, not an asset, for the same reason as the stump. A squat body plus a small neck is
    the silhouette that distinguishes a bag from a rock or a planter at detection range.
    """
    UsdGeom.Xform.Define(stage, root)
    width, depth, height = r.uniform(0.26, 0.55), r.uniform(0.26, 0.55), r.uniform(0.20, 0.50)
    _box(f"{root}/bag", (width, depth, height), (0.0, 0.0, height / 2))
    _box(
        f"{root}/neck",
        (width * 0.35, depth * 0.35, r.uniform(0.05, 0.12)),
        (0.0, 0.0, height + 0.04),
    )
    _bind_colour(root, r.choice([(0.05, 0.05, 0.06), (0.10, 0.10, 0.12), (0.22, 0.24, 0.26)]))


def _spawn_path(root: str, r: random.Random) -> None:
    """Paved path: narrow slab, typically running away from the camera."""
    _spawn_flat(
        root,
        (r.uniform(0.9, 1.3), r.uniform(3.0, 8.0)),
        r.uniform(0.03, 0.08),
        r.choice([(0.55, 0.53, 0.50), (0.62, 0.58, 0.50)]),
    )


def _spawn_driveway(root: str, r: random.Random) -> None:
    """Driveway: wide slab."""
    _spawn_flat(
        root,
        (r.uniform(3.0, 5.0), r.uniform(4.0, 10.0)),
        r.uniform(0.04, 0.10),
        r.choice([(0.38, 0.37, 0.35), (0.48, 0.46, 0.42)]),
    )


def _spawn_mulch(root: str, r: random.Random) -> None:
    """Mulch patch: flat, irregular, dark."""
    UsdGeom.Xform.Define(stage, root)
    radius = r.uniform(0.6, 1.8)
    pad = UsdGeom.Xformable(_cylinder(f"{root}/pad", radius, r.uniform(0.04, 0.09)))
    pad.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.04))
    _bind_colour(root, (0.16, 0.10, 0.06))


def _spawn_water(root: str, r: random.Random) -> None:
    """Still water: flat, low-roughness patch."""
    UsdGeom.Xform.Define(stage, root)
    size = (r.uniform(1.5, 4.0), r.uniform(1.0, 3.0))
    _box(f"{root}/surface", (size[0], size[1], 0.03), (0.0, 0.0, 0.02))
    mat, _ = omnipbr(
        root + "/Looks/Mat",
        {
            "diffuse_color_constant": (C3, r.choice([(0.05, 0.16, 0.22), (0.08, 0.20, 0.16)])),
            "reflection_roughness_constant": (F3, 0.05),
        },
    )
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(root)).Bind(mat)


def _spawn_dropoff(root: str, r: random.Random) -> None:
    """Step / drop-off: an upper platform with a visible vertical face and a lower apron."""
    UsdGeom.Xform.Define(stage, root)
    upper = r.uniform(0.25, 0.8)
    w = r.uniform(1.8, 3.5)
    _box(f"{root}/upper", (w, r.uniform(1.2, 2.5), upper), (0.0, 0.0, upper / 2))
    _box(
        f"{root}/apron",
        (w, r.uniform(0.8, 1.6), r.uniform(0.10, 0.20)),
        (0.0, -r.uniform(1.0, 1.6), 0.08),
    )
    _bind_colour(root, r.choice([(0.30, 0.26, 0.22), (0.45, 0.43, 0.40)]))


# --- the classes added when the set was widened -------------------------------------------------
# Each is geometry, not an asset: the point of these classes is that they are common and cheap to
# model, so a yard render never depends on a curated Objaverse download for them.


def _spawn_ball(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    radius = r.uniform(0.06, 0.14)
    _cylinder(f"{root}/ball", radius * 2, radius * 2, (0.0, 0.0, radius))
    _bind_colour(root, r.choice([(0.9, 0.9, 0.88), (0.85, 0.15, 0.12), (0.15, 0.35, 0.8)]))


def _spawn_bicycle(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    for side, x in (("front", 0.45), ("rear", -0.45)):
        _cylinder(f"{root}/{side}", 0.34, 0.05, (x, 0.0, 0.34))
    _box(f"{root}/frame", (0.9, 0.06, 0.5), (0.0, 0.0, 0.55))
    _bind_colour(root, (0.1, 0.1, 0.12))


def _spawn_bin(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    w, d, h = r.uniform(0.45, 0.65), r.uniform(0.45, 0.65), r.uniform(0.9, 1.15)
    _box(f"{root}/body", (w, d, h), (0.0, 0.0, h / 2))
    _box(f"{root}/lid", (w * 1.05, d * 1.05, 0.06), (0.0, 0.0, h + 0.03))
    _bind_colour(root, r.choice([(0.15, 0.35, 0.15), (0.2, 0.2, 0.22)]))


def _spawn_clothesline(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    span = r.uniform(2.0, 3.5)
    for i, x in enumerate((-span / 2, span / 2)):
        _box(f"{root}/post_{i}", (0.08, 0.08, 1.8), (x, 0.0, 0.9))
    _box(f"{root}/line", (span, 0.02, 0.02), (0.0, 0.0, 1.75))
    _bind_colour(root, (0.75, 0.75, 0.72))


def _spawn_compost(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    w, d, h = r.uniform(0.7, 1.1), r.uniform(0.7, 1.1), r.uniform(0.3, 0.6)
    _box(f"{root}/heap", (w, d, h), (0.0, 0.0, h / 2))
    _bind_colour(root, r.choice([(0.25, 0.18, 0.1), (0.3, 0.22, 0.12)]))


def _spawn_deck(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    w, d = r.uniform(2.5, 4.0), r.uniform(2.0, 3.0)
    _box(f"{root}/deck", (w, d, 0.12), (0.0, 0.0, 0.14))
    _bind_colour(root, (0.45, 0.33, 0.2))


def _spawn_droppings(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    for k in range(r.randint(1, 3)):
        radius = r.uniform(0.04, 0.08)
        _cylinder(
            f"{root}/pile_{k}",
            radius * 2,
            radius * 2,
            (r.uniform(-0.15, 0.15), r.uniform(-0.15, 0.15), radius),
        )
    _bind_colour(root, (0.28, 0.2, 0.12))


def _spawn_garden_light(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    h = r.uniform(0.25, 0.6)
    _cylinder(f"{root}/post", 0.04, h, (0.0, 0.0, h / 2))
    _box(f"{root}/head", (0.14, 0.14, 0.08), (0.0, 0.0, h + 0.04))
    _bind_colour(root, (0.6, 0.6, 0.58))


def _spawn_greenhouse(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    w, d, h = r.uniform(1.8, 3.0), r.uniform(1.5, 2.4), r.uniform(1.6, 2.2)
    _box(f"{root}/frame", (w, d, h), (0.0, 0.0, h / 2))
    _bind_colour(root, (0.55, 0.7, 0.75))


def _spawn_mailbox(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    h = r.uniform(0.9, 1.2)
    _box(f"{root}/post", (0.08, 0.08, h), (0.0, 0.0, h / 2))
    _box(f"{root}/box", (0.3, 0.22, 0.22), (0.0, 0.0, h + 0.11))
    _bind_colour(root, (0.2, 0.2, 0.22))


def _spawn_mower(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    w, d = r.uniform(0.45, 0.65), r.uniform(0.55, 0.8)
    _box(f"{root}/body", (w, d, 0.28), (0.0, 0.0, 0.16))
    _box(f"{root}/handle", (w * 0.8, 0.05, 0.05), (0.0, -d * 0.5, 0.55))
    _bind_colour(root, r.choice([(0.15, 0.35, 0.2), (0.8, 0.75, 0.1)]))


def _spawn_ornament(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    h = r.uniform(0.3, 0.55)
    _cylinder(f"{root}/body", 0.16, 0.12, (0.0, 0.0, 0.12))
    _cylinder(f"{root}/hat", 0.12, h, (0.0, 0.0, 0.18 + h / 2))
    _bind_colour(root, r.choice([(0.75, 0.1, 0.1), (0.15, 0.3, 0.7)]))


def _spawn_pole(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    h = r.uniform(2.0, 4.0)
    _cylinder(f"{root}/pole", 0.07, h, (0.0, 0.0, h / 2))
    _bind_colour(root, (0.45, 0.42, 0.38))


def _spawn_pool(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    radius = r.uniform(0.8, 1.6)
    _cylinder(f"{root}/rim", radius * 2, 0.25, (0.0, 0.0, 0.125))
    _cylinder(f"{root}/water", radius * 1.9, 0.2, (0.0, 0.0, 0.11))
    _bind_colour(root, (0.2, 0.55, 0.8))


def _spawn_post(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    h = r.uniform(0.8, 1.3)
    _box(f"{root}/post", (0.1, 0.1, h), (0.0, 0.0, h / 2))
    _bind_colour(root, (0.42, 0.3, 0.18))


def _spawn_rope(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    length = r.uniform(1.0, 3.0)
    _box(f"{root}/rope", (length, 0.04, 0.04), (0.0, 0.0, 0.02))
    _bind_colour(root, r.choice([(0.7, 0.6, 0.3), (0.1, 0.1, 0.1)]))


def _spawn_sign(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    h = r.uniform(0.8, 1.4)
    _box(f"{root}/post", (0.06, 0.06, h), (0.0, 0.0, h / 2))
    _box(f"{root}/plate", (0.4, 0.03, 0.3), (0.0, 0.0, h + 0.15))
    _bind_colour(root, (0.9, 0.9, 0.88))


def _spawn_stepping_stone(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    _box(
        f"{root}/stone",
        (r.uniform(0.35, 0.6), r.uniform(0.35, 0.6), 0.05),
        (0.0, 0.0, 0.025),
    )
    _bind_colour(root, (0.55, 0.55, 0.52))


def _spawn_swing(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    span = r.uniform(1.6, 2.4)
    for i, x in enumerate((-span / 2, span / 2)):
        _box(f"{root}/leg_{i}", (0.08, 0.08, 2.0), (x, 0.0, 1.0))
    _box(f"{root}/bar", (span, 0.08, 0.08), (0.0, 0.0, 2.0))
    _box(f"{root}/seat", (0.45, 0.2, 0.05), (0.0, 0.0, 0.6))
    _bind_colour(root, (0.6, 0.55, 0.2))


def _spawn_thorn(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    for k in range(r.randint(3, 7)):
        h = r.uniform(0.2, 0.5)
        _cylinder(
            f"{root}/spike_{k}",
            0.03,
            h,
            (r.uniform(-0.25, 0.25), r.uniform(-0.25, 0.25), h / 2),
        )
    _bind_colour(root, (0.2, 0.25, 0.12))


def _spawn_wheelbarrow(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    w, d = r.uniform(0.55, 0.75), r.uniform(0.7, 0.95)
    _box(f"{root}/tray", (w, d, 0.25), (0.0, 0.0, 0.4))
    _cylinder(f"{root}/wheel", 0.22, 0.1, (0.0, d * 0.45, 0.22))
    _box(f"{root}/handle", (0.05, d * 0.7, 0.05), (0.0, -d * 0.6, 0.6))
    _bind_colour(root, (0.35, 0.38, 0.4))


def _spawn_wire(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    length = r.uniform(1.5, 4.0)
    _box(f"{root}/cable", (length, 0.015, 0.015), (0.0, 0.0, 0.01))
    _bind_colour(root, r.choice([(0.05, 0.05, 0.05), (0.7, 0.3, 0.05)]))


def _spawn_bone(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    length = r.uniform(0.15, 0.3)
    _box(f"{root}/shaft", (length, 0.03, 0.03), (0.0, 0.0, 0.02))
    for i, x in enumerate((-length / 2, length / 2)):
        _box(f"{root}/knob_{i}", (0.05, 0.05, 0.05), (x, 0.0, 0.025))
    _bind_colour(root, (0.9, 0.88, 0.8))


def _spawn_bucket(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    radius, height = r.uniform(0.12, 0.2), r.uniform(0.2, 0.35)
    _cylinder(f"{root}/body", radius, height, (0.0, 0.0, height / 2))
    _bind_colour(root, r.choice([(0.2, 0.4, 0.7), (0.75, 0.75, 0.72)]))


def _spawn_child(root: str, r: random.Random) -> None:
    """A child is a person: a rough humanoid stands in for the asset, never a labelled guess."""
    UsdGeom.Xform.Define(stage, root)
    h = r.uniform(0.8, 1.2)
    _box(f"{root}/torso", (0.28, 0.18, h * 0.45), (0.0, 0.0, h * 0.55))
    _cylinder(f"{root}/head", 0.11, 0.22, (0.0, 0.0, h * 0.86))
    for i, x in enumerate((-0.1, 0.1)):
        _box(f"{root}/leg_{i}", (0.1, 0.12, h * 0.32), (x, 0.0, h * 0.16))
    _bind_colour(root, r.choice([(0.85, 0.2, 0.2), (0.2, 0.35, 0.75)]))


def _spawn_ditch(root: str, r: random.Random) -> None:
    """A trench reads as a dark strip between two banks.

    Nothing may sit below z=0: ``randomise`` lifts each prim until its bounding-box minimum
    reaches the ground, so a box at negative z would be rendered as a raised mound. The dark
    floor plus two low banks is what the camera sees of a real ditch anyway.
    """
    UsdGeom.Xform.Define(stage, root)
    length, width = r.uniform(2.0, 5.0), r.uniform(0.3, 0.6)
    _box(f"{root}/floor", (length, width, 0.01), (0.0, 0.0, 0.005))
    for side, y in (("near", width / 2 + 0.06), ("far", -width / 2 - 0.06)):
        _box(f"{root}/bank_{side}", (length, 0.12, 0.09), (0.0, y, 0.045))
    _bind_colour(root, (0.3, 0.25, 0.18))


def _spawn_gate(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    w, h = r.uniform(0.9, 1.4), r.uniform(1.0, 1.4)
    for i, x in enumerate((-w / 2, w / 2)):
        _box(f"{root}/post_{i}", (0.09, 0.09, h), (x, 0.0, h / 2))
    _box(f"{root}/rail_top", (w, 0.06, 0.08), (0.0, 0.0, h * 0.9))
    _box(f"{root}/rail_mid", (w, 0.06, 0.08), (0.0, 0.0, h * 0.5))
    _bind_colour(root, (0.45, 0.33, 0.2))


def _spawn_gravel(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    for k in range(r.randint(6, 12)):
        radius = r.uniform(0.02, 0.05)
        _cylinder(
            f"{root}/stone_{k}",
            radius,
            radius * 1.4,
            (r.uniform(-0.4, 0.4), r.uniform(-0.4, 0.4), radius * 0.7),
        )
    _bind_colour(root, (0.5, 0.5, 0.47))


def _spawn_hole(root: str, r: random.Random) -> None:
    """A dark disc ringed by the spoil dug out of it.

    Same constraint as the ditch: the pit itself cannot be modelled below ground, so the
    darkness carries the depth and the spoil ring gives it a lit edge.
    """
    UsdGeom.Xform.Define(stage, root)
    radius = r.uniform(0.15, 0.35)
    _cylinder(f"{root}/mouth", radius, 0.01, (0.0, 0.0, 0.005))
    for k in range(6):
        angle = k * math.pi / 3
        _cylinder(
            f"{root}/spoil_{k}",
            radius * 0.28,
            0.07,
            (
                radius * 1.15 * math.cos(angle),
                radius * 1.15 * math.sin(angle),
                0.035,
            ),
        )
    _bind_colour(root, (0.12, 0.1, 0.08))


def _spawn_trampoline(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    radius = r.uniform(0.9, 1.6)
    _cylinder(f"{root}/mat", radius, 0.08, (0.0, 0.0, 0.75))
    for k in range(4):
        angle = k * math.pi / 2
        _box(
            f"{root}/leg_{k}",
            (0.06, 0.06, 0.75),
            (radius * 0.8 * math.cos(angle), radius * 0.8 * math.sin(angle), 0.375),
        )
    _bind_colour(root, (0.15, 0.15, 0.18))


def _spawn_umbrella(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    h = r.uniform(1.8, 2.4)
    _cylinder(f"{root}/pole", 0.04, h, (0.0, 0.0, h / 2))
    _cylinder(f"{root}/canopy", r.uniform(0.9, 1.4), 0.25, (0.0, 0.0, h))
    _bind_colour(root, r.choice([(0.85, 0.8, 0.6), (0.2, 0.45, 0.3)]))


def _spawn_glass(root: str, r: random.Random) -> None:
    """Shards: flat, sharp, and exactly what a blade must not find."""
    UsdGeom.Xform.Define(stage, root)
    for k in range(r.randint(3, 8)):
        _box(
            f"{root}/shard_{k}",
            (r.uniform(0.03, 0.1), r.uniform(0.03, 0.1), 0.012),
            (r.uniform(-0.3, 0.3), r.uniform(-0.3, 0.3), 0.006),
        )
    _bind_colour(root, (0.75, 0.85, 0.8))


def _spawn_hedge(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    length, width, height = r.uniform(1.5, 4.0), r.uniform(0.5, 1.0), r.uniform(0.8, 1.6)
    _box(f"{root}/body", (length, width, height), (0.0, 0.0, height / 2))
    _bind_colour(root, (0.12, 0.3, 0.12))


def _spawn_stairs(root: str, r: random.Random) -> None:
    UsdGeom.Xform.Define(stage, root)
    steps = r.randint(3, 6)
    rise, width, depth = 0.17, r.uniform(1.0, 1.6), 0.28
    for k in range(steps):
        _box(
            f"{root}/step_{k}",
            (width, depth, rise),
            (0.0, k * depth, rise / 2 + k * rise),
        )
    _bind_colour(root, (0.5, 0.48, 0.45))


PROCEDURAL = {
    "hose": _spawn_hose,
    "sprinkler_head": _spawn_sprinkler,
    # Ten classes have no Objaverse/Isaac asset at all; without these the dataset
    # never contains them (v1: 0 instances for every one of them).
    "house": _spawn_house,
    "shed": _spawn_shed,
    "wall": _spawn_wall,
    "bed": _spawn_bed,
    "edging": _spawn_edging,
    "path": _spawn_path,
    "driveway": _spawn_driveway,
    "mulch": _spawn_mulch,
    "water": _spawn_water,
    "dropoff": _spawn_dropoff,
    # Appended with the trash/stump classes: no curated asset exists for either yet, and the
    # dataset must contain every class or the gate reads a missing class as a low recall.
    "trash": _spawn_trash,
    "stump": _spawn_stump,
    "glass": _spawn_glass,
    "hedge": _spawn_hedge,
    "stairs": _spawn_stairs,
    "bone": _spawn_bone,
    "bucket": _spawn_bucket,
    "child": _spawn_child,
    "ditch": _spawn_ditch,
    "gate": _spawn_gate,
    "gravel": _spawn_gravel,
    "hole": _spawn_hole,
    "trampoline": _spawn_trampoline,
    "umbrella": _spawn_umbrella,
    "ball": _spawn_ball,
    "bicycle": _spawn_bicycle,
    "bin": _spawn_bin,
    "clothesline": _spawn_clothesline,
    "compost": _spawn_compost,
    "deck": _spawn_deck,
    "droppings": _spawn_droppings,
    "garden_light": _spawn_garden_light,
    "greenhouse": _spawn_greenhouse,
    "mailbox": _spawn_mailbox,
    "mower": _spawn_mower,
    "ornament": _spawn_ornament,
    "pole": _spawn_pole,
    "pool": _spawn_pool,
    "post": _spawn_post,
    "rope": _spawn_rope,
    "sign": _spawn_sign,
    "stepping_stone": _spawn_stepping_stone,
    "swing": _spawn_swing,
    "thorn": _spawn_thorn,
    "wheelbarrow": _spawn_wheelbarrow,
    "wire": _spawn_wire,
}


# ---- per-frame randomisation ----------------------------------------------
frame_assets: dict[str, str] = {}  # prim path -> asset file, for diagnostics


def randomise(frame_root: str) -> dict[str, int]:
    """Spawn instances under a new ``frame_root``; return prim path -> class index.

    The previous frame's ``/World/Frame_*`` is removed. Roots are unique per frame because the
    native annotators kept stale instances when labelled prims were re-created at the same path.
    """
    for old in stage.GetPrimAtPath("/World").GetChildren():
        if old.GetName().startswith("Frame_"):
            stage.RemovePrim(old.GetPath())
    UsdGeom.Xform.Define(stage, frame_root)
    elev, azim = rng.uniform(8, 75), rng.uniform(0, 360)
    sun_xf.Set(Gf.Vec3f(-elev, 0.0, azim))
    sun.CreateIntensityAttr(rng.uniform(1500, 5000) * math.sin(math.radians(elev)) + 200)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.85 + 0.15 * elev / 75, 0.7 + 0.3 * elev / 75))
    sky.CreateIntensityAttr(rng.uniform(300, 1500))
    tint = (rng.uniform(0.12, 0.3), rng.uniform(0.25, 0.45), rng.uniform(0.05, 0.18))
    ground_shader.GetInput("diffuse_color_constant").Set(Gf.Vec3f(*tint))

    yaw = rng.uniform(0, 360)
    pitch = rng.uniform(5, 20)
    eye = Gf.Vec3d(0, 0, args.cam_height)
    fwd = Gf.Vec3d(
        math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), -math.tan(math.radians(pitch))
    )
    cam_xf.Set(Gf.Matrix4d().SetLookAt(eye, eye + fwd, Gf.Vec3d(0, 0, 1)).GetInverse())

    spawned: dict[str, int] = {}
    frame_assets.clear()
    classes = select_classes(set(asset_cfg) | set(PROCEDURAL), args.classes)
    dist_low, dist_high = distance_limits(args.min_distance, args.max_distance)
    for k in range(1 if args.cover_all else rng.randint(1, args.max_objects)):
        if args.cover_all:
            name = classes[_COVER_CURSOR[0] % len(classes)]
            _COVER_CURSOR[0] += 1
        else:
            name = rng.choice(classes)
        dist = rng.uniform(dist_low, dist_high)
        bearing = math.radians(yaw + rng.uniform(-args.max_bearing, args.max_bearing))
        path = f"{frame_root}/obj_{k:02d}"
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()  # our transform, no asset ops
        # Classes with a generator use it for half their instances (all, without files).
        if name in PROCEDURAL and (name not in asset_cfg or rng.random() < 0.5):
            PROCEDURAL[name](path + "/asset", rng)
            frame_assets[path] = f"procedural:{name}"
            mpu, up = 1.0, UsdGeom.Tokens.z
        else:
            url = resolve(rng.choice(asset_cfg[name]))
            stage.DefinePrim(path + "/asset").GetReferences().AddReference(url)
            frame_assets[path] = url.rsplit("/", 1)[-1]
            mpu, up = asset_frame(url)
        xf = UsdGeom.Xformable(prim)
        move = xf.AddTranslateOp()
        move.Set(Gf.Vec3d(dist * math.cos(bearing), dist * math.sin(bearing), 0.0))
        xf.AddRotateZOp().Set(rng.uniform(0, 360))
        xf.AddScaleOp().Set(Gf.Vec3f(mpu * rng.uniform(0.85, 1.15)))
        if up == UsdGeom.Tokens.y:
            xf.AddRotateXOp().Set(90.0)
        # Rest the asset on the ground whatever its pivot.
        lo = bbox.ComputeWorldBound(prim).ComputeAlignedRange().GetMin()
        p = move.Get()
        move.Set(Gf.Vec3d(p[0], p[1], -lo[2]))
        bbox.Clear()
        spawned[path] = NAMES.index(name)
        if args.labels != "idpass":  # one semantic instance per spawned object
            # Not UsdSemantics.LabelsAPI directly: measured, boxes then come back empty for
            # every frame after the first. Replicator's own writer on a fresh path works.
            rep.functional.modify.semantics(prim, {"class": name}, mode="replace")
    return spawned


def beauty() -> np.ndarray:
    apply(BEAUTY_SETTINGS)
    pt = args.renderer == "PathTracing"
    if pt:  # every PT step path-traces totalSpp samples; warm-ups need only 1 spp
        pt_spp(1, 1)
    for _ in range(3):  # let referenced assets, textures and new MDL materials load
        rep.orchestrator.step(rt_subframes=1)
    if pt:  # one capture accumulating --spp samples (OptiX denoiser on, the RTX default)
        pt_spp(PT_SUBFRAME_SPP, args.spp)
        rep.orchestrator.step(rt_subframes=1)
        return np.asarray(rgb.get_data())[..., :3].copy()
    acc = None
    for _ in range(args.accum):
        rep.orchestrator.step(rt_subframes=1)
        f = np.asarray(rgb.get_data())[..., :3].astype(np.float32)
        acc = f if acc is None else acc + f
    return (acc / args.accum).clip(0, 255).astype(np.uint8)


def native_labels(spawned: dict[str, int]) -> list[tuple[int, int, int, int, int, int]]:
    """Visible boxes of the last rendered step, from Replicator's own annotators."""
    t, s = tight.get_data(), inst.get_data()
    return idpass.native_boxes(
        t["data"], t["info"]["primPaths"], np.asarray(s["data"]), s["info"]["idToLabels"], spawned
    )


def bind_id(prim: Usd.Prim, iid: int) -> None:
    """Override every material on ``prim``'s subtree with the ID material.

    Bound for both all-purpose and ``full`` purposes: RTX prefers ``full``, and
    assets that ship a ``material:binding:full`` would otherwise keep their own look.
    """
    api = UsdShade.MaterialBindingAPI.Apply(prim)
    for purpose in (UsdShade.Tokens.allPurpose, UsdShade.Tokens.full):
        api.Bind(id_material(iid), UsdShade.Tokens.strongerThanDescendants, purpose)


def dump_stage_materials() -> None:
    """Print each prim that carries a material binding, with the binding's path.

    The ID pass binds an emissive material per object; when a rejection names an id that was
    never assigned, this is what says which prim still holds it.
    """
    print("--- stage materials ---", flush=True)
    for prim in stage.Traverse():
        api = UsdShade.MaterialBindingAPI(prim)
        # both purposes: RTX prefers `full`, and bind_id() sets both, so a dump that reads only
        # the default purpose can miss the binding that actually renders
        for purpose, label in (
            (UsdShade.Tokens.allPurpose, "all"),
            (UsdShade.Tokens.full, "full"),
        ):
            bound, _rel = api.ComputeBoundMaterial(purpose)
            if bound:
                print(f"{str(prim.GetPath()):60s} -> {bound.GetPath()} [{label}]", flush=True)
    print("--- end ---", flush=True)


def id_pass(spawned: dict[str, int]) -> tuple[np.ndarray, dict[int, int]]:
    """Render the ID pass; return (raw RGB, assigned id -> class, -1 for ground).

    Authored directly on the stage: spawned prims are rebuilt every frame, so
    their ID bindings need no undo. Lights and the ground binding are restored.
    """
    assigned: dict[int, int] = {}
    for iid, (path, cls) in zip(idpass.OBJECT_IDS, spawned.items(), strict=False):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            # bind_id on an invalid prim is a silent no-op: the object would then render with
            # whatever material it inherited, and an unassigned id could be a real object. That
            # is the one case the overlap rule must never be allowed to explain away.
            raise SystemExit(f"spawned prim {path} is not valid; the ID pass cannot bind it")
        bind_id(prim, iid)
        assigned[iid] = cls
    sky_i, sun_i = sky.GetIntensityAttr().Get(), sun.GetIntensityAttr().Get()
    sky.GetIntensityAttr().Set(0.0)
    sun.GetIntensityAttr().Set(0.0)
    bind_id(ground.GetPrim(), idpass.MAX_ID)
    assigned[idpass.MAX_ID] = -1  # ground: decoded, then dropped
    if args.dump_stage:
        print(f"spawned={sorted(spawned)} assigned={sorted(assigned)}", flush=True)
        dump_stage_materials()
    apply(ID_SETTINGS)
    for _ in range(6):  # flush real-time RTX temporal history from the beauty pass
        rep.orchestrator.step(rt_subframes=1)
    raw = np.asarray(rgb.get_data())[..., :3].copy()
    sky.GetIntensityAttr().Set(sky_i)
    sun.GetIntensityAttr().Set(sun_i)
    api = UsdShade.MaterialBindingAPI(ground.GetPrim())
    api.UnbindDirectBinding(UsdShade.Tokens.full)
    api.Bind(ground_material)
    return raw, assigned


# ---- main loop -------------------------------------------------------------
subdirs = ["images", "labels", "rejected"]
if args.save_id:
    subdirs.append("idpass")
if args.labels == "both":
    subdirs.append("labels_idpass")
for sub in subdirs:
    os.makedirs(os.path.join(args.out, sub), exist_ok=True)
counts = {n: 0 for n in NAMES}
rejected = rejected_exposure = 0
t0 = time.time()
for i in range(args.frames):
    stem = f"{i:06d}"
    tick = [time.perf_counter()]
    spawned = randomise(f"/World/Frame_{stem}")
    tick.append(time.perf_counter())
    img = beauty()
    tick.append(time.perf_counter())
    # ponytail: ~3% of frames put the camera inside/under an object and render black; they
    # are dropped here. Add a mesh-occupancy spawn test if that rate starts to matter.
    problem = idpass.exposure_problem(img)
    if problem:
        rejected_exposure += 1
        Image.fromarray(img).save(os.path.join(args.out, "rejected", stem + "_exposure.jpg"))
        print(f"SDG frame {i + 1}/{args.frames} REJECTED exposure={problem}", flush=True)
        # A shared GPU once blew out a whole 1.5 h run; stop early instead.
        if i + 1 >= 30 and rejected_exposure / (i + 1) > 0.10:
            raise SystemExit(f"aborting: {rejected_exposure}/{i + 1} frames rejected for exposure")
        continue
    # Native labels come from the beauty render's own annotators (read before the ID pass).
    native = native_labels(spawned) if args.labels != "idpass" else None
    id_labels = None
    if args.labels != "native":
        raw, assigned = id_pass(spawned)
        if args.save_id:
            Image.fromarray(raw).save(os.path.join(args.out, "idpass", stem + ".png"))
        try:
            id_labels = [b for b in idpass.boxes(idpass.decode(raw), assigned) if b[0] >= 0]
        except idpass.IdPassError as exc:
            # Never label a frame whose ID pass is not exact; keep it for diagnosis.
            rejected += 1
            Image.fromarray(raw).save(os.path.join(args.out, "rejected", stem + "_id.png"))
            Image.fromarray(img).save(os.path.join(args.out, "rejected", stem + ".jpg"), quality=90)
            print(
                f"SDG frame {i + 1}/{args.frames} REJECTED {exc} "
                f"assets={list(frame_assets.values())}",
                flush=True,
            )
            if native is None:
                continue
    tick.append(time.perf_counter())
    labels = id_labels if native is None else native
    Image.fromarray(img).save(os.path.join(args.out, "images", stem + ".jpg"), quality=95)
    label_sets = [("labels", labels)]
    if args.labels == "both" and id_labels is not None:
        label_sets.append(("labels_idpass", id_labels))
    for sub, boxes in label_sets:
        with open(os.path.join(args.out, sub, stem + ".txt"), "w") as fh:
            for cls, x0, y0, x1, y1, _px in boxes:
                fh.write(idpass.yolo_line(cls, x0, y0, x1, y1, args.width, args.height) + "\n")
    for cls, *_ in labels:
        counts[NAMES[cls]] += 1
    tick.append(time.perf_counter())
    spawn_s, beauty_s, id_s, post_s = (b - a for a, b in zip(tick, tick[1:], strict=False))
    print(
        f"SDG frame {i + 1}/{args.frames} objects={len(spawned)} labelled={len(labels)} "
        f"elapsed={time.time() - t0:.0f}s spawn={spawn_s:.2f} beauty={beauty_s:.2f} "
        f"id={id_s:.2f} post={post_s:.2f}",
        flush=True,
    )

json.dump(
    {
        "stage": "isaac_sdg",
        "isaac_sim": "6.0.0",
        "gpu": wp.get_cuda_device(0).name,
        "seed": args.seed,
        "frames": args.frames,
        "width": args.width,
        "height": args.height,
        "accum": args.accum,
        "renderer": args.renderer,
        "spp": args.spp if args.renderer == "PathTracing" else None,
        "labels": args.labels,
        "assets_root": assets_root,
        "asset_sources": asset_sources,
        "assets_sha256": hashlib.sha256(open(args.assets, "rb").read()).hexdigest(),
        "classes": NAMES,
        "spawned_classes": select_classes(set(asset_cfg) | set(PROCEDURAL), args.classes),
        "distance_m": list(distance_limits(args.min_distance, args.max_distance)),
        "instance_counts": counts,
        "rejected_frames": rejected,
        "rejected_exposure": rejected_exposure,
        "seconds": round(time.time() - t0, 1),
    },
    open(os.path.join(args.out, "manifest.json"), "w"),
    indent=2,
)
print("SDG done", json.dumps({k: v for k, v in counts.items() if v}), flush=True)
app.close()
