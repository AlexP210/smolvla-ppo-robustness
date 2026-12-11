# Copyright 2026 the course project authors.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""Visual, dynamics and task perturbations of a LIBERO environment, each with a severity slider.

One gym wrapper applies every perturbation. It sits inside the environment's worker process, between LeRobot's
`LiberoEnv` and the episode cap, because dynamics and render level changes need the MuJoCo model, which only exists
in that process. Each perturbation is a small class; the wrapper owns the order they run in, the seeding, and the
severity bookkeeping.

THE ORDER IS FIXED, and it is the reason there is one wrapper rather than one per perturbation. LIBERO resets with a
hard reset, which reloads the MuJoCo model from XML and discards every edit, so all edits are applied again after
every reset, in this order:

  1. the inner reset (model reload, stored initial state, LeRobot's settle steps);
  2. model edits: colours, lights, camera pose, masses, friction, damping;
  3. scene edits: object start positions, then settle steps;
  4. one forward pass and one re-render of the observation;
  5. pixel edits (brightness, blur), on this observation and on every later one.

SEVERITY. Perturbations that can go two ways (brightness, light temperature, camera pose, mass, friction, damping)
take a severity in [-1, 1]; the others take [0, 1] (RANGES below). Zero is the identity: a perturbation at severity
zero is never instantiated, so an environment whose severities are all zero is the unperturbed environment, bit for
bit. Plus and minus one are the strongest settings in each direction, defined in SEVERITY_ONE below. Those values are
guesses meant to break the pretrained policy, calibrated by sweeping severity against success rate; a change to any
of them changes what every severity means.

SEEDING. The perturbations that need randomness (object colour directions, start-position directions, which
paraphrase) draw once per episode, at reset, from their own stream keyed on (perturbation seed, perturbation, suite,
task, initial state, split, repeat). Severity sets how far from nominal; the draw only sets which way. The signed
perturbations draw nothing: the sign of the severity is the direction. In the eval split the repeat is always zero,
so an episode's perturbation depends only on its task and initial state: two checkpoints, or two batch layouts, see
the same one. In the train split the repeat counts this worker's visits to the initial state,
so revisits get fresh draws.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

try:
    from .paraphrases import paraphrase
except ImportError:
    from paraphrases import paraphrase

# The slider range of each perturbation. Signed ones go both ways; zero is always the identity.
RANGES = {
    "brightness": (-1.0, 1.0), "blur": (0.0, 1.0), "light_temperature": (-1.0, 1.0), "object_color": (0.0, 1.0),
    "camera_pose": (-1.0, 1.0), "object_mass": (-1.0, 1.0), "object_friction": (-1.0, 1.0),
    "joint_damping": (-1.0, 1.0), "object_position": (0.0, 1.0), "language": (0.0, 1.0),
}

# What the ends of each slider mean. Guesses, to be calibrated; see the module docstring. For signed perturbations
# "minus_one" and "plus_one" are the two ends; positive always means more of the named quantity.
SEVERITY_ONE = {
    # pixels scaled geometrically: x0.1 at -1, x3 at +1
    "brightness": {"factor_minus_one": 0.1, "factor_plus_one": 3.0},
    # Gaussian blur of the 256 px camera images
    "blur": {"sigma_px": 2.0},
    # every light recoloured to a blackbody colour, interpolated in mireds from 6500 K: warm at -1, cool at +1.
    # Blackbody colour hardly changes above ~15000 K (40000 K is the fit's limit), so on the cool side the colour's
    # departure from white is also multiplied by cool_gain
    "light_temperature": {"kelvin_minus_one": 1500.0, "kelvin_nominal": 6500.0, "kelvin_plus_one": 40000.0,
                          "cool_gain": 2.5},
    # each movable object's material colour shifted this far along its own random unit direction in RGB; the
    # materials are white, so this is a per-channel gain on the texture, clipped at zero
    "object_color": {"shift": 1.0},
    # main camera orbited about the vertical axis through the point it looks at, -1 clockwise and +1 counter-clockwise
    # seen from above, then pulled back along its axis (at most dolly_max_m) until the robot and objects are in frame
    "camera_pose": {"orbit_deg_minus_one": 45.0, "orbit_deg_plus_one": 45.0, "dolly_max_m": 1.0,
                    "frame_margin": 0.05},
    # movable objects' mass and inertia (their model masses are grams): x0.0001 at -1, x40 at +1
    "object_mass": {"factor_minus_one": 0.0001, "factor_plus_one": 40.0},
    # movable objects' sliding friction, with contact priority so theirs is the one used: x0.003 at -1, x1.8 at +1
    "object_friction": {"factor_minus_one": 0.003, "factor_plus_one": 1.8},
    # the seven arm joints' damping: x0.01 at -1, x1000 at +1
    "joint_damping": {"factor_minus_one": 0.01, "factor_plus_one": 1000.0},
    # each movable object's start shifted this far on the table plane, direction drawn per object
    "object_position": {"shift_m": 0.10},
    # paraphrase tier 4 of 4: no object names; see paraphrases.py
    "language": {"tier": 4},
}

# Stable integer ids for the seed key. Never renumber: the id is part of every perturbed episode's identity. Id 3 was
# light_color, replaced by light_temperature; it stays retired.
FAMILY_IDS = {
    "brightness": 1, "blur": 2, "object_color": 4, "camera_pose": 5, "object_mass": 6, "object_friction": 7,
    "joint_damping": 8, "object_position": 9, "language": 10, "light_temperature": 11,
}
SUITE_IDS = {"libero_spatial": 0, "libero_object": 1, "libero_goal": 2, "libero_10": 3, "libero_90": 4}
SPLIT_IDS = {"eval": 0, "train": 1}

SETTLE_STEPS = 10  # the same number LeRobot settles for after placing the stored initial state
_DUMMY_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])  # no motion, gripper open: LIBERO's own no-op


def validate_severities(severities) -> Dict[str, float]:
    """Return the severities as a plain dict, or raise. Unknown names and values outside the range are refused.

    A misspelled name that silently did nothing would look exactly like a policy that is robust to it, so it is an
    error. Zero entries are dropped: severity zero is the identity and is not instantiated.
    """
    if severities is None:
        return {}
    if not isinstance(severities, dict):
        raise ValueError("severities must be a dict of perturbation name to severity, got %r" % (severities,))
    out = {}
    for name, value in severities.items():
        if name not in FAMILY_IDS:
            raise ValueError("unknown perturbation %r; known: %s" % (name, ", ".join(sorted(FAMILY_IDS))))
        lo, hi = RANGES[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("severity of %s must be a number in [%g, %g], got %r" % (name, lo, hi, value))
        if not lo <= float(value) <= hi:
            raise ValueError("severity of %s is %r, outside [%g, %g]" % (name, value, lo, hi))
        if float(value) != 0.0:
            out[name] = float(value)
    return out


def parse_severity_args(items) -> Dict[str, float]:
    """Read repeated NAME=SEVERITY command line items into a validated dict."""
    raw = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError("perturbation %r is not NAME=SEVERITY" % item)
        name, value = item.split("=", 1)
        name = name.strip()
        if name in raw:
            raise ValueError("perturbation %s given twice" % name)
        try:
            raw[name] = float(value)
        except ValueError:
            raise ValueError("severity %r of %s is not a number" % (value, name))
    return validate_severities(raw)


def episode_rng(seed: int, name: str, suite: str, task_id: int, state: int, split: str,
                repeat: int) -> np.random.Generator:
    """The generator one perturbation draws one episode's parameters from."""
    key = [int(seed), FAMILY_IDS[name], SUITE_IDS.get(suite, 99), int(task_id), int(state), SPLIT_IDS[split],
           int(repeat)]
    return np.random.default_rng(np.random.SeedSequence(key))


def _unit_vector(rng: np.random.Generator, dims: int) -> np.ndarray:
    """A direction drawn uniformly on the unit sphere in `dims` dimensions."""
    v = rng.normal(size=dims)
    return v / np.linalg.norm(v)


def blackbody_rgb(kelvin: float) -> np.ndarray:
    """Approximate sRGB colour of a blackbody at `kelvin`, in [0, 1] (Tanner Helland's fit, 1000 K to 40000 K)."""
    t = min(max(float(kelvin), 1000.0), 40000.0) / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = (99.4708025861 * math.log(t) - 161.1195681661) if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    if t >= 66:
        b = 255.0
    elif t <= 19:
        b = 0.0
    else:
        b = 138.5177312231 * math.log(t - 10) - 305.0447927307
    return np.clip(np.array([r, g, b]) / 255.0, 0.0, 1.0)


def signed_factor(s: float, minus_one: float, plus_one: float) -> float:
    """A multiplicative factor that is 1 at s = 0 and reaches the given ends at s = -1 and s = +1, geometrically."""
    return float(plus_one ** s) if s >= 0 else float(minus_one ** (-s))


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def orbit_camera(pos: np.ndarray, quat: np.ndarray, target: np.ndarray, angle_deg: float):
    """Rotate a camera pose about the vertical axis through `target`. Returns the new (pos, quat)."""
    th = math.radians(angle_deg)
    c, s_ = math.cos(th), math.sin(th)
    rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    new_pos = np.asarray(target) + rz @ (np.asarray(pos, dtype=np.float64) - np.asarray(target))
    qz = np.array([math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)])
    new_quat = _quat_mul(qz, np.asarray(quat, dtype=np.float64))
    return new_pos, new_quat / np.linalg.norm(new_quat)


def look_target(pos: np.ndarray, quat: np.ndarray, z_plane: float) -> np.ndarray:
    """Where the camera's optical axis meets the horizontal plane at height `z_plane`."""
    axis = -_quat_to_mat(quat)[:, 2]  # a MuJoCo camera looks along its -z axis
    if axis[2] >= -1e-6:
        raise ValueError("camera does not look down at the table")
    t = (z_plane - pos[2]) / axis[2]
    return np.asarray(pos, dtype=np.float64) + t * axis


def in_frame(pos: np.ndarray, quat: np.ndarray, fovy_deg: float, points: np.ndarray, margin: float = 0.05):
    """Which world points a square-image camera at (pos, quat) sees, with `margin` of the half-width kept clear."""
    rel = np.asarray(points, dtype=np.float64) - np.asarray(pos, dtype=np.float64)[None, :]
    cam = rel @ _quat_to_mat(quat)  # columns of the rotation are the camera axes in world coordinates
    depth = -cam[:, 2]
    half = math.tan(math.radians(fovy_deg) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam[:, 0] / (depth * half)
        v = cam[:, 1] / (depth * half)
    return (depth > 0) & (np.abs(u) <= 1 - margin) & (np.abs(v) <= 1 - margin)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two (w, x, y, z) quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of an HxWxC uint8 image with reflected borders. Identity for sigma <= 0."""
    if sigma <= 0:
        return img
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    f = img.astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0)] * f.ndim
        pad[axis] = (radius, radius)
        p = np.pad(f, pad, mode="reflect")
        acc = np.zeros_like(f)
        for i, w in enumerate(k):
            sl = [slice(None)] * f.ndim
            sl[axis] = slice(i, i + f.shape[axis])
            acc += w * p[tuple(sl)]
        f = acc
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def scale_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    """Multiply every pixel by `factor` and clip to the uint8 range. Identity for factor 1."""
    if factor == 1.0:
        return img
    return np.clip(np.rint(img.astype(np.float32) * factor), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------
# Simulator access. Everything below reads LIBERO's robosuite environment through one small object, so the
# perturbation classes do not depend on how deep it sits inside LeRobot's wrapper.

class SimContext:
    """The live MuJoCo model of one LIBERO environment, with the bodies and joints the perturbations need."""

    def __init__(self, robosuite_env):
        self.env = robosuite_env
        self.sim = robosuite_env.sim
        self.model = self.sim.model
        self.data = self.sim.data
        m = self.model
        roots = [int(robosuite_env.obj_body_id[name]) for name in robosuite_env.objects_dict]
        self.object_roots = roots
        # Every body under each movable object, since an object's geoms can sit on child bodies.
        parent = np.asarray(m.body_parentid)
        bodies_of = {}
        for root in roots:
            members = []
            for b in range(m.nbody):
                c = b
                while c != 0 and c != root:
                    c = int(parent[c])
                if c == root:
                    members.append(b)
            bodies_of[root] = members
        self.object_bodies = bodies_of
        geom_body = np.asarray(m.geom_bodyid)
        self.object_geoms = {root: [g for g in range(m.ngeom) if int(geom_body[g]) in set(members)]
                             for root, members in bodies_of.items()}
        self.object_free_qpos = {}
        for j in range(m.njnt):
            if int(m.jnt_type[j]) == 0 and int(m.jnt_bodyid[j]) in bodies_of:
                self.object_free_qpos[int(m.jnt_bodyid[j])] = int(m.jnt_qposadr[j])
        self.arm_dofs = [int(m.jnt_dofadr[j]) for j in range(m.njnt)
                         if (m.joint_id2name(j) or "").startswith("robot0_joint")]

    def camera_id(self, name: str) -> int:
        return int(self.model.camera_name2id(name))

    def key_points(self):
        """Names and world positions of what a camera must keep in view: robot bodies, objects and fixtures."""
        m = self.model
        names, ids = [], []
        for b in range(m.nbody):
            n = m.body_id2name(b) or ""
            if n.startswith("robot0_") or n.startswith("gripper0_"):
                names.append(n)
                ids.append(b)
        for n, b in self.env.obj_body_id.items():
            names.append(n)
            ids.append(int(b))
        return names, np.array([self.data.xpos[b] for b in ids], dtype=np.float64)


# ---------------------------------------------------------------------------------------------------------------
# Perturbations. Each draws its episode parameters in `begin`, and implements only the phases it needs.

class Perturbation:
    name = ""

    def __init__(self, severity: float):
        self.s = float(severity)
        self.max = SEVERITY_ONE[self.name]
        self.params: dict = {}

    def begin(self, rng: np.random.Generator) -> None:
        """Draw this episode's parameters. Called once per reset, before any edit."""

    def edit_model(self, ctx: SimContext) -> bool:
        """Change model parameters after the reload. Returns whether anything changed."""
        return False

    def edit_scene(self, ctx: SimContext, rng: np.random.Generator) -> bool:
        """Change the state of the scene. Returns whether anything moved and needs settling."""
        return False

    def edit_pixels(self, img: np.ndarray) -> np.ndarray:
        return img


class Brightness(Perturbation):
    name = "brightness"

    def begin(self, rng):
        self.params = {"factor": signed_factor(self.s, self.max["factor_minus_one"], self.max["factor_plus_one"])}

    def edit_pixels(self, img):
        return scale_brightness(img, self.params["factor"])


class Blur(Perturbation):
    name = "blur"

    def begin(self, rng):
        self.params = {"sigma_px": self.s * self.max["sigma_px"]}

    def edit_pixels(self, img):
        return gaussian_blur(img, self.params["sigma_px"])


class LightTemperature(Perturbation):
    """Give every light the colour of a blackbody at another temperature: warmer below zero, cooler above.

    The temperature is interpolated in mireds (1e6 / K), in which equal steps look roughly equally large. The colour
    is taken relative to the nominal temperature's, so zero is white, and scaled to keep each light's mean intensity.
    Above zero the colour's departure from white is multiplied by `cool_gain`, because a blackbody gets only slightly
    bluer above ~15000 K; the cool end is therefore bluer than any blackbody.
    """
    name = "light_temperature"

    def begin(self, rng):
        m = self.max
        nominal = 1e6 / m["kelvin_nominal"]
        end = 1e6 / (m["kelvin_plus_one"] if self.s > 0 else m["kelvin_minus_one"])
        mired = nominal + abs(self.s) * (end - nominal)
        self.params = {"kelvin": round(1e6 / mired, 1)}

    def edit_model(self, ctx):
        colour = blackbody_rgb(self.params["kelvin"]) / blackbody_rgb(self.max["kelvin_nominal"])
        mix = colour / colour.mean()  # same mean intensity as the nominal white
        if self.s > 0:
            mix = np.maximum(1.0 + self.max["cool_gain"] * (mix - 1.0), 0.05)
            mix = mix / mix.mean()
        m = ctx.model
        for field in ("light_diffuse", "light_specular", "light_ambient"):
            arr = getattr(m, field)
            arr[:] = arr * mix[None, :]
        head = m.vis.headlight
        head.diffuse[:] = np.asarray(head.diffuse) * mix
        head.ambient[:] = np.asarray(head.ambient) * mix
        head.specular[:] = np.asarray(head.specular) * mix
        return True


class ObjectColor(Perturbation):
    """Shift every movable object's colour by `s * shift` along its own random direction in RGB space.

    Every libero_10 object is textured, and MuJoCo draws a texture multiplied by its material colour, which is white
    (1, 1, 1) for nearly all of them. So the shift acts as a gain on each colour channel of the texture: a component
    of +0.5 makes that channel 1.5x brighter, -0.5 halves it. The renderer honours material colours above 1, so the
    shift goes both ways; only negative channels are clipped, at zero. Geoms without a material are shifted alike.
    """
    name = "object_color"

    def begin(self, rng):
        # One direction per object, drawn in object order at the first edit; the generator is kept for that.
        self._rng = rng
        self.params = {"shift": self.s * self.max["shift"]}

    def edit_model(self, ctx):
        m = ctx.model
        shift = self.params["shift"]
        directions = []
        done_mats = set()
        for root in ctx.object_roots:
            delta = shift * _unit_vector(self._rng, 3)
            directions.append(np.round(delta / max(shift, 1e-12), 4).tolist())
            for g in ctx.object_geoms[root]:
                mat = int(m.geom_matid[g])
                if mat < 0:
                    m.geom_rgba[g][:3] = np.maximum(np.asarray(m.geom_rgba[g][:3]) + delta, 0.0)
                elif mat not in done_mats:
                    done_mats.add(mat)
                    m.mat_rgba[mat][:3] = np.maximum(np.asarray(m.mat_rgba[mat][:3]) + delta, 0.0)
        self.params["directions"] = directions
        return True


class CameraPose(Perturbation):
    """Orbit the main camera about the vertical axis through the point it looks at. The wrist camera is untouched.

    The orbit keeps the camera aimed at the same point of the table, at the same height and distance, so the scene
    stays centred. The orbit's pivot is where the optical axis meets the plane at the movable objects' mean height.

    The perturbed view must still show the robot and the objects. Every robot body, object and fixture whose origin
    the unperturbed camera sees (inside a margin of the frame) is checked against the orbited view. If any has left
    the frame, the camera is pulled straight back along its axis, in 1 cm steps up to `dolly_max_m`, until all are
    in again. A single orbit angle would not do: some libero_10 scenes already have an object at the frame's edge,
    so any orbit at all loses it. The pull-back is recorded as `dolly_m`, and anything still out of frame at the
    limit as `lost_points`, which scripts/render_perturbations.py checks is empty for every task.
    """
    name = "camera_pose"
    camera = "agentview"

    def begin(self, rng):
        end = self.max["orbit_deg_plus_one"] if self.s > 0 else self.max["orbit_deg_minus_one"]
        self.params = {"orbit_deg": self.s * end}

    def edit_model(self, ctx):
        cid = ctx.camera_id(self.camera)
        m = ctx.model
        if int(m.cam_bodyid[cid]) != 0:
            raise RuntimeError("camera %s is not fixed to the world, so its pose is not a world pose" % self.camera)
        pos = np.array(m.cam_pos[cid], dtype=np.float64)
        quat = np.array(m.cam_quat[cid], dtype=np.float64)
        names, points = ctx.key_points()
        z_plane = float(np.mean([ctx.data.xpos[r][2] for r in ctx.object_roots])) if ctx.object_roots else 0.9
        target = look_target(pos, quat, z_plane)
        new_pos, new_quat = orbit_camera(pos, quat, target, self.params["orbit_deg"])
        fovy = float(m.cam_fovy[cid])
        margin = self.max["frame_margin"]
        seen = in_frame(pos, quat, fovy, points, margin)
        back = _quat_to_mat(new_quat)[:, 2]  # the camera's +z axis points away from what it looks at
        dolly = 0.0
        while True:
            still = in_frame(new_pos + dolly * back, new_quat, fovy, points, margin)
            if not (seen & ~still).any() or dolly >= self.max["dolly_max_m"] - 1e-9:
                break
            dolly = round(dolly + 0.01, 2)
        new_pos = new_pos + dolly * back
        self.params["pivot"] = np.round(target, 4).tolist()
        self.params["dolly_m"] = dolly
        self.params["lost_points"] = [n for n, a, b in zip(names, seen, still) if a and not b]
        m.cam_pos[cid] = new_pos
        m.cam_quat[cid] = new_quat
        return True


class ObjectMass(Perturbation):
    """Make every movable object heavier, with its inertia scaled alike so it stays a consistent rigid body."""
    name = "object_mass"

    def begin(self, rng):
        self.params = {"factor": signed_factor(self.s, self.max["factor_minus_one"], self.max["factor_plus_one"])}

    def edit_model(self, ctx):
        f = self.params["factor"]
        m = ctx.model
        for bodies in ctx.object_bodies.values():
            for b in bodies:
                m.body_mass[b] = m.body_mass[b] * f
                m.body_inertia[b] = np.asarray(m.body_inertia[b]) * f
        return True


class ObjectFriction(Perturbation):
    """Change every movable object's sliding friction: slippery below zero, grippier above.

    MuJoCo combines two geoms' friction by taking the larger, so lowering an object's friction alone would change
    nothing against the gripper's pads. The object's geoms are therefore also given a higher contact priority,
    which makes their friction the one every contact uses.
    """
    name = "object_friction"

    def begin(self, rng):
        self.params = {"factor": signed_factor(self.s, self.max["factor_minus_one"], self.max["factor_plus_one"])}

    def edit_model(self, ctx):
        f = self.params["factor"]
        m = ctx.model
        for geoms in ctx.object_geoms.values():
            for g in geoms:
                m.geom_friction[g, 0] = m.geom_friction[g, 0] * f
                m.geom_priority[g] = max(int(m.geom_priority[g]), 10)
        return True


class JointDamping(Perturbation):
    """Change the damping of the seven arm joints. The gripper fingers are untouched."""
    name = "joint_damping"

    def begin(self, rng):
        self.params = {"factor": signed_factor(self.s, self.max["factor_minus_one"], self.max["factor_plus_one"])}

    def edit_model(self, ctx):
        for dof in ctx.arm_dofs:
            ctx.model.dof_damping[dof] = ctx.model.dof_damping[dof] * self.params["factor"]
        return True


class ObjectPosition(Perturbation):
    """Shift every movable object's start on the table plane by a fixed distance in a drawn direction.

    A shift that puts an object into another body is redrawn, up to a fixed number of tries; an object for which
    every try collides keeps its stored position, and that is recorded in the parameters rather than hidden.
    """
    name = "object_position"
    tries = 20
    penetration_m = 0.003

    def begin(self, rng):
        self._rng = rng
        self.params = {"shift_m": self.s * self.max["shift_m"]}

    @staticmethod
    def _penetrating_pairs(ctx, geoms, tol):
        """Pairs of (own geom, other body) in contact deeper than `tol`."""
        d = ctx.data
        out = set()
        own = set(geoms)
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if float(c.dist) >= -tol or ((g1 in own) == (g2 in own)):
                continue
            mine, other = (g1, g2) if g1 in own else (g2, g1)
            out.add((mine, int(ctx.model.geom_bodyid[other])))
        return out

    def edit_scene(self, ctx, rng):
        shift = self.params["shift_m"]
        d = ctx.data
        moved, kept = [], []
        for root in ctx.object_roots:
            adr = ctx.object_free_qpos.get(root)
            if adr is None:
                continue
            geoms = ctx.object_geoms[root]
            ctx.sim.forward()
            before = self._penetrating_pairs(ctx, geoms, self.penetration_m)
            origin = np.array(d.qpos[adr:adr + 2], dtype=np.float64)
            placed = False
            for _ in range(self.tries):
                theta = float(self._rng.uniform(0.0, 2.0 * math.pi))
                d.qpos[adr:adr + 2] = origin + shift * np.array([math.cos(theta), math.sin(theta)])
                ctx.sim.forward()
                if not (self._penetrating_pairs(ctx, geoms, self.penetration_m) - before):
                    placed = True
                    moved.append(round(math.degrees(theta), 1))
                    break
            if not placed:
                d.qpos[adr:adr + 2] = origin
                ctx.sim.forward()
                kept.append(int(root))
        self.params["directions_deg"] = moved
        self.params["unshifted_bodies"] = kept
        return bool(moved)


class Language(Perturbation):
    """Replace the instruction with a paraphrase. Fixed per environment, not per episode; see paraphrases.py."""
    name = "language"

    def tier(self) -> int:
        return max(1, int(math.ceil(self.s * self.max["tier"] - 1e-9)))


CLASSES = {c.name: c for c in (Brightness, Blur, LightTemperature, ObjectColor, CameraPose, ObjectMass, ObjectFriction,
                               JointDamping, ObjectPosition, Language)}
assert set(CLASSES) == set(FAMILY_IDS) == set(SEVERITY_ONE) == set(RANGES)


# ---------------------------------------------------------------------------------------------------------------

class PerturbationWrapper(gym.Wrapper):
    """Applies the configured perturbations to one LIBERO environment. Wraps LeRobot's `LiberoEnv` directly.

    `set_severities` changes the configuration; it takes effect at the next reset, so an episode never changes
    severity part way through. The language paraphrase is read through `task_description`, which callers read once
    when they build the environment's prompts, so read the prompts again after changing it.
    """

    _FORWARD_ATTRS = ("init_state_id", "_reset_stride")

    def __init__(self, env, suite_name: str, task_id: int, severities: Optional[dict] = None, seed: int = 0,
                 split: str = "eval"):
        super().__init__(env)
        if split not in SPLIT_IDS:
            raise ValueError("split must be one of %s, got %r" % (sorted(SPLIT_IDS), split))
        self._suite = suite_name
        self._task_id = int(task_id)
        self._seed = int(seed)
        self._split = split
        self._visits: Dict[int, int] = {}
        self._active: List[Perturbation] = []
        self._severities: Dict[str, float] = {}
        self.last_perturbation: dict = {}
        self.set_severities(severities or {})

    def __setattr__(self, name, value):
        # The episode cap outside this wrapper forwards these writes one level down; pass them on to the
        # environment that reads them, as the cap does, rather than keeping a copy here that nothing reads.
        if name in PerturbationWrapper._FORWARD_ATTRS and "env" in self.__dict__:
            setattr(self.env, name, value)
        else:
            super().__setattr__(name, value)

    def set_severities(self, severities: dict) -> dict:
        sev = validate_severities(severities)
        if "language" in sev:
            # Refused here, at configuration, rather than at the first reset.
            paraphrase(self._suite, self._task_id, 1, 0)
        self._severities = sev
        self._active = [CLASSES[name](value) for name, value in sorted(sev.items(), key=lambda kv: FAMILY_IDS[kv[0]])]
        return dict(sev)

    def get_severities(self) -> dict:
        return dict(self._severities)

    @property
    def task_description(self) -> str:
        base = self.env.unwrapped.task_description
        for p in self._active:
            if isinstance(p, Language):
                rng = episode_rng(self._seed, "language", self._suite, self._task_id, 0, self._split, 0)
                return paraphrase(self._suite, self._task_id, p.tier(), int(rng.integers(1 << 30)))
        return base

    def _pixels(self, obs):
        pix = [p for p in self._active if type(p).edit_pixels is not Perturbation.edit_pixels]
        if not pix or not isinstance(obs, dict) or "pixels" not in obs:
            return obs
        cams = obs["pixels"]
        for cam in list(cams):
            img = cams[cam]
            for p in pix:
                img = p.edit_pixels(img)
            cams[cam] = img
        return obs

    def reset(self, **kwargs):
        le = self.env.unwrapped
        states = getattr(le, "_init_states", None)
        n_states = len(states) if states is not None else 1
        state = int(getattr(le, "init_state_id", 0)) % max(1, n_states)
        obs, info = self.env.reset(**kwargs)
        if not self._active:
            self.last_perturbation = {}
            return obs, info

        if self._split == "train":
            repeat = self._visits.get(state, 0)
            self._visits[state] = repeat + 1
        else:
            repeat = 0
        rngs = {p.name: episode_rng(self._seed, p.name, self._suite, self._task_id, state, self._split, repeat)
                for p in self._active}
        for p in self._active:
            p.begin(rngs[p.name])

        renv = le._env.env
        ctx = None
        touched = moved = False
        for p in self._active:
            if type(p).edit_model is not Perturbation.edit_model:
                ctx = ctx or SimContext(renv)
                touched |= bool(p.edit_model(ctx))
        for p in self._active:
            if type(p).edit_scene is not Perturbation.edit_scene:
                ctx = ctx or SimContext(renv)
                moved |= bool(p.edit_scene(ctx, rngs[p.name]))
        if moved:
            for _ in range(SETTLE_STEPS):
                le._env.step(_DUMMY_ACTION)
        if touched or moved:
            ctx.sim.forward()
            obs = le._format_raw_obs(renv._get_observations(force_update=True))

        self.last_perturbation = {
            "state": state, "repeat": repeat, "split": self._split, "seed": self._seed,
            "severities": dict(self._severities),
            "params": {p.name: _plain(p.params) for p in self._active if not isinstance(p, Language)},
        }
        info = dict(info)
        info["perturbation"] = self.last_perturbation
        return self._pixels(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._pixels(obs), reward, terminated, truncated, info


def _plain(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        out[k] = v
    return out


def describe() -> List[Tuple[str, dict]]:
    """The perturbations in application order, with what severity one means for each."""
    return [(name, dict(SEVERITY_ONE[name])) for name in sorted(FAMILY_IDS, key=FAMILY_IDS.get)]
