"""What a factor of a plan may set: scene parameters, simulator settings and the object itself, and the standard
conditions every suite runs on one physical scale.

The simulator setting names are a contract with the runner: do not rename them. "scale" settings multiply the
simulator's normal value (normal 1.0); "error" and "nudge" settings are offsets (normal 0).
"""

FPS = 15

# kind "num": a level is {"low", "high"} inside `limits`; kind "cat": a level is {"values": [...]} from `values`.
SCENE_PARAMS = {
    "object_yaw_deg": dict(
        kind="num",
        limits=(-90.0, 90.0),
        applies="scene",
        doc='the object\'s turn about the vertical axis in degrees (0 = its length along +x, away from the robot). A level may add "both_signs": true to draw the sign at random, so [40, 70] gives -70..-40 or 40..70',
    ),
    "object_size_scale": dict(
        kind="num",
        limits=(0.25, 4.0),
        applies="scene",
        doc="multiplier on all three object extents the language model wrote",
    ),
    "object_length_scale": dict(
        kind="num", limits=(0.25, 4.0), applies="scene", doc="multiplier on the object's longest extent only"
    ),
    "target_size_scale": dict(
        kind="num",
        limits=(0.25, 4.0),
        applies="scene",
        doc="multiplier on the target's half-width (inner half-width of a container)",
    ),
    "target_height_scale": dict(
        kind="num",
        limits=(0.25, 4.0),
        applies="scene",
        doc="multiplier on the target's height (wall height of a container, thickness of a surface)",
    ),
    "object_stance": dict(
        kind="cat",
        values=("as_written", "flat", "on_end"),
        applies="scene",
        doc="as_written keeps the extents as written; flat lays the object on its largest face (longest extent along its own x, smallest vertical); on_end stands it on its smallest face (longest extent vertical)",
    ),
}

# role: scale (multiplier, normal 1.0), error (offset size, normal 0), nudge (normal 0), direction / frame (drawn by
# code when the plan gives only the size), scene (format 3 geometry parameter), cat (categorical), variant.
SIM = {
    "obs_noise_m": dict(
        role="error",
        limits=(0.0, 0.05),
        family="sees_badly",
        doc="random error in metres on the object position the policy reads, drawn afresh every frame",
    ),
    "obs_bias_m": dict(
        role="error",
        limits=(0.0, 0.10),
        family="sees_badly",
        pair=("obs_bias_deg",),
        doc="a constant offset of this size in metres on the object position the policy reads (code draws its table-plane direction obs_bias_deg)",
    ),
    "obs_bias_deg": dict(
        role="direction",
        limits=(-180.0, 180.0),
        family="sees_badly",
        size="obs_bias_m",
        doc="direction of obs_bias_m in the table plane, degrees (0 = +x away from the robot, 90 = +y to its left); drawn uniformly by code unless set",
    ),
    "obs_dropout": dict(
        role="error",
        limits=(0.0, 0.95),
        family="sees_badly",
        doc="chance per frame, 0 to 1, that the reading is stale (the policy gets the previous frame's position again)",
    ),
    "obs_delay_frames": dict(
        role="error",
        limits=(0, 30),
        integer=True,
        family="sees_badly",
        doc=f"whole frames of lag on the object reading (the policy runs at {FPS} frames a second)",
    ),
    "friction_table_scale": dict(
        role="scale",
        limits=(0.02, 3.0),
        family="world_differs",
        doc="multiplier on the friction between object and table",
    ),
    "friction_finger_scale": dict(
        role="scale",
        limits=(0.02, 3.0),
        family="world_differs",
        doc="multiplier on the friction between object and fingers",
    ),
    "object_mass_scale": dict(
        role="scale",
        limits=(0.1, 10.0),
        family="world_differs",
        doc="multiplier on the object mass the simulator derives from its volume",
    ),
    "grip_force_scale": dict(
        role="scale", limits=(0.05, 3.0), family="robot_off", doc="multiplier on the gripper's closing force"
    ),
    "action_noise_m": dict(
        role="error",
        limits=(0.0, 0.03),
        family="robot_off",
        doc="random error in metres on the commanded fingertip position, drawn afresh every frame",
    ),
    "action_delay_frames": dict(
        role="error",
        limits=(0, 30),
        integer=True,
        family="robot_off",
        doc="whole frames of lag between a command and its execution",
    ),
    "calibration_offset_m": dict(
        role="error",
        limits=(0.0, 0.05),
        family="robot_off",
        pair=("calibration_deg",),
        doc="camera-to-robot calibration error: the policy reads both the object and the target shifted by this many metres in direction calibration_deg (drawn by code), so the hand aims beside them; commands are not shifted",
    ),
    "calibration_deg": dict(
        role="direction",
        limits=(-180.0, 180.0),
        family="robot_off",
        size="calibration_offset_m",
        doc="direction of calibration_offset_m in the table plane, degrees; drawn uniformly by code unless set",
    ),
    "nudge_slide_m": dict(
        role="nudge",
        limits=(0.0, 0.25),
        family="changes_mid_task",
        pair=("nudge_deg", "nudge_frame"),
        doc="the object is knocked so that it slides about this many metres before the pickup (0 is none; code draws the direction nudge_deg and the frame nudge_frame)",
    ),
    "nudge_deg": dict(
        role="direction",
        limits=(-180.0, 180.0),
        family="changes_mid_task",
        size="nudge_slide_m",
        doc="direction of the nudge in the table plane, degrees; drawn uniformly by code unless set",
    ),
    "nudge_frame": dict(
        role="frame",
        limits=(3, 12),
        integer=True,
        family="changes_mid_task",
        size="nudge_slide_m",
        doc="frame at which the nudge happens, a whole number from 3 to 12, before the pickup; drawn uniformly by code unless set",
    ),
}
SCENE = {
    k: dict(
        SCENE_PARAMS[k],
        role="cat" if SCENE_PARAMS[k]["kind"] == "cat" else ("scale" if k.endswith("_scale") else "scene"),
        family="scene_unexpected",
    )
    for k in SCENE_PARAMS
}
VARIANT = "object_variant"
SETTINGS = {
    **SCENE,
    **SIM,
    VARIANT: dict(
        role="variant",
        family="object_differs",
        doc="the object itself is replaced: a level is a list of other object names from the list below; code picks one per case and uses the size the language model wrote for it",
    ),
}
NORMAL = {"scale": 1.0, "error": 0.0, "nudge": 0.0}
SIM_NAMES = frozenset(SIM)
DRAWN = {"direction": (-180.0, 180.0), "frame": (3, 12)}

FAMILIES = {
    "sees_badly": "the robot sees badly (dark room, glare, something in front of the camera, a bumped camera)",
    "world_differs": "the world behaves differently (a slippery or sticky table, worn or dusty finger pads, a heavier or lighter object)",
    "robot_off": "the robot itself is off (weak grip, jittery or laggy control, a calibration error)",
    "changes_mid_task": "things change mid-task (someone or something bumps the object before the pickup)",
    "scene_unexpected": "the scene is not as expected (where things stand, how the object is turned or lies, sizes, fit, reach)",
    "object_differs": "the object itself is different (another object that could be used in this task in place of the original)",
}
FAMILY_IDS = tuple(FAMILIES) + ("task_specific",)
MEASURE_FAMILIES = ("scene_unexpected", "task_specific")
STANCES = ("as_written", "on_end", "flat")

REST = "objects the planner did not group"

cm = lambda v: f"{100 * v:g} cm"  # noqa: E731
times = lambda v: f"{v:g} times normal"  # noqa: E731
frames = lambda v: f"{v:g} frames ({v / FPS:.2f} s)"  # noqa: E731
# setting: (factor name, what the level's number means, the levels after the normal one, how to print a level)
STANDARD = {
    "obs_noise_m": (
        "reading_jitter",
        "random error on the object position the policy reads, fresh every frame",
        (0.0025, 0.005, 0.01, 0.02, 0.03),
        cm,
    ),
    "obs_bias_m": (
        "reading_offset",
        "constant offset on the object position the policy reads",
        (0.005, 0.01, 0.015, 0.02, 0.03, 0.045),
        cm,
    ),
    "obs_dropout": (
        "stale_readings",
        "share of frames whose reading is the previous one",
        (0.25, 0.5, 0.9),
        lambda v: f"{100 * v:g}% of frames",
    ),
    "obs_delay_frames": ("late_readings", "age of the reading", (2, 5, 10), frames),
    "friction_table_scale": ("table_friction", "friction between object and table", (2.0, 0.25, 0.05), times),
    "friction_finger_scale": ("pad_friction", "friction between object and finger pads", (0.5, 0.2, 0.1, 0.03), times),
    "object_mass_scale": ("object_mass", "mass of the object", (0.5, 2.5, 6.0), times),
    "grip_force_scale": ("grip_force", "closing force of the gripper", (0.6, 0.3, 0.15, 0.075), times),
    "action_noise_m": (
        "command_jitter",
        "random error on the commanded fingertip position, fresh every frame",
        (0.0025, 0.005, 0.01, 0.02),
        cm,
    ),
    "action_delay_frames": ("command_delay", "frames between a command and its execution", (1, 2, 3, 5, 8), frames),
    "calibration_offset_m": (
        "calibration_error",
        "camera-to-robot error: object and target both read shifted",
        (0.005, 0.01, 0.015, 0.02, 0.03, 0.045),
        cm,
    ),
    "nudge_slide_m": (
        "knock",
        "the object is knocked before the pickup, hard enough to slide this far",
        (0.01, 0.03, 0.06, 0.12),
        cm,
    ),
}
