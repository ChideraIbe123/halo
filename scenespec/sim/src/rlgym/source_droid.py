"""Real-episode state source for the reward harness: DROID robot signals (v1, no vision).

gripper.tcp   hand frame from `cartesian_position` (= MuJoCo Panda hand frame to <0.1 mm, step 4a) plus the
              Robotiq 2F-85 pinch offset 0.145 m along the hand z axis (DROID's gripper; not the Franka hand).
closed_cmd    commanded gripper > 0.5; blocked = measured settled (|change| < 0.01 over 3 frames) short of fully
              closed (< 0.95) while commanded closed -- the contact evidence used by the step-2a detector.
objects       the step's object: position = TCP while grasped; before the first grasp, `hindsight=True` uses the
              grasp point (valid only for scoring recorded demonstrations; a causal source must use vision).
              After release the object stays where it was released. Destination boxes: None until vision.
support_z     lowest TCP height at a grasp minus 1 cm (hindsight estimate) until the table fit is wired in.
"""
import numpy as np

FINGERTIP_M = 0.145  # DROID uses a Robotiq 2F-85: pinch point 0.145 m from the flange (Menagerie 2f85 'pinch' site)


def tcp_positions(cart, offset=None):
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_euler("xyz", cart[:, 3:6]).as_matrix()
    return cart[:, :3] + rot[:, :, 2] * (FINGERTIP_M if offset is None else offset)


def droid_states(cart, grip_cmd, grip_meas, fps, object_name, destination=None, destination_aabb=None, hindsight=True,
                 relation="inside"):
    tcp = tcp_positions(cart)
    closed = grip_cmd > 0.5
    settled = np.zeros(len(grip_meas), bool)
    settled[3:] = np.abs(grip_meas[3:] - grip_meas[:-3]) < 0.01
    blocked = closed & settled & (grip_meas < 0.95) & (grip_meas > 0.05)
    grasp_frames = np.flatnonzero(blocked)
    support_z = float(tcp[grasp_frames, 2].min() - 0.01) if len(grasp_frames) else None
    obj_pos = tcp[grasp_frames[0]].copy() if (hindsight and len(grasp_frames)) else None
    states = []
    released = False
    for i in range(len(tcp)):
        if blocked[i]:
            obj_pos = tcp[i].copy()
            released = False
        elif obj_pos is not None and i > 0 and blocked[i - 1] and not released:
            # settle on release: the object drops to the support under it (destination footprint, else the table)
            released = True
            if destination_aabb is not None and np.all(obj_pos[:2] >= destination_aabb[0][:2]) and np.all(obj_pos[:2] <= destination_aabb[1][:2]):
                # inside -> rests on the container floor; on_top -> rests on the destination's top surface
                obj_pos[2] = float(destination_aabb[1][2] if relation == "on_top" else destination_aabb[0][2]) + 0.02
            elif support_z is not None:
                obj_pos[2] = support_z + 0.02
        objects = {object_name: {"pos": None if obj_pos is None else obj_pos.copy(), "aabb": None, "grasped": None}}
        if destination:
            objects[destination] = {"pos": None if destination_aabb is None else np.mean(destination_aabb, 0),
                                    "aabb": destination_aabb, "grasped": False}
        states.append({"t": i / fps, "gripper": {"tcp": tcp[i], "closed_cmd": bool(closed[i]), "blocked": bool(blocked[i])},
                       "objects": objects, "support_z": support_z})
    return states
