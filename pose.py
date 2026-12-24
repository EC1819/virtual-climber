"""Work out where every part of the climber is, from the hip point and targets."""

from dataclasses import dataclass

from kinematics import BEND_LEFT, BEND_RIGHT, solve_limb


@dataclass(frozen=True)
class Pose:
    hip_center: tuple
    shoulder_center: tuple
    limbs: dict  # limb name -> Limb


def limb_roots(body, hip_center):
    """Where each limb starts: the shoulders and hips, with an upright torso.

    hip_center is the midpoint between the hips. Its x and y can be single
    numbers, or numpy arrays to work out many body positions at once.
    """
    x, hip_y = hip_center
    shoulder_y = hip_y + body.torso
    half_shoulders = body.shoulder_width / 2
    half_hips = body.hip_width / 2
    return {
        "left_hand": (x - half_shoulders, shoulder_y),
        "right_hand": (x + half_shoulders, shoulder_y),
        "left_foot": (x - half_hips, hip_y),
        "right_foot": (x + half_hips, hip_y),
    }


def solve_limb_outward(name, root, target, upper, lower):
    """Place a limb so that its elbow or knee points away from the body.

    There are two ways to bend, one on each side of the line from the root to
    the target. For a left limb we want the joint furthest left, and for a right
    limb the one furthest right.
    """
    options = [
        solve_limb(root, target, upper, lower, bend) for bend in (BEND_LEFT, BEND_RIGHT)
    ]
    if name.startswith("left"):
        return min(options, key=lambda limb: limb.joint[0])
    return max(options, key=lambda limb: limb.joint[0])


def build_pose(body, hip_center, targets):
    """Build a pose with an upright torso.

    targets maps limb names to the (x, y) the hand or foot should be on.
    A limb without a target hangs straight down.
    """
    arm = (body.upper_arm, body.forearm)
    leg = (body.thigh, body.lower_leg)

    parts = {"left_hand": arm, "right_hand": arm, "left_foot": leg, "right_foot": leg}

    limbs = {}
    for name, root in limb_roots(body, hip_center).items():
        upper, lower = parts[name]
        hanging = (root[0], root[1] - upper - lower)
        target = targets.get(name, hanging)
        limbs[name] = solve_limb_outward(name, root, target, upper, lower)

    x, hip_y = hip_center
    return Pose(hip_center, (x, hip_y + body.torso), limbs)
