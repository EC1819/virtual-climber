"""Work out where every part of the climber is, from the hip point and targets."""

import math
from dataclasses import dataclass

from kinematics import Limb, solve_limb

# These numbers are only for looks. The rules use limb_roots and nothing else here.

# How far the body hangs away from the wall, as a part of the height.
SHOULDER_DEPTH = 0.16
HIP_DEPTH = 0.13
# The part of the deepest possible depth that a limb may use. Below 1, so that
# a limb never has to be completely straight to get there.
DEPTH_ROOM = 0.8

# Where the joints like to point to: (outward, up). Outward is away from the body.
ELBOW_DIRECTION = (0.45, -0.90)
KNEE_DIRECTION = (1.0, 0.35)

# The most a shoulder or hip moves along with its limb, as a part of the height.
SHOULDER_SHIFT = 0.035
HIP_SHIFT = 0.018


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


def move_shoulder(body, shoulder, hand):
    """Pull a shoulder toward its hand. The further the reach, the stronger.

    A hand below the shoulder pulls it sideways, but not down.
    """
    distance = math.dist(shoulder, hand)
    if distance == 0:
        return shoulder
    stretch = min(distance / body.arm_length, 1)
    shift = SHOULDER_SHIFT * body.height * stretch**2
    x, y = shoulder
    return (
        x + shift * (hand[0] - x) / distance,
        y + shift * max(hand[1] - y, 0) / distance,
    )


def move_hip(body, hip, foot):
    """Lift a hip. The more its leg is bent, the higher."""
    stretch = min(math.dist(hip, foot) / body.leg_length, 1)
    x, y = hip
    return (x, y + HIP_SHIFT * body.height * (1 - stretch))


def limb_depth(wanted_depth, root, target, length):
    """How far the root hangs from the wall. A stretched limb has less room."""
    distance = math.dist(root, target)  # flat on the wall
    if distance >= length:
        return 0.0
    return min(wanted_depth, DEPTH_ROOM * math.sqrt(length**2 - distance**2))


def solve_limb_3d(body, name, root, target):
    """Place one limb with depth. root and target are flat (x, y) points."""
    if name.endswith("hand"):
        upper, lower = body.upper_arm, body.forearm
        root = move_shoulder(body, root, target)
        wanted_depth = SHOULDER_DEPTH * body.height
        outward, up = ELBOW_DIRECTION
    else:
        upper, lower = body.thigh, body.lower_leg
        root = move_hip(body, root, target)
        wanted_depth = HIP_DEPTH * body.height
        outward, up = KNEE_DIRECTION

    if name.startswith("left"):
        outward = -outward
    depth = limb_depth(wanted_depth, root, target, upper + lower)
    # Hands and feet are on the wall, so their depth is 0.
    return solve_limb((*root, depth), (*target, 0.0), upper, lower, (outward, up, 0.0))


def seen_from_the_front(limb):
    """The same limb without depth, because we look straight at the wall."""
    return Limb(limb.root[:2], limb.joint[:2], limb.end[:2], limb.reached)


def build_pose(body, hip_center, targets):
    """Build a pose with an upright torso.

    targets maps limb names to the (x, y) the hand or foot should be on.
    A limb without a target hangs straight down.
    """
    limbs = {}
    for name, root in limb_roots(body, hip_center).items():
        length = body.arm_length if name.endswith("hand") else body.leg_length
        hanging = (root[0], root[1] - length)
        target = targets.get(name, hanging)
        limbs[name] = seen_from_the_front(solve_limb_3d(body, name, root, target))

    left, right = limbs["left_hand"].root, limbs["right_hand"].root
    shoulder_center = ((left[0] + right[0]) / 2, (left[1] + right[1]) / 2)
    return Pose(hip_center, shoulder_center, limbs)
