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


def build_pose(body, hip_center, targets):
    """Build a pose with an upright torso.

    targets maps limb names to the (x, y) the hand or foot should be on.
    A limb without a target hangs straight down.
    """
    arm = (body.upper_arm, body.forearm)
    leg = (body.thigh, body.lower_leg)

    # Elbows and knees bend outward. Arms reach up and legs reach down, so the
    # "left of the line" side is swapped between the arm and leg of one side.
    parts_and_bend = {
        "left_hand": (*arm, BEND_LEFT),
        "right_hand": (*arm, BEND_RIGHT),
        "left_foot": (*leg, BEND_RIGHT),
        "right_foot": (*leg, BEND_LEFT),
    }

    limbs = {}
    for name, root in limb_roots(body, hip_center).items():
        upper, lower, bend = parts_and_bend[name]
        hanging = (root[0], root[1] - upper - lower)
        limbs[name] = solve_limb(root, targets.get(name, hanging), upper, lower, bend)

    x, hip_y = hip_center
    return Pose(hip_center, (x, hip_y + body.torso), limbs)
