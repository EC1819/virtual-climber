"""Work out where every part of the climber is, from the hip point and targets."""

from dataclasses import dataclass

from kinematics import BEND_LEFT, BEND_RIGHT, solve_limb


@dataclass(frozen=True)
class Pose:
    hip_center: tuple
    shoulder_center: tuple
    limbs: dict  # limb name -> Limb


def build_pose(body, hip_center, targets):
    """Build a pose with an upright torso.

    hip_center is the midpoint between the hips.
    targets maps each limb name to the (x, y) its hand or foot should be on.
    """
    x, hip_y = hip_center
    shoulder_y = hip_y + body.torso
    half_shoulders = body.shoulder_width / 2
    half_hips = body.hip_width / 2

    left_shoulder = (x - half_shoulders, shoulder_y)
    right_shoulder = (x + half_shoulders, shoulder_y)
    left_hip = (x - half_hips, hip_y)
    right_hip = (x + half_hips, hip_y)

    arm = (body.upper_arm, body.forearm)
    leg = (body.thigh, body.lower_leg)

    # Elbows and knees bend outward. Arms reach up and legs reach down, so the
    # "left of the line" side is swapped between the arm and leg of one side.
    limbs = {
        "left_hand": solve_limb(left_shoulder, targets["left_hand"], *arm, BEND_LEFT),
        "right_hand": solve_limb(right_shoulder, targets["right_hand"], *arm, BEND_RIGHT),
        "left_foot": solve_limb(left_hip, targets["left_foot"], *leg, BEND_RIGHT),
        "right_foot": solve_limb(right_hip, targets["right_foot"], *leg, BEND_LEFT),
    }
    return Pose(hip_center, (x, shoulder_y), limbs)
