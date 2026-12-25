import math

import pytest

from body import build_body
from pose import build_pose, limb_roots, solve_limb_3d

BODY = build_body({"height": 160.7})
HIP_CENTER = (100, 100)


@pytest.mark.parametrize("hand_offset", [40, -40])  # above and below the shoulders
def test_elbows_and_knees_bend_outward(hand_offset):
    roots = limb_roots(BODY, HIP_CENTER)
    targets = {
        "left_hand": (roots["left_hand"][0], roots["left_hand"][1] + hand_offset),
        "right_hand": (roots["right_hand"][0], roots["right_hand"][1] + hand_offset),
        "left_foot": (roots["left_foot"][0], roots["left_foot"][1] - 60),
        "right_foot": (roots["right_foot"][0], roots["right_foot"][1] - 60),
    }

    limbs = build_pose(BODY, HIP_CENTER, targets).limbs

    for name, limb in limbs.items():
        assert limb.reached
        assert limb.end == pytest.approx(targets[name])
        if name.startswith("left"):
            assert limb.joint[0] < limb.root[0]
        else:
            assert limb.joint[0] > limb.root[0]


def test_limb_without_a_target_hangs_straight_down():
    limb = build_pose(BODY, HIP_CENTER, {}).limbs["left_hand"]

    assert limb.end[0] == pytest.approx(limb.root[0])
    assert math.dist(limb.root, limb.end) == pytest.approx(BODY.arm_length)


# Holds in every direction, near and far, as (x, y) from the shoulder or hip.
OFFSETS = [(0, 50), (30, 40), (-30, 40), (45, 0), (-20, -5), (15, -30), (-25, -50)]


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("name", ["left_hand", "right_hand", "left_foot", "right_foot"])
def test_a_limb_ends_on_its_hold_and_its_parts_keep_their_length(name, offset):
    root = limb_roots(BODY, HIP_CENTER)[name]
    hold = (root[0] + offset[0], root[1] + offset[1])
    if name.endswith("hand"):
        upper, lower = BODY.upper_arm, BODY.forearm
    else:
        upper, lower = BODY.thigh, BODY.lower_leg

    limb = solve_limb_3d(BODY, name, root, hold)

    assert limb.reached
    assert limb.end == pytest.approx((*hold, 0))
    assert math.dist(limb.root, limb.joint) == pytest.approx(upper)
    assert math.dist(limb.joint, limb.end) == pytest.approx(lower)
    assert build_pose(BODY, HIP_CENTER, {name: hold}).limbs[name].end == (
        pytest.approx(hold)
    )


def test_depth_is_the_normal_one_unless_the_limb_is_stretched():
    shoulder = limb_roots(BODY, HIP_CENTER)["left_hand"]

    def depth(distance):
        hand = (shoulder[0], shoulder[1] - distance)  # below: no shoulder shift
        return solve_limb_3d(BODY, "left_hand", shoulder, hand).root[2]

    length = BODY.arm_length
    assert depth(30) == pytest.approx(0.16 * BODY.height)
    assert depth(0.98 * length) == pytest.approx(0.8 * length * math.sqrt(1 - 0.98**2))
    assert depth(length + 20) == 0


def test_shoulders_move_toward_their_hands_but_never_down():
    roots = limb_roots(BODY, HIP_CENTER)
    left, right = roots["left_hand"], roots["right_hand"]
    # The left arm reaches fully up, the right one half its length down and out.
    part = 0.5 * BODY.arm_length
    targets = {
        "left_hand": (left[0], left[1] + BODY.arm_length),
        "right_hand": (right[0] + 0.6 * part, right[1] - 0.8 * part),
    }
    pose = build_pose(BODY, HIP_CENTER, targets)

    most = 0.035 * BODY.height
    new_left = (left[0], left[1] + most)
    new_right = (right[0] + 0.6 * most * 0.5**2, right[1])
    assert pose.limbs["left_hand"].root == pytest.approx(new_left)
    assert pose.limbs["right_hand"].root == pytest.approx(new_right)
    middle = [(a + b) / 2 for a, b in zip(new_left, new_right)]
    assert pose.shoulder_center == pytest.approx(middle)


def test_a_hip_comes_up_when_its_leg_bends():
    hip = limb_roots(BODY, HIP_CENTER)["left_foot"]
    hold = (hip[0], hip[1] - 0.6 * BODY.leg_length)
    pose = build_pose(BODY, HIP_CENTER, {"left_foot": hold})

    lifted = (hip[0], hip[1] + 0.4 * 0.018 * BODY.height)
    assert pose.limbs["left_foot"].root == pytest.approx(lifted)
    assert pose.hip_center == HIP_CENTER  # the body itself stays where the rules say


def test_a_hand_on_the_shoulder_does_not_crash():
    shoulder = limb_roots(BODY, HIP_CENTER)["left_hand"]
    limb = build_pose(BODY, HIP_CENTER, {"left_hand": shoulder}).limbs["left_hand"]

    assert limb.end == pytest.approx(shoulder)
