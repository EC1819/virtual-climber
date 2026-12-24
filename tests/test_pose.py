import math

import pytest

from body import build_body
from pose import build_pose, limb_roots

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
