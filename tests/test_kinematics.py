import math

import pytest

from kinematics import BEND_LEFT, BEND_RIGHT, solve_limb


def test_joint_bends_to_the_chosen_side():
    # The worked example: parts of 3 and 4, target 5 away.
    left = solve_limb((0, 0), (5, 0), 3, 4, BEND_LEFT)
    right = solve_limb((0, 0), (5, 0), 3, 4, BEND_RIGHT)

    assert left.joint == pytest.approx((1.8, 2.4))
    assert right.joint == pytest.approx((1.8, -2.4))
    assert left.end == pytest.approx((5, 0))
    assert left.reached and right.reached


@pytest.mark.parametrize("target", [(14, 23), (6, 23), (10, 14), (4, 18)])
def test_part_lengths_never_change(target):
    limb = solve_limb((10, 20), target, 3, 4, BEND_LEFT)

    assert limb.reached
    assert limb.end == pytest.approx(target)
    assert math.dist(limb.root, limb.joint) == pytest.approx(3)
    assert math.dist(limb.joint, limb.end) == pytest.approx(4)


def test_target_too_far_away_gives_a_straight_limb():
    limb = solve_limb((0, 0), (9, 0), 3, 4, BEND_LEFT)

    assert not limb.reached
    assert limb.joint == pytest.approx((3, 0))
    assert limb.end == pytest.approx((7, 0))


def test_target_exactly_at_full_reach_is_reached():
    limb = solve_limb((0, 0), (7, 0), 3, 4, BEND_LEFT)

    assert limb.reached
    assert limb.end == pytest.approx((7, 0))


def test_target_too_close_gives_a_folded_limb():
    limb = solve_limb((0, 0), (0.5, 0), 3, 4, BEND_LEFT)

    assert not limb.reached
    assert limb.joint == pytest.approx((-3, 0))
    assert limb.end == pytest.approx((1, 0))


def test_target_on_the_root_does_not_crash():
    limb = solve_limb((0, 0), (0, 0), 3, 4, BEND_LEFT)

    assert not limb.reached
    assert math.dist(limb.root, limb.end) == pytest.approx(1)
