import math

import pytest

from kinematics import TOWARD_US, UP, solve_limb

DOWN = (0, -1, 0)


def test_joint_bends_in_the_wanted_direction():
    # The worked example: parts of 3 and 4, target 5 away.
    up = solve_limb((0, 0, 0), (5, 0, 0), 3, 4, UP)
    down = solve_limb((0, 0, 0), (5, 0, 0), 3, 4, DOWN)

    assert up.joint == pytest.approx((1.8, 2.4, 0))
    assert down.joint == pytest.approx((1.8, -2.4, 0))
    assert up.end == pytest.approx((5, 0, 0))
    assert up.reached and down.reached


def test_joint_can_point_toward_us():
    limb = solve_limb((0, 0, 0), (5, 0, 0), 3, 4, TOWARD_US)

    assert limb.joint == pytest.approx((1.8, 0, 2.4))
    assert limb.end == pytest.approx((5, 0, 0))


def test_only_the_part_at_a_right_angle_to_the_limb_counts():
    # Mostly along the limb, and only a bit up. The joint still goes fully up.
    limb = solve_limb((0, 0, 0), (5, 0, 0), 3, 4, (10, 0.5, 0))

    assert limb.joint == pytest.approx((1.8, 2.4, 0))


@pytest.mark.parametrize("wanted", [(1, 0, 0), (-1, 0, 0)])
def test_a_direction_along_the_limb_becomes_toward_us(wanted):
    limb = solve_limb((0, 0, 0), (5, 0, 0), 3, 4, wanted)

    assert limb.joint == pytest.approx((1.8, 0, 2.4))


@pytest.mark.parametrize("wanted", [UP, DOWN, TOWARD_US, (0.45, -0.9, 0)])
@pytest.mark.parametrize(
    "target", [(14, 23, 5), (6, 23, 5), (10, 14, 5), (4, 18, 5), (12, 23, 2)]
)
def test_part_lengths_never_change(target, wanted):
    limb = solve_limb((10, 20, 5), target, 3, 4, wanted)

    assert limb.reached
    assert limb.end == pytest.approx(target)
    assert math.dist(limb.root, limb.joint) == pytest.approx(3)
    assert math.dist(limb.joint, limb.end) == pytest.approx(4)


def test_target_too_far_away_gives_a_straight_limb():
    limb = solve_limb((0, 0, 0), (9, 0, 0), 3, 4, UP)

    assert not limb.reached
    assert limb.joint == pytest.approx((3, 0, 0))
    assert limb.end == pytest.approx((7, 0, 0))


def test_target_exactly_at_full_reach_is_reached():
    limb = solve_limb((0, 0, 0), (7, 0, 0), 3, 4, UP)

    assert limb.reached
    assert limb.end == pytest.approx((7, 0, 0))


def test_target_too_close_gives_a_folded_limb():
    limb = solve_limb((0, 0, 0), (0.5, 0, 0), 3, 4, UP)

    assert not limb.reached
    assert limb.joint == pytest.approx((-3, 0, 0))
    assert limb.end == pytest.approx((1, 0, 0))


def test_target_on_the_root_does_not_crash():
    limb = solve_limb((0, 0, 0), (0, 0, 0), 3, 4, UP)

    assert not limb.reached
    assert math.dist(limb.root, limb.end) == pytest.approx(1)
