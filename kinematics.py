"""Two-link inverse kinematics: find where an elbow or knee has to be.

Points and directions have three numbers: x, y and depth. Depth is the distance
from the wall toward us.
"""

import math
from dataclasses import dataclass

UP = (0.0, 1.0, 0.0)
TOWARD_US = (0.0, 0.0, 1.0)


@dataclass(frozen=True)
class Limb:
    root: tuple  # shoulder or hip
    joint: tuple  # elbow or knee
    end: tuple  # hand or foot
    reached: bool  # False if the target was too far away or too close


def walk(start, direction, distance):
    """The point you get to by going this distance in the direction."""
    return tuple(a + distance * b for a, b in zip(start, direction))


def sideways_direction(direction, wanted):
    """The direction at a right angle to `direction` that is closest to `wanted`.

    Both the given direction and the answer are arrows of length 1.
    """
    for arrow in (wanted, TOWARD_US):
        # How far the arrow goes along the limb. Taking that part away leaves
        # only the part at a right angle to the limb.
        along = sum(a * b for a, b in zip(arrow, direction))
        sideways = walk(arrow, direction, -along)
        length = math.hypot(*sideways)
        if length > 1e-9:
            return tuple(a / length for a in sideways)
        # The arrow points exactly along the limb, so nothing is left of it.
    raise ValueError("The limb and the wanted direction both point toward us")


def solve_limb(root, target, upper, lower, wanted):
    """Place a limb made of two straight parts so that its end is on the target.

    The joint can be anywhere on a circle around the line from the root to the
    target. This picks the point of the circle furthest in the wanted direction.

    If the target is out of range, the limb points at it and gets as close as
    it can, and `reached` is False.
    """
    distance = math.dist(root, target)

    # Direction from root to target, as an arrow of length 1.
    if distance == 0:
        direction = UP  # no direction exists, so pick one
    else:
        direction = tuple((b - a) / distance for a, b in zip(root, target))

    # A straight limb is the longest reach, a fully folded one the shortest.
    longest = upper + lower
    shortest = abs(upper - lower)
    reach = min(max(distance, shortest), longest)
    reached = math.isclose(reach, distance, abs_tol=1e-9)

    # Walk `along` the line to the center of the circle. Its radius is how far
    # the joint is from the line.
    if reach == 0:
        along = 0.0
    else:
        along = (upper**2 + reach**2 - lower**2) / (2 * reach)
    # max() guards against a tiny negative number caused by rounding.
    radius = math.sqrt(max(0.0, upper**2 - along**2))

    center = walk(root, direction, along)
    joint = walk(center, sideways_direction(direction, wanted), radius)
    end = walk(root, direction, reach)
    return Limb(root, joint, end, reached)
