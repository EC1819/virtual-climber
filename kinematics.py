"""Two-link inverse kinematics: find where an elbow or knee has to be."""

import math
from dataclasses import dataclass

# Which side the middle joint bends to, looking from the root to the target.
BEND_LEFT = 1
BEND_RIGHT = -1


@dataclass(frozen=True)
class Limb:
    root: tuple  # shoulder or hip
    joint: tuple  # elbow or knee
    end: tuple  # hand or foot
    reached: bool  # False if the target was too far away or too close


def solve_limb(root, target, upper, lower, bend):
    """Place a limb made of two straight parts so that its end is on the target.

    If the target is out of range, the limb points at it and gets as close as
    it can, and `reached` is False.
    """
    dx = target[0] - root[0]
    dy = target[1] - root[1]
    distance = math.hypot(dx, dy)

    # Direction from root to target, as an arrow of length 1.
    if distance == 0:
        direction = (0.0, 1.0)  # no direction exists, so pick "up"
    else:
        direction = (dx / distance, dy / distance)

    # A straight limb is the longest reach, a fully folded one the shortest.
    longest = upper + lower
    shortest = abs(upper - lower)
    reach = min(max(distance, shortest), longest)
    reached = math.isclose(reach, distance, abs_tol=1e-9)

    # Walk `along` the line to the target, then `sideways` to the joint.
    if reach == 0:
        along = 0.0
    else:
        along = (upper**2 + reach**2 - lower**2) / (2 * reach)
    # max() guards against a tiny negative number caused by rounding.
    sideways = bend * math.sqrt(max(0.0, upper**2 - along**2))

    left = (-direction[1], direction[0])  # the direction turned 90 degrees left
    joint = (
        root[0] + along * direction[0] + sideways * left[0],
        root[1] + along * direction[1] + sideways * left[1],
    )
    end = (root[0] + reach * direction[0], root[1] + reach * direction[1])
    return Limb(root, joint, end, reached)
