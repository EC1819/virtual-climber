"""Describe a move with 22 numbers, for the neural network.

Training and climbing must both use move_features. If they described moves in
different ways, the network would be asked questions it has never practiced.
"""

from rules import LIMBS

FEATURE_COUNT = 22
CM_PER_METER = 100


def move_features(state, move, wall, hip_center):
    """The 22 numbers of a move. All four limbs must be on the wall.

    hip_center is the hip midpoint before the move. The numbers only describe
    the holds and the body before the move, never whether the move works.

    -  8: x and y of each limb after the move, from the average of those four
    -  8: x and y of each limb's current hold, from the hips
    -  2: x and y of the target hold, from the hips
    -  4: which limb moves: 1 for that limb, 0 for the others

    Limbs are always in the order of LIMBS. Distances are in meters.
    """
    current = [wall.holds[getattr(state, limb)] for limb in LIMBS]
    target = wall.holds[move.hold]
    after = [
        target if limb == move.limb else hold for limb, hold in zip(LIMBS, current)
    ]
    middle = (sum(x for x, _ in after) / 4, sum(y for _, y in after) / 4)

    return [
        *offsets(after, middle),
        *offsets(current, hip_center),
        *offsets([target], hip_center),
        *(1.0 if limb == move.limb else 0.0 for limb in LIMBS),
    ]


def offsets(points, origin):
    """x and y of every point, measured from the origin, in meters."""
    numbers = []
    for x, y in points:
        numbers.append((x - origin[0]) / CM_PER_METER)
        numbers.append((y - origin[1]) / CM_PER_METER)
    return numbers
