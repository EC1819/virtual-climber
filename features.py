"""Describe a move with numbers, for the neural networks.

Training and climbing must both use these functions. If they described moves in
different ways, a network would be asked questions it has never practiced.

A move that works for one climber can be too heavy for another. So besides the
move, the networks get to know something about the climber itself: an OwnBody.
"""

from dataclasses import dataclass

from rules import LIMBS

FEATURE_COUNT = 23
WASTE_FEATURE_COUNT = 28
CM_PER_METER = 100


@dataclass(frozen=True)
class OwnBody:
    """What a climber knows about itself. No default values: forgetting one is an
    error, instead of a climber that quietly gets the wrong numbers.

    The networks only practiced with one height. For a climber of another height,
    every distance is multiplied by scale. So the network sees the wall as if its
    own body were climbing a smaller or larger one.
    """

    strength_ratio: float  # hand strength / weight
    scale: float  # the practiced height / the climber's height


def describe_body(body, practiced_height):
    """What this climber knows about itself, for networks that practiced at a height."""
    return OwnBody(
        strength_ratio=body.hand_strength / body.weight,
        scale=practiced_height / body.height,
    )


def move_features(state, move, wall, hip_center, own_body):
    """The 23 numbers of a move. All four limbs must be on the wall.

    hip_center is the hip midpoint before the move. The numbers only describe
    the holds and the body before the move, never whether the move works.

    -  8: x and y of each limb after the move, from the average of those four
    -  8: x and y of each limb's current hold, from the hips
    -  2: x and y of the target hold, from the hips
    -  4: which limb moves: 1 for that limb, 0 for the others
    -  1: the climber's hand strength / weight

    Limbs are always in the order of LIMBS. Distances are in meters,
    multiplied by the scale of own_body.
    """
    scale = own_body.scale
    current = [wall.holds[getattr(state, limb)] for limb in LIMBS]
    target = wall.holds[move.hold]
    after = [
        target if limb == move.limb else hold for limb, hold in zip(LIMBS, current)
    ]
    middle = (sum(x for x, _ in after) / 4, sum(y for _, y in after) / 4)

    return [
        *offsets(after, middle, scale),
        *offsets(current, hip_center, scale),
        *offsets([target], hip_center, scale),
        *(1.0 if limb == move.limb else 0.0 for limb in LIMBS),
        own_body.strength_ratio,
    ]


def waste_features(state, move, wall, hip_center, own_body):
    """The 28 numbers of a move for the network that predicts wasted energy.

    Which way to go depends on where the finish is, so it adds to move_features:

    -  2: x and y of the finish hold, from the hips
    -  2: x and y of the finish hold, from the target hold
    -  1: 1 if the target is the finish hold, otherwise 0
    """
    # On random walls, both hands finish on the same hold.
    finish_hold = wall.finish["left_hand"]
    finish = wall.holds[finish_hold]
    return [
        *move_features(state, move, wall, hip_center, own_body),
        *offsets([finish], hip_center, own_body.scale),
        *offsets([finish], wall.holds[move.hold], own_body.scale),
        1.0 if move.hold == finish_hold else 0.0,
    ]


def offsets(points, origin, scale):
    """x and y of every point, measured from the origin, in meters times scale.

    Every distance the networks get is made here, so this is the only place that
    has to know about scale.
    """
    numbers = []
    for x, y in points:
        numbers.append((x - origin[0]) / CM_PER_METER * scale)
        numbers.append((y - origin[1]) / CM_PER_METER * scale)
    return numbers
