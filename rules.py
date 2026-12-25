"""The climbing rules. No drawing here, so they can run thousands of times."""

import json
from dataclasses import dataclass, replace

import numpy as np

from pose import limb_roots

HANDS = ("left_hand", "right_hand")
FEET = ("left_foot", "right_foot")
LIMBS = HANDS + FEET

# The reasons for a fall.
REACH = "reach"
BALANCE = "balance"
STRENGTH = "strength"
ENERGY = "energy"


@dataclass(frozen=True)
class Config:
    starting_energy: float
    move_cost: float  # paid for every move
    bend_cost: float  # paid on top, multiplied by the average bend (0 to 1)
    grid_step: float  # cm between the body positions we try
    balance_margin: float  # cm the center of mass may be outside the holds
    min_leg_fold: float  # closest a foot can get to its hip, as a part of leg length
    centering_distance: float  # cm; smaller keeps the body closer to the middle
    effort_cost: float  # paid on top, multiplied by the effort of the hands (0 to 1)
    crossing_cost: float  # paid on top for crossed hands, and again for crossed feet
    effort_weight: float  # larger looks harder for a position with light hands
    wall_distance: float  # how far the body hangs from the wall, as a part of height


@dataclass(frozen=True)
class State:
    """The hold id each limb is on (None = off the wall) and the energy left."""

    left_hand: int | None
    right_hand: int | None
    left_foot: int | None
    right_foot: int | None
    energy: float


@dataclass(frozen=True)
class Move:
    limb: str
    hold: int


@dataclass(frozen=True)
class Position:
    hip_center: tuple
    bend: float  # average of 1 - distance / limb length; 0 means all limbs straight
    effort: float  # what each hand holds, as a part of the most it can hold
    crossed_pairs: int  # 0, 1 or 2: the hands, the feet, or both


@dataclass(frozen=True)
class MoveResult:
    """Either a new state, or the reason for the fall. The other one is None."""

    state: State | None
    fall_reason: str | None


def load_config(path):
    with open(path, encoding="utf-8") as file:
        return Config(**json.load(file))


def start_state(wall, config):
    return State(**wall.start, energy=config.starting_energy)


def holds_in_use(state):
    """Map each limb that is on the wall to its hold id."""
    limbs = {limb: getattr(state, limb) for limb in LIMBS}
    return {limb: hold for limb, hold in limbs.items() if hold is not None}


def is_finished(state, wall):
    return all(getattr(state, limb) == hold for limb, hold in wall.finish.items())


def is_legal_move(state, move):
    """A limb must go to a different hold, and only two hands may share one."""
    for limb, hold in holds_in_use(state).items():
        if hold == move.hold:
            both_hands = limb in HANDS and move.limb in HANDS
            if limb == move.limb or not both_hands:
                return False
    return True


def legal_moves(state, wall):
    """Every move that is_legal_move allows. Some of them may end in a fall."""
    moves = [Move(limb, hold) for limb in LIMBS for hold in wall.holds]
    return [move for move in moves if is_legal_move(state, move)]


def hand_force(used, hip_x, body, wall, config):
    """The force on all hands together, as a part of the body's weight.

    used maps limbs to hold ids and has at least one hand. hip_x is the x of the
    hip midpoint: a number, or a table to work out many positions at once.
    """
    hands = [wall.holds[used[limb]] for limb in HANDS if limb in used]
    feet = [wall.holds[used[limb]] for limb in FEET if limb in used]
    if not feet:
        return np.full(np.shape(hip_x), 1.0)  # the hands carry everything

    # Pulling in. The body hangs away from the wall, so it wants to tip backward
    # over the feet. The higher the hands are above them, the less pull it takes.
    hand_height = sum(y for _, y in hands) / len(hands)
    foot_height = sum(y for _, y in feet) / len(feet)
    rise = hand_height - foot_height
    pull = min(config.wall_distance * body.height / rise, 1) if rise > 0 else 1

    # Holding up. Past the feet, the weight moves over to the hands: 0 of it at
    # the balance margin, and all of it at that margin past the furthest hand.
    lift = np.zeros(np.shape(hip_x))
    for side in (-1, 1):  # -1 mirrors the wall, so "right" also covers left
        foot_x = max(side * x for x, _ in feet)
        hand_x = max(side * x for x, _ in hands)
        if hand_x > foot_x:
            past_feet = side * hip_x - foot_x - config.balance_margin
            lift += np.clip(past_feet / (hand_x - foot_x), 0, 1)

    # One force points at the wall and the other one up, at a right angle.
    return np.hypot(pull, lift)


def hand_effort(used, hip_x, body, wall, config):
    """What each hand holds, as a part of the most it can hold. Above 1 is too much."""
    hand_count = sum(hand in used for hand in HANDS)
    force = hand_force(used, hip_x, body, wall, config)
    return force * body.weight / hand_count / body.hand_strength


def count_crossed_pairs(used, wall):
    """How many pairs, of hands and of feet, have the left one further right."""
    return sum(
        left in used
        and right in used
        and wall.holds[used[left]][0] > wall.holds[used[right]][0]
        for left, right in (HANDS, FEET)
    )


def find_position(state, body, wall, config, cache=None):
    """Find the best allowed body position: straight limbs, light hands, near the middle.

    Returns (position, None), or (None, reason) if no position is allowed.
    The cache is optional, as in try_move. Its limb tables are used here.
    """
    used = holds_in_use(state)
    if len(used) < 2 or not any(hand in used for hand in HANDS):
        return None, BALANCE
    if cache is None:
        cache = PositionCache(body, wall, config)

    # x and y are tables with one entry per grid point. All the math below is
    # done on every point at once, which is much faster than a Python loop.
    x, y = cache.x, cache.y

    # These two are new tables, so the kept limb tables never change.
    allowed = np.full(x.shape, True)
    total_bend = np.zeros(x.shape)
    for limb, hold in used.items():
        usable, bend = cache.limb_table(limb, hold)
        allowed &= usable
        total_bend += bend

    if not allowed.any():
        return None, REACH

    # Simplification: we use the hip midpoint's x as the center of mass. A real
    # one depends on where the arms, legs and head are too.
    center_of_mass_x = x
    used_x = [wall.holds[hold][0] for hold in used.values()]
    allowed &= center_of_mass_x >= min(used_x) - config.balance_margin
    allowed &= center_of_mass_x <= max(used_x) + config.balance_margin
    if not allowed.any():
        return None, BALANCE

    # The effort depends on x but not on y. So one number for each column of the
    # grid is enough, and numpy uses it for every point in that column.
    effort = hand_effort(used, x[0], body, wall, config)
    allowed &= effort <= 1
    if not allowed.any():
        return None, STRENGTH

    # Lower is better: straight limbs and light hands save energy. Squaring the
    # distance from the middle makes small shifts nearly free but large ones
    # expensive.
    average_bend = total_bend / len(used)
    middle = sum(used_x) / len(used_x)
    score = average_bend + ((x - middle) / config.centering_distance) ** 2
    score += config.effort_weight * effort

    # Forbidden points get an infinite score, so they are never the smallest.
    score[~allowed] = np.inf
    best = np.unravel_index(score.argmin(), score.shape)
    hip_center = (float(x[best]), float(y[best]))
    position = Position(
        hip_center,
        bend=float(average_bend[best]),
        effort=float(effort[best[1]]),  # best is (row, column)
        crossed_pairs=count_crossed_pairs(used, wall),
    )
    return position, None


class PositionCache:
    """Remembers what find_position answered for each set of four holds.

    It also keeps the limb tables that new answers are made from.

    The answers depend on the body, wall and config, so a cache belongs to one
    set of those. They do not depend on energy, so energy is not in the key.
    """

    def __init__(self, body, wall, config):
        self.body = body
        self.wall = wall
        self.config = config
        self.answers = {}
        self.limb_tables = {}  # (limb, hold id) -> (usable, bend)

        # The hip midpoints we try, as one table for x and one for y.
        # arange leaves out its end value, so a tiny extra bit includes the wall's edge.
        step = config.grid_step
        self.x, self.y = np.meshgrid(
            np.arange(0, wall.width + 1e-9, step),
            np.arange(0, wall.height + 1e-9, step),
        )

    def limb_table(self, limb, hold):
        """Two tables with one entry per body position, made only once.

        The first says whether the limb can use the hold from there, the second
        how bent the limb is. Other limbs make no difference to either.
        """
        key = (limb, hold)
        if key not in self.limb_tables:
            self.limb_tables[key] = self.make_limb_table(limb, hold)
        return self.limb_tables[key]

    def make_limb_table(self, limb, hold):
        body = self.body
        hold_x, hold_y = self.wall.holds[hold]
        root_x, root_y = limb_roots(body, (self.x, self.y))[limb]
        distance = np.hypot(root_x - hold_x, root_y - hold_y)

        if limb in HANDS:
            longest = body.arm_length
            shortest = abs(body.upper_arm - body.forearm)
        else:
            longest = body.leg_length
            # A real knee stops long before the leg is folded flat.
            shortest = max(
                self.config.min_leg_fold * body.leg_length,
                abs(body.thigh - body.lower_leg),
            )

        # A fully folded limb still has some length, so a hold can be too close.
        usable = (shortest <= distance) & (distance <= longest)
        if limb in FEET:
            usable &= hold_y < self.y  # feet must be below the hips
        return usable, 1 - distance / longest

    def find_position(self, state):
        key = (state.left_hand, state.right_hand, state.left_foot, state.right_foot)
        if key not in self.answers:
            self.answers[key] = find_position(
                state, self.body, self.wall, self.config, self
            )
        return self.answers[key]


def move_cost(position, config):
    """The energy a move costs, from the body position it ends in."""
    return (
        config.move_cost
        + config.bend_cost * position.bend
        + config.effort_cost * position.effort
        + config.crossing_cost * position.crossed_pairs
    )


def try_move(state, move, body, wall, config, cache=None):
    """Move one limb to a hold. Returns the new state or the reason for the fall.

    A cache is optional. It gives the same results, only faster, and must have
    been made with the same body, wall and config.
    """
    if cache is None:
        cache = PositionCache(body, wall, config)
    if not is_legal_move(state, move):
        raise ValueError(f"{move.limb} cannot use hold {move.hold}")

    # First the climber has to stay on the wall without the moving limb.
    lifted = replace(state, **{move.limb: None})
    _, reason = cache.find_position(lifted)
    if reason is not None:
        return MoveResult(None, reason)

    moved = replace(state, **{move.limb: move.hold})
    position, reason = cache.find_position(moved)
    if reason is not None:
        return MoveResult(None, reason)

    cost = move_cost(position, config)
    if cost > state.energy:
        return MoveResult(None, ENERGY)
    return MoveResult(replace(moved, energy=state.energy - cost), None)
