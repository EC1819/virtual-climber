"""One climb played by hand: what a click does. No pygame here either."""

import math

from pose import build_pose
from rules import (
    BALANCE,
    ENERGY,
    REACH,
    STRENGTH,
    Move,
    find_position,
    holds_in_use,
    is_finished,
    is_legal_move,
    start_state,
    try_move,
)

CLICK_RADIUS = 8  # cm around a hold that still counts as clicking it

FALL_MESSAGES = {
    REACH: "Fell: reach. No body position lets every limb reach its hold.",
    BALANCE: "Fell: balance. The body cannot stay over the holds in use.",
    STRENGTH: "Fell: strength. The hands cannot hold that much weight.",
    ENERGY: "Fell: energy. Not enough energy left for that move.",
}


def limb_label(limb):
    return limb.replace("_", " ")


def fall_message(move, reason):
    tried = f"Tried: {limb_label(move.limb)} to hold {move.hold}."
    return f"{FALL_MESSAGES[reason]} {tried}"


class Game:
    def __init__(self, body, wall, config):
        self.body = body
        self.wall = wall
        self.config = config
        self.reset()

    def reset(self):
        self.state = start_state(self.wall, self.config)
        self.selected = None
        self.over = False  # True after a fall or a finished climb
        self.message = "Click a hand or foot."
        self._update_pose()

    def deselect(self):
        if not self.over:
            self.selected = None
            self.message = "Click a hand or foot."

    def click(self, point):
        """Handle a click at a point in cm."""
        hold = self._hold_at(point)
        if self.over or hold is None:
            return

        limbs_here = [
            limb for limb, used in holds_in_use(self.state).items() if used == hold
        ]
        if self.selected is None:
            if limbs_here:
                self._select(limbs_here[0])
        elif self.selected in limbs_here:
            # Clicking the same hold again switches hands if both are on it.
            next_index = (limbs_here.index(self.selected) + 1) % len(limbs_here)
            self._select(limbs_here[next_index])
        elif is_legal_move(self.state, Move(self.selected, hold)):
            self._move(hold)
        else:
            self.message = (
                f"Hold {hold} is taken by the {limb_label(limbs_here[0])}. "
                "Only two hands can share a hold."
            )

    def _hold_at(self, point):
        """The id of the hold closest to the point, or None if none is near."""
        holds = self.wall.holds
        closest = min(holds, key=lambda hold: math.dist(holds[hold], point))
        return closest if math.dist(holds[closest], point) <= CLICK_RADIUS else None

    def _select(self, limb):
        self.selected = limb
        self.message = f"Now click a hold for the {limb_label(limb)}."

    def _move(self, hold):
        move = Move(self.selected, hold)
        result = try_move(self.state, move, self.body, self.wall, self.config)
        self.selected = None

        if result.fall_reason is not None:
            self.over = True
            self.message = fall_message(move, result.fall_reason)
            return

        self.state = result.state
        self._update_pose()
        if is_finished(self.state, self.wall):
            self.over = True
            self.message = "You reached the top!"
        else:
            self.message = "Click a hand or foot."

    def _update_pose(self):
        position, reason = find_position(self.state, self.body, self.wall, self.config)
        if position is None:
            raise ValueError(f"The climber cannot hold the start position: {reason}")
        targets = {
            limb: self.wall.holds[hold]
            for limb, hold in holds_in_use(self.state).items()
        }
        self.pose = build_pose(self.body, position.hip_center, targets)
        self.effort = position.effort
