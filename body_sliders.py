"""The logic of the body window: sliders, strips and climbs. No pygame here."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from attempt import FINISHED
from body import MAX_HEIGHT, MIN_HEIGHT, build_body, scale_measurements
from network_climber import climb
from playback import make_player
from pose import build_pose
from practice_data import HAND_STRENGTHS, WEIGHTS
from random_wall import (
    HEIGHT_TEST_SEEDS,
    PRACTICE_TEST_SEEDS,
    STRENGTH_TEST_SEEDS,
    TEST_SEEDS,
    is_usable,
    make_random_wall,
)
from rules import find_position, start_state
from solve_walls import solve_seed

# This window never shows a test wall, not even after its test was run.
TEST_GROUPS = (TEST_SEEDS, HEIGHT_TEST_SEEDS, STRENGTH_TEST_SEEDS, PRACTICE_TEST_SEEDS)

# The three things that can change, with the names they have in climber.json.
HEIGHT = "height"
WEIGHT = "weight"
STRENGTH = "hand_strength"

# The lowest and highest value of each slider. The weights and strengths are the
# ones the networks practiced with.
RANGES = {
    HEIGHT: (MIN_HEIGHT, MAX_HEIGHT),
    WEIGHT: WEIGHTS,
    STRENGTH: HAND_STRENGTHS,
}
# The boxes under each slider
STRIPS = {name: range(low, high + 1, 5) for name, (low, high) in RANGES.items()}

CM_PER_INCH = 2.54

# Holding an arrow key, in seconds: before the second step, and between the others.
FIRST_WAIT = 0.4
NEXT_WAIT = 0.05

# In a strip, instead of how a climb ended.
NO_START = "cannot hold the start"

# How the message about helpful changes names a value.
HELPFUL_CHANGES = {
    HEIGHT: "at {} cm",
    WEIGHT: "at {} kg",
    STRENGTH: "with {} kg per hand",
}


class RefusedWallError(Exception):
    """This wall may not be used here. The message says why."""


class OutOfRangeError(Exception):
    """My weight or hand strength does not fit on its slider."""


@dataclass(frozen=True)
class Slider:
    """The values of a slider, and where it is in the window in pixels."""

    lowest: float
    highest: float
    left: float
    width: float

    def value_at(self, x):
        """The whole cm or kg at this place. Stops at both ends."""
        part = (x - self.left) / self.width
        value = round(self.lowest + part * (self.highest - self.lowest))
        return min(max(value, self.lowest), self.highest)

    def x_of(self, value):
        """The opposite of value_at."""
        part = (value - self.lowest) / (self.highest - self.lowest)
        return self.left + part * self.width


def clamp(name, value):
    lowest, highest = RANGES[name]
    return min(max(value, lowest), highest)


def next_value(name, value):
    """The next whole cm or kg. So 160.7 becomes 161."""
    return clamp(name, math.floor(value) + 1)


def previous_value(name, value):
    """The whole cm or kg before it. So 160.7 becomes 160."""
    return clamp(name, math.ceil(value) - 1)


def feet_and_inches(height):
    # Round to whole inches first. Rounding later could give "5 ft 12 in".
    feet, inches = divmod(round(height / CM_PER_INCH), 12)
    return f"{feet} ft {inches} in"


def check_wall_allowed(seed):
    if any(seed in seeds for seeds in TEST_GROUPS):
        raise RefusedWallError(
            f"Wall {seed} is a test wall. This window doesn't use those."
        )
    if seed < 0:
        raise RefusedWallError("Wall seeds start at 0.")


def own_values(measurements):
    """Where the three sliders start.

    A weight or strength that I never measured is estimated here, at my own height.
    After that it is a value like any other, so it doesn't change with the height.
    """
    body = build_body(measurements)
    for name, value in ((WEIGHT, body.weight), (STRENGTH, body.hand_strength)):
        lowest, highest = RANGES[name]
        if not lowest <= value <= highest:
            what = "weight" if name == WEIGHT else "strength of one hand"
            raise OutOfRangeError(
                f"This window needs a {what} from {lowest} to {highest} kg, "
                f"not {value:g}."
            )
    return {
        HEIGHT: clamp(HEIGHT, body.height),
        WEIGHT: body.weight,
        STRENGTH: body.hand_strength,
    }


def join_with_or(parts):
    if len(parts) < 3:
        return " or ".join(parts)
    return f"{', '.join(parts[:-1])}, or {parts[-1]}"


class BodyLab:
    """One wall, and a climber whose height, weight and hand strength can change.

    chooser_for gets a body, and returns the chooser of a climber with that body.
    """

    def __init__(self, seed, measurements, config, chooser_for):
        self.measurements = measurements
        self.config = config
        self.chooser_for = chooser_for
        self.own = own_values(measurements)
        self.values = dict(self.own)
        self.chosen = HEIGHT  # the slider that Left and Right move
        self._arrow = 0  # 1 or -1 while an arrow key is held
        self._wait = 0.0  # seconds until the held arrow key steps again
        self._attempts = {}  # question -> the climb, or None if it can't start
        self._climbed = False  # was there a new climb since the last frame?
        self._solutions = {}  # question -> the solver's answer, maybe not ready
        # The solver works in its own thread, so that the window keeps moving.
        self._solver = ThreadPoolExecutor(max_workers=1)
        self.show_wall(seed)

    def _question(self, values):
        """Everything that an answer depends on. Leaving one out would give the
        answer of another climber."""
        return self.seed, values[HEIGHT], values[WEIGHT], values[STRENGTH]

    def body_with(self, values):
        weights = {WEIGHT: values[WEIGHT], STRENGTH: values[STRENGTH]}
        return build_body(
            scale_measurements({**self.measurements, **weights}, values[HEIGHT])
        )

    def attempt_with(self, values):
        """The climb of this body on this wall, or None if it can't hold the start.

        It only climbs if nobody asked for this body on this wall before.
        """
        question = self._question(values)
        if question not in self._attempts:
            self._climbed = True
            body = self.body_with(values)
            self._attempts[question] = (
                climb(self.wall, body, self.config, self.chooser_for(body))
                if is_usable(self.wall, body, self.config)
                else None
            )
        return self._attempts[question]

    def ending_with(self, values):
        """How that climb ended, or None if we don't know yet."""
        question = self._question(values)
        if question not in self._attempts:
            return None
        attempt = self._attempts[question]
        return NO_START if attempt is None else attempt.ending

    def strip(self, name):
        """How the climb ends if only this one thing changes. None is not ready."""
        return {
            value: self.ending_with({**self.values, name: value})
            for value in STRIPS[name]
        }

    def fill_one_box(self):
        """Make the climb of the first box that isn't ready."""
        for name in STRIPS:
            for value, ending in self.strip(name).items():
                if ending is None:
                    self.attempt_with({**self.values, name: value})
                    return

    def help_message(self):
        """Which single changes would have been enough to finish."""
        if self.dragging or self.ending_with(self.values) == FINISHED:
            return ""
        parts = []
        for name in STRIPS:
            strip = self.strip(name)
            if None in strip.values():
                return ""  # a box that isn't ready could still be a nearer one
            green = [value for value, ending in strip.items() if ending == FINISHED]
            if green:
                # If two are equally near, min takes the first, which is the lower.
                nearest = min(green, key=lambda value: abs(value - self.values[name]))
                parts.append(HELPFUL_CHANGES[name].format(nearest))
        if not parts:
            return "No single slider would help here."
        return f"It would finish {join_with_or(parts)}."

    def show_wall(self, seed):
        """Go to another wall, and climb it with the body we already have."""
        check_wall_allowed(seed)
        self.seed = seed
        self.wall = make_random_wall(seed)
        self._stand(self.values)
        self.let_go()

    def change_wall(self, step):
        """Go to the next (1) or previous (-1) wall, unless that is refused."""
        try:
            self.show_wall(self.seed + step)
        except RefusedWallError as error:
            self.let_go()
            self.notice = str(error)

    def _stand(self, values):
        """Change the body without climbing yet. The climber only stands there."""
        self.values = dict(values)
        self.body = self.body_with(self.values)
        self.start_pose = self._find_start_pose()
        self.dragging = True
        self.attempt = None
        self.player = None
        self.notice = ""

    def drag_to(self, name, value):
        self.chosen = name
        self._stand({**self.values, name: value})

    def let_go(self):
        """Climb with the body we have now."""
        self._arrow = 0
        if not self.dragging:
            return
        self.dragging = False
        self.attempt = self.attempt_with(self.values)
        if self.attempt is not None:
            self.player = make_player(
                self.seed, self.wall, self.body, self.config, self.attempt
            )

    def jump_to(self, name, value):
        self.drag_to(name, value)
        self.let_go()

    def go_back_to_own_body(self):
        self._stand(self.own)
        self.let_go()

    def choose_next_slider(self):
        self.let_go()
        names = list(STRIPS)
        self.chosen = names[(names.index(self.chosen) + 1) % len(names)]

    def press_arrow(self, direction):
        """One cm or kg more (1) or less (-1), and on while the key is held."""
        self._arrow = direction
        self._wait = FIRST_WAIT
        self._step()

    def _step(self):
        step = next_value if self._arrow == 1 else previous_value
        self.drag_to(self.chosen, step(self.chosen, self.values[self.chosen]))

    def advance(self, seconds):
        """Let time pass until the next frame: for a held arrow key, for the climb
        and for the boxes."""
        if self._arrow:
            self._wait -= seconds
            while self._wait <= 0:
                self._step()
                self._wait += NEXT_WAIT
        if self.player is not None:
            self.player.advance(seconds)
        # At most one new climb per frame, so that the window never stops.
        if not self.dragging and not self._climbed:
            self.fill_one_box()
        self._climbed = False

    def _find_start_pose(self):
        """The pose at the start of the wall, or None if it can't be held."""
        state = start_state(self.wall, self.config)
        position, _ = find_position(state, self.body, self.wall, self.config)
        if position is None:
            return None
        targets = {limb: self.wall.holds[hold] for limb, hold in self.wall.start.items()}
        return build_pose(self.body, position.hip_center, targets)

    def ask_solver(self):
        """Start solving this wall for this body, unless that was done before."""
        question = self._question(self.values)
        if question not in self._solutions:
            self._solutions[question] = self._solver.submit(
                solve_seed, self.seed, self.body, self.config
            )

    def solver_message(self):
        """What to show about the solver. Only ever about this wall and body."""
        solution = self._solutions.get(self._question(self.values))
        if solution is None:
            return ""
        if not solution.done():
            return "Solving..."
        answer = solution.result()
        if answer["climbable"]:
            return (
                "Solver: this climber can climb this wall. "
                f"Best possible energy left: {answer['best_energy_left']:.1f}"
            )
        return (
            "Solver: this climber can't climb this wall with "
            f"{self.config.starting_energy:g} energy."
        )

    def close(self):
        """Drop the questions that are still waiting for the solver."""
        self._solver.shutdown(wait=False, cancel_futures=True)
