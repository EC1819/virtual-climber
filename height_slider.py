"""The logic of the height window: slider, strip and climbs. No pygame here."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from body import MAX_HEIGHT, MIN_HEIGHT, build_body, scale_measurements
from network_climber import climb
from playback import make_player
from pose import build_pose
from random_wall import (
    HEIGHT_TEST_SEEDS,
    TEST_SEEDS,
    is_usable,
    make_random_wall,
)
from rules import find_position, start_state
from solve_walls import solve_seed

STRIP_HEIGHTS = range(MIN_HEIGHT, MAX_HEIGHT + 1, 5)
CM_PER_INCH = 2.54

# Holding an arrow key, in seconds: before the second step, and between the others.
FIRST_WAIT = 0.4
NEXT_WAIT = 0.05

# In the strip, instead of how a climb ended.
NO_START = "cannot hold the start"


class RefusedWallError(Exception):
    """This wall may not be used here. The message says why."""


@dataclass(frozen=True)
class Slider:
    """Where the slider is in the window. All in pixels, from left to right."""

    left: float
    width: float

    def height_at(self, x):
        """The height in whole cm at this place. Stops at both ends."""
        part = (x - self.left) / self.width
        height = round(MIN_HEIGHT + part * (MAX_HEIGHT - MIN_HEIGHT))
        return clamp_height(height)

    def x_of(self, height):
        """The opposite of height_at."""
        part = (height - MIN_HEIGHT) / (MAX_HEIGHT - MIN_HEIGHT)
        return self.left + part * self.width


def clamp_height(height):
    return min(max(height, MIN_HEIGHT), MAX_HEIGHT)


def next_height(height):
    """The next whole cm. So 160.7 becomes 161."""
    return clamp_height(math.floor(height) + 1)


def previous_height(height):
    """The whole cm before it. So 160.7 becomes 160."""
    return clamp_height(math.ceil(height) - 1)


def feet_and_inches(height):
    # Round to whole inches first. Rounding later could give "5 ft 12 in".
    feet, inches = divmod(round(height / CM_PER_INCH), 12)
    return f"{feet} ft {inches} in"


def check_wall_allowed(seed):
    if seed in TEST_SEEDS or seed in HEIGHT_TEST_SEEDS:
        raise RefusedWallError(
            f"Wall {seed} is a test wall. This window doesn't use those."
        )
    if seed < 0:
        raise RefusedWallError("Wall seeds start at 0.")


class HeightLab:
    """One wall, and a climber whose height can change.

    chooser_for gets a height, and returns the chooser of a climber that tall.
    """

    def __init__(self, seed, measurements, config, chooser_for):
        self.measurements = measurements
        self.config = config
        self.chooser_for = chooser_for
        self.height = clamp_height(measurements["height"])
        self._arrow = 0  # 1 or -1 while an arrow key is held
        self._wait = 0.0  # seconds until the held arrow key steps again
        self._strips = {}  # seed -> strip
        self._solutions = {}  # (seed, height) -> the solver's answer, maybe not ready
        # The solver works in its own thread, so that the window keeps moving.
        self._solver = ThreadPoolExecutor(max_workers=1)
        self.show_wall(seed)

    def body_at(self, height):
        return build_body(scale_measurements(self.measurements, height))

    def attempt_at(self, height):
        """One climb at this height, or None if it can't hold the start."""
        body = self.body_at(height)
        if not is_usable(self.wall, body, self.config):
            return None
        return climb(self.wall, body, self.config, self.chooser_for(height))

    def show_wall(self, seed):
        """Go to another wall, and climb it at the height we already have."""
        check_wall_allowed(seed)
        self.seed = seed
        self.wall = make_random_wall(seed)
        if seed not in self._strips:
            attempts = {height: self.attempt_at(height) for height in STRIP_HEIGHTS}
            self._strips[seed] = {
                height: NO_START if attempt is None else attempt.ending
                for height, attempt in attempts.items()
            }
        self.jump_to(self.height)

    @property
    def strip(self):
        """How the climb ended at each of the heights in STRIP_HEIGHTS."""
        return self._strips[self.seed]

    def change_wall(self, step):
        """Go to the next (1) or previous (-1) wall, unless that is refused."""
        try:
            self.show_wall(self.seed + step)
        except RefusedWallError as error:
            self.notice = str(error)

    def drag_to(self, height):
        """Change the height without climbing yet. The climber only stands there."""
        self.height = height
        self.body = self.body_at(height)
        self.start_pose = self._find_start_pose()
        self.dragging = True
        self.attempt = None
        self.player = None
        self.notice = ""

    def let_go(self):
        """Make one new attempt at the height we have now."""
        self._arrow = 0
        if not self.dragging:
            return
        self.dragging = False
        self.attempt = self.attempt_at(self.height)
        if self.attempt is not None:
            self.player = make_player(
                self.seed, self.wall, self.body, self.config, self.attempt
            )

    def jump_to(self, height):
        self.drag_to(height)
        self.let_go()

    def press_arrow(self, direction):
        """One cm taller (1) or shorter (-1), and more while the key is held."""
        self._arrow = direction
        self._wait = FIRST_WAIT
        self._step()

    def _step(self):
        step = next_height if self._arrow == 1 else previous_height
        self.drag_to(step(self.height))

    def advance(self, seconds):
        """Let time pass, for a held arrow key and for the climb."""
        if self._arrow:
            self._wait -= seconds
            while self._wait <= 0:
                self._step()
                self._wait += NEXT_WAIT
        if self.player is not None:
            self.player.advance(seconds)

    def _find_start_pose(self):
        """The pose at the start of the wall, or None if it can't be held."""
        state = start_state(self.wall, self.config)
        position, _ = find_position(state, self.body, self.wall, self.config)
        if position is None:
            return None
        targets = {limb: self.wall.holds[hold] for limb, hold in self.wall.start.items()}
        return build_pose(self.body, position.hip_center, targets)

    def ask_solver(self):
        """Start solving this wall for this height, unless that was done before."""
        question = (self.seed, self.height)
        if question not in self._solutions:
            self._solutions[question] = self._solver.submit(
                solve_seed, self.seed, self.body, self.config
            )

    def solver_message(self):
        """What to show about the solver. Only ever about this wall and height."""
        solution = self._solutions.get((self.seed, self.height))
        if solution is None:
            return ""
        if not solution.done():
            return "Solving..."
        answer = solution.result()
        if answer["climbable"]:
            return (
                "Solver: this height can climb this wall. "
                f"Best possible energy left: {answer['best_energy_left']:.1f}"
            )
        return (
            "Solver: this height can't climb this wall with "
            f"{self.config.starting_energy:g} energy."
        )

    def close(self):
        """Drop the questions that are still waiting for the solver."""
        self._solver.shutdown(wait=False, cancel_futures=True)
