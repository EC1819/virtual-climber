"""Replay a saved run: which position to show at which time. No pygame here.

The rules decide every move. The sliding and falling in between are only for looks.
"""

import json
import math
from dataclasses import dataclass, replace

from attempt import FINISH_SCORE, FINISHED, OUT_OF_MOVES, Attempt, run_attempt
from body import Body, build_body
from game import fall_message
from pose import Pose, build_pose
from rules import Config, Move, PositionCache, holds_in_use, start_state, try_move
from wall import Wall, build_wall

# All times are in seconds.
SLIDE_TIME = 0.5  # one move
REST_TIME = 0.3  # before the first move and after each move
HANG_TIME = 1.0  # after a failed move, before the climber drops
DROP_TIME = 0.6


class ReplayError(Exception):
    """The saved run cannot be replayed. The message says why."""


@dataclass(frozen=True)
class SavedRun:
    seed: int
    wall: Wall
    body: Body
    config: Config
    scores: list  # the best score of each generation
    candidates: list  # the best candidate of each generation
    cache: PositionCache


@dataclass(frozen=True)
class Playback:
    """One attempt, ready to show. There is one more state than good moves."""

    run: SavedRun
    attempt: Attempt
    states: list
    hip_centers: list  # the body position in each state


@dataclass(frozen=True)
class Frame:
    """Everything the window shows at one moment."""

    pose: Pose
    moving_limb: str | None
    move_number: int  # 0 before the first move
    energy: float
    message: str


def load_run(path):
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if "wall" not in data:
        raise ReplayError(
            "This file was saved without its wall. Run run_evolution.py again."
        )

    wall = build_wall(data["wall"])
    body = build_body(data["measurements"])
    config = Config(**data["config"])
    return SavedRun(
        seed=data["seed"],
        wall=wall,
        body=body,
        config=config,
        scores=[generation["best_score"] for generation in data["generations"]],
        candidates=[
            [Move(limb, hold) for limb, hold in generation["best_candidate"]]
            for generation in data["generations"]
        ],
        cache=PositionCache(body, wall, config),
    )


def first_finished_generation(run):
    """The first generation that finished (counting from 1), or None."""
    for number, score in enumerate(run.scores, start=1):
        if score >= FINISH_SCORE:
            return number
    return None


def make_playback(run, generation):
    """Run a generation's best candidate again and keep every state on the way."""
    rules = (run.body, run.wall, run.config, run.cache)
    attempt = run_attempt(run.candidates[generation - 1], *rules)
    saved_score = run.scores[generation - 1]
    if not math.isclose(attempt.score, saved_score):
        raise ReplayError(
            f"Generation {generation} now scores {attempt.score:.2f}, but "
            f"{saved_score:.2f} was saved. The rules have changed since this run. "
            "Run run_evolution.py again."
        )

    states = [start_state(run.wall, run.config)]
    for move in attempt.moves:
        result = try_move(states[-1], move, *rules)
        if result.state is not None:  # None for the last move of a fall
            states.append(result.state)

    hip_centers = [run.cache.find_position(state)[0].hip_center for state in states]
    return Playback(run, attempt, states, hip_centers)


def between(start, end, progress):
    """The point that is `progress` (0 to 1) of the way from start to end."""
    return tuple(a + (b - a) * progress for a, b in zip(start, end))


def slide_progress(time):
    """How far a slide is after `time` seconds, from 0 to 1.

    This curve starts and stops gently instead of moving at one speed.
    """
    part = min(max(time / SLIDE_TIME, 0), 1)
    return part * part * (3 - 2 * part)


def hold_positions(run, state):
    return {limb: run.wall.holds[hold] for limb, hold in holds_in_use(state).items()}


def slide_pose(playback, index, progress):
    """The pose while playing the move at `index` (counting from 0)."""
    run = playback.run
    move = playback.attempt.moves[index]
    targets = hold_positions(run, playback.states[index])
    targets[move.limb] = between(
        targets[move.limb], run.wall.holds[move.hold], progress
    )

    # A failed move has no next body position, so then the hips stay in place.
    hip_center = playback.hip_centers[index]
    if index + 1 < len(playback.hip_centers):
        hip_center = between(hip_center, playback.hip_centers[index + 1], progress)
    return build_pose(run.body, hip_center, targets)


def drop_pose(pose, progress):
    """Move the whole pose down, until its lowest point is on the floor."""
    points = [pose.hip_center]
    for limb in pose.limbs.values():
        points += [limb.joint, limb.end]
    distance = min(y for _, y in points) * progress

    def lower(point):
        return (point[0], point[1] - distance)

    limbs = {
        name: replace(
            limb, root=lower(limb.root), joint=lower(limb.joint), end=lower(limb.end)
        )
        for name, limb in pose.limbs.items()
    }
    return Pose(lower(pose.hip_center), lower(pose.shoulder_center), limbs)


def frame_at(playback, time):
    """What to show `time` seconds after the start."""
    moves = playback.attempt.moves
    good_moves = len(playback.states) - 1
    time -= REST_TIME

    if time >= 0:
        index = int(time // (SLIDE_TIME + REST_TIME))
        if index < good_moves:
            return move_frame(playback, index, time - index * (SLIDE_TIME + REST_TIME))
        if good_moves < len(moves):
            return fall_frame(playback, time - good_moves * (SLIDE_TIME + REST_TIME))

    # Standing still: before the first move, or after the last one.
    number = 0 if time < 0 else good_moves
    message = ""
    if time >= 0 and playback.attempt.ending == FINISHED:
        message = "Reached the top!"
    elif time >= 0 and playback.attempt.ending == OUT_OF_MOVES:
        message = "Out of moves."
    return Frame(
        pose=still_pose(playback, number),
        moving_limb=None,
        move_number=number,
        energy=playback.states[number].energy,
        message=message,
    )


def still_pose(playback, index):
    run = playback.run
    targets = hold_positions(run, playback.states[index])
    return build_pose(run.body, playback.hip_centers[index], targets)


def move_frame(playback, index, time):
    move = playback.attempt.moves[index]
    sliding = time < SLIDE_TIME
    return Frame(
        pose=slide_pose(playback, index, slide_progress(time)),
        moving_limb=move.limb if sliding else None,
        move_number=index + 1,
        energy=playback.states[index if sliding else index + 1].energy,
        message="",
    )


def fall_frame(playback, time):
    """The failed move: reach for the hold, show the reason, then drop."""
    index = len(playback.states) - 1
    move = playback.attempt.moves[index]
    pose = slide_pose(playback, index, slide_progress(time))

    drop_time = time - SLIDE_TIME - HANG_TIME
    if drop_time > 0:
        # Falling things speed up: the distance grows with the time squared.
        pose = drop_pose(pose, min(drop_time / DROP_TIME, 1) ** 2)

    reason = playback.attempt.ending
    return Frame(
        pose=pose,
        moving_limb=move.limb,
        move_number=index + 1,
        energy=playback.states[index].energy,
        message=fall_message(move, reason) if time >= SLIDE_TIME else "",
    )


class Player:
    """What the keys do: choose a generation, pause and restart."""

    def __init__(self, run):
        self.run = run
        self.show_generation(1)

    @property
    def last_generation(self):
        return len(self.run.scores)

    def show_generation(self, number):
        """Play a generation from the start. Stays between the first and last."""
        self.generation = min(max(number, 1), self.last_generation)
        self.playback = make_playback(self.run, self.generation)
        self.restart()

    def restart(self):
        self.time = 0.0
        self.paused = False
        self.notice = ""

    def toggle_pause(self):
        self.paused = not self.paused

    def show_first_finish(self):
        number = first_finished_generation(self.run)
        if number is None:
            self.notice = "No generation finished in this run."
        else:
            self.show_generation(number)

    def advance(self, seconds):
        if not self.paused:
            self.time += seconds

    def frame(self):
        return frame_at(self.playback, self.time)


def make_player(seed, wall, body, config, attempt):
    """A player for one climb that was just made, instead of a saved run.

    Player shows a run of evolution. One climb is a run with one generation. It
    plays the moves again with the rules, and stops if the score differs.
    """
    return Player(
        SavedRun(
            seed=seed,
            wall=wall,
            body=body,
            config=config,
            scores=[attempt.score],
            candidates=[list(attempt.moves)],
            cache=PositionCache(body, wall, config),
        )
    )
