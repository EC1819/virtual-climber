"""Replay a saved run: which position to show at which time. No pygame here.

The rules decide every move. The reaching and falling in between are only for looks.
"""

import json
import math
from dataclasses import dataclass, fields, replace

from attempt import FINISH_SCORE, FINISHED, OUT_OF_MOVES, Attempt, run_attempt
from body import Body, build_body
from game import fall_message
from pose import Pose, build_pose, limb_roots
from rules import (
    FEET,
    HANDS,
    STRENGTH,
    Config,
    Move,
    PositionCache,
    holds_in_use,
    start_state,
    try_move,
)
from wall import Wall, build_wall

# All times are in seconds.
SLIDE_TIME = 0.5  # one move
REST_TIME = 0.3  # before the first move and after each move
HANG_TIME = 1.0  # after a failed move, before the climber drops
DROP_TIME = 0.6  # until the feet touch the floor
LAND_TIME = 0.8  # bending the knees and standing up again

SWING = 0.15  # how far a reaching limb swings out, as a part of its path

LET_GO_PART = 0.4  # the part of the drop in which the limbs leave their holds
BEND_PART = 0.3  # the part of the landing in which the knees bend

# Body shapes for a fall: (hands, feet). Hands are measured from the shoulders and
# feet from the hips, as (outward, up) parts of the arm or leg length.
FALLING = ((0.62, 0.55), (0.16, -0.80))
LANDING = ((0.62, -0.25), (0.20, -0.62))
STANDING = ((0.12, -0.95), (0.08, -0.98))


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
    effort: float  # the part of its strength that each hand uses
    message: str


def load_run(path):
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if "wall" not in data:
        raise ReplayError(
            "This file was saved without its wall. Run run_evolution.py again."
        )
    if set(data["config"]) != {field.name for field in fields(Config)}:
        raise ReplayError(
            "This file was saved when the rules had other settings. "
            "Run run_evolution.py again."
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


def ease(part):
    """Turn an even progress (0 to 1) into one that starts and stops gently."""
    part = min(max(part, 0), 1)
    return part * part * (3 - 2 * part)


def slide_progress(time):
    """How far a move is after `time` seconds, from 0 to 1."""
    return ease(time / SLIDE_TIME)


def swing_path(start, end, body_center, progress):
    """Where a limb is on its way from start to end, swinging out from the body.

    progress * (1 - progress) is 0 at the start and the end, and largest halfway,
    where it is 1/4. Times 4 makes that 1.
    """
    x, y = between(start, end, progress)
    # The path turned by 90 degrees, so it is as long as the path itself.
    out_x, out_y = start[1] - end[1], end[0] - start[0]

    # There are two sides. Turn it around if it points toward the body.
    middle_x, middle_y = between(start, end, 0.5)
    away_x, away_y = middle_x - body_center[0], middle_y - body_center[1]
    if out_x * away_x + out_y * away_y < 0:
        out_x, out_y = -out_x, -out_y

    step = SWING * 4 * progress * (1 - progress)
    return (x + step * out_x, y + step * out_y)


def hold_positions(run, state):
    return {limb: run.wall.holds[hold] for limb, hold in holds_in_use(state).items()}


def slide_pose(playback, index, progress):
    """The pose while playing the move at `index` (counting from 0)."""
    run = playback.run
    move = playback.attempt.moves[index]

    # A failed move has no next body position, so then the hips stay in place.
    start = end = playback.hip_centers[index]
    if index + 1 < len(playback.hip_centers):
        end = playback.hip_centers[index + 1]

    # The body halfway through the move decides the side of the swing. It is the
    # same point during the whole move, so the side can't change on the way.
    body_x, body_y = between(start, end, 0.5)
    if move.limb in HANDS:
        body_y += run.body.torso  # hands swing away from the chest, feet from the hips

    targets = hold_positions(run, playback.states[index])
    targets[move.limb] = swing_path(
        targets[move.limb], run.wall.holds[move.hold], (body_x, body_y), progress
    )
    return build_pose(run.body, between(start, end, progress), targets)


def shape_targets(body, hip_center, shape):
    """Where the hands and feet are for a body shape, such as FALLING."""
    hands, feet = shape
    targets = {}
    for name, (x, y) in limb_roots(body, hip_center).items():
        if name in HANDS:
            (outward, up), length = hands, body.arm_length
        else:
            (outward, up), length = feet, body.leg_length
        if name.startswith("left"):
            outward = -outward
        targets[name] = (x + outward * length, y + up * length)
    return targets


def between_shapes(start, end, progress):
    return tuple(between(a, b, progress) for a, b in zip(start, end))


def standing_height(body, shape, highest):
    """How high the hips are if the feet of this shape are on the floor.

    Never more than highest, so that a climber who starts very low can't be
    lifted by falling.
    """
    _, (_, feet_up) = shape
    return min(-feet_up * body.leg_length, highest)


def drop_pose(body, held, part):
    """Let go and fall, until the feet touch the floor.

    held is the pose on the wall. part is the part of DROP_TIME that is over.
    """
    x, start_y = held.hip_center
    end_y = standing_height(body, FALLING, highest=start_y)
    # Falling things speed up: the distance grows with the time squared.
    y = start_y + (end_y - start_y) * part**2

    targets = shape_targets(body, (x, y), FALLING)
    let_go = ease(part / LET_GO_PART)
    for name, limb in held.limbs.items():
        # Where the hand or foot would be if it only moved down with the body.
        moved_down = (limb.end[0], limb.end[1] - start_y + y)
        target_x, target_y = between(moved_down, targets[name], let_go)
        targets[name] = (target_x, max(target_y, 0))  # the floor stops it
    return build_pose(body, (x, y), targets)


def land_pose(body, held, part):
    """Bend the knees quickly, then stand up slowly. The feet stay on the floor.

    part is the part of LAND_TIME that is over.
    """
    x, held_y = held.hip_center
    touch_y = standing_height(body, FALLING, highest=held_y)
    low_y = standing_height(body, LANDING, highest=touch_y)
    if part < BEND_PART:
        # Fast at first and slower at the end: the legs brake the fall.
        progress = 1 - (1 - part / BEND_PART) ** 2
        shape = between_shapes(FALLING, LANDING, progress)
        y = touch_y + (low_y - touch_y) * progress
    else:
        progress = ease((part - BEND_PART) / (1 - BEND_PART))
        shape = between_shapes(LANDING, STANDING, progress)
        stand_y = standing_height(body, STANDING, highest=body.leg_length)
        y = low_y + (stand_y - low_y) * progress

    targets = shape_targets(body, (x, y), shape)
    for name in FEET:
        targets[name] = (targets[name][0], 0)
    return build_pose(body, (x, y), targets)


def effort_in(playback, index):
    """The effort of the hands in a position, with every limb on its hold."""
    position, _ = playback.run.cache.find_position(playback.states[index])
    return position.effort


def effort_during(playback, index):
    """The effort of the hands while the limb of this move is off the wall.

    The rules ask the same question before every move.
    """
    limb = playback.attempt.moves[index].limb
    lifted = replace(playback.states[index], **{limb: None})
    position, reason = playback.run.cache.find_position(lifted)
    if position is not None:
        return position.effort
    if reason == STRENGTH:
        return 1.0  # already too much for the hands that are left
    # No body position reaches or balances, so there is no effort to show. Keep
    # the one from before the move.
    return effort_in(playback, index)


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
        effort=effort_in(playback, number),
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
        effort=(
            effort_during(playback, index)
            if sliding
            else effort_in(playback, index + 1)
        ),
        message="",
    )


def fall_frame(playback, time):
    """The failed move: reach for the hold, show the reason, drop and land."""
    index = len(playback.states) - 1
    move = playback.attempt.moves[index]
    body = playback.run.body
    pose = slide_pose(playback, index, slide_progress(time))

    drop_time = time - SLIDE_TIME - HANG_TIME
    if drop_time >= DROP_TIME:
        pose = land_pose(body, pose, min((drop_time - DROP_TIME) / LAND_TIME, 1))
    elif drop_time > 0:
        pose = drop_pose(body, pose, drop_time / DROP_TIME)

    reason = playback.attempt.ending
    if drop_time > 0:
        effort = 0.0  # it let go
    elif reason == STRENGTH and time >= SLIDE_TIME:
        effort = 1.0  # the limb arrived, and now the hands give up
    else:
        effort = effort_during(playback, index)

    return Frame(
        pose=pose,
        moving_limb=move.limb if drop_time <= 0 else None,  # None: it let go
        move_number=index + 1,
        energy=playback.states[index].energy,
        effort=effort,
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
