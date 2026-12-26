"""The windows are drawn without a screen, by SDL's "dummy" video driver."""

import math
import random
from dataclasses import replace

import pygame
import pytest
import torch

import drawing
import replay
import replay_network
from attempt import run_attempt
from chosen_climber import build_climbers
from climber_picture import (
    SPLINE_STEPS,
    WRIST_BEFORE_HOLD,
    Figure,
    Painter,
    draw_climber,
    smooth_line,
    tangent_corners,
)
from colors import (
    BAR_BACK_COLOR,
    EFFORT_HIGH_COLOR,
    EFFORT_LOW_COLOR,
    EFFORT_MIDDLE_COLOR,
    ENERGY_HIGH_COLOR,
    ENERGY_LOW_COLOR,
    ENERGY_MIDDLE_COLOR,
    FINISH_COLOR,
    HOLD_COLORS,
    SELECTED_COLOR,
    SHIRT_COLOR,
    SHOE_COLOR,
    SKIN_COLOR,
)
from game import CLICK_RADIUS, Game
from network import MoveNetwork, WasteNetwork
from pictures import (
    WallPicture,
    hold_color,
    hold_shape,
    to_screen,
)
from playback import REST_TIME, SLIDE_TIME, Player, SavedRun
from pose import build_pose
from rules import PositionCache
from test_attempt import CLIMB_TO_FINISH
from test_replay_network import SETTINGS
from test_rules import BODY, CONFIG, OWN_BODY, WALL

MANY_HOLDS = range(100)


@pytest.fixture(autouse=True)
def no_screen(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    yield
    drawing.load_font.cache_clear()  # fonts stop working after pygame.quit()
    pygame.quit()


def make_player():
    """A saved run with one generation, which climbs to the finish."""
    score = run_attempt(CLIMB_TO_FINISH, BODY, WALL, CONFIG).score
    cache = PositionCache(BODY, WALL, CONFIG)
    return Player(
        SavedRun(0, WALL, BODY, CONFIG, [score], [list(CLIMB_TO_FINISH)], cache)
    )


def make_network_replay():
    torch.manual_seed(0)
    climbers = build_climbers(MoveNetwork(), WasteNetwork(), SETTINGS, OWN_BODY)
    return replay_network.make_replay(0, BODY, CONFIG, climbers)


def click(position):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=position)


def press(key):
    return pygame.event.Event(pygame.KEYDOWN, key=key)


def test_a_hold_has_the_same_shape_every_time():
    for hold in MANY_HOLDS:
        assert hold_shape(hold) == hold_shape(hold)
    assert hold_shape(0) != hold_shape(1)


def test_every_visible_part_of_a_hold_can_be_clicked():
    for hold in MANY_HOLDS:
        assert all(math.hypot(x, y) <= CLICK_RADIUS for x, y in hold_shape(hold))


def test_only_the_finish_is_red():
    assert FINISH_COLOR not in HOLD_COLORS
    for hold in MANY_HOLDS:
        assert hold_color(hold, is_finish=True) == FINISH_COLOR
        assert hold_color(hold, is_finish=False) in HOLD_COLORS


def test_clicking_a_hold_selects_the_limb_on_it():
    surface = drawing.open_window(WALL)
    wall_picture = WallPicture(WALL)
    game = Game(BODY, WALL, CONFIG)
    for limb, hold in WALL.start.items():
        game.deselect()
        event = click(to_screen(WALL.holds[hold], WALL))
        drawing.handle_event(event, game, wall_picture)
        assert game.selected == limb
        drawing.draw_game(surface, game, wall_picture)


def test_clicking_a_second_hold_moves_the_selected_limb_there():
    game = Game(BODY, WALL, CONFIG)
    wall_picture = WallPicture(WALL)
    move = CLIMB_TO_FINISH[0]
    for hold in (WALL.start[move.limb], move.hold):
        event = click(to_screen(WALL.holds[hold], WALL))
        drawing.handle_event(event, game, wall_picture)
    assert getattr(game.state, move.limb) == move.hold


@pytest.mark.parametrize(
    "module, show, make_subject",
    [
        (drawing, drawing.run, lambda: Game(BODY, WALL, CONFIG)),
        (replay, replay.show, make_player),
        (replay_network, replay_network.show, make_network_replay),
    ],
    ids=["main", "replay", "replay_network"],
)
def test_every_window_draws_a_frame_and_n_hides_the_numbers(
    module, show, make_subject, monkeypatch
):
    drawn = []  # for every frame, whether it had numbers

    class WatchedPicture(WallPicture):
        def draw(self, surface):
            super().draw(surface)
            drawn.append(self.show_numbers)

    monkeypatch.setattr(module, "WallPicture", WatchedPicture)
    # The window's own loop gets the N key, then the closed window.
    pygame.event.post(press(pygame.K_n))
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    show(make_subject())
    assert drawn == [False]


def test_n_changes_only_whether_the_numbers_are_drawn():
    surface = drawing.open_window(WALL)
    wall_picture = WallPicture(WALL)

    def picture():
        wall_picture.draw(surface)
        return pygame.image.tobytes(surface, "RGB")

    with_numbers = picture()
    wall_picture.handle_key(pygame.K_n)
    without_numbers = picture()
    wall_picture.handle_key(pygame.K_n)
    assert with_numbers != without_numbers
    assert picture() == with_numbers


def count_pixels(surface, color):
    """How many pixels have this color, or almost."""
    return pygame.mask.from_threshold(surface, color, (6, 6, 6, 255)).count()


def test_main_outlines_the_selected_limb():
    surface = drawing.open_window(WALL)
    wall_picture = WallPicture(WALL)
    game = Game(BODY, WALL, CONFIG)
    drawing.draw_game(surface, game, wall_picture)
    assert count_pixels(surface, SELECTED_COLOR) == 0
    for limb in WALL.start:
        game.selected = limb
        drawing.draw_game(surface, game, wall_picture)
        assert count_pixels(surface, SELECTED_COLOR) > 50


def test_the_panel_shows_the_round(monkeypatch):
    texts = []
    real_draw_text = replay_network.draw_text

    def watched_draw_text(surface, text, *others):
        texts.append(text)
        return real_draw_text(surface, text, *others)

    monkeypatch.setattr(replay_network, "draw_text", watched_draw_text)
    subject = replace(make_network_replay(), round_number=2)
    wall = subject.player.run.wall
    surface = drawing.open_window(wall)
    replay_network.draw_replay(surface, subject, WallPicture(wall))
    assert texts[:2] == ["Wall 0", "Practice round 2"]


@pytest.mark.parametrize("name", ["replay", "replay_network"])
def test_replays_outline_the_moving_limb(name):
    if name == "replay":
        subject = player = make_player()
        draw = replay.draw_replay
    else:
        subject = make_network_replay()
        player = subject.player
        draw = replay_network.draw_replay
    surface = drawing.open_window(player.run.wall)
    wall_picture = WallPicture(player.run.wall)

    draw(surface, subject, wall_picture)
    assert player.frame().moving_limb is None
    assert count_pixels(surface, SELECTED_COLOR) == 0

    player.advance(REST_TIME + SLIDE_TIME / 2)
    draw(surface, subject, wall_picture)
    assert player.frame().moving_limb is not None
    assert count_pixels(surface, SELECTED_COLOR) > 50


def has_color(surface, point, color, distance=0):
    """Whether this place on the wall, or a pixel close to it, has the color."""
    x, y = to_screen(point, WALL)
    steps = range(-distance, distance + 1)
    pixels = [surface.get_at((x + a, y + b)) for a in steps for b in steps]
    # Shrinking rounds, so a color can be off by a little.
    return any(
        tuple(pixel)[:3] == pytest.approx(tuple(color)[:3], abs=3) for pixel in pixels
    )


def test_elbows_knees_hands_and_feet_are_drawn_where_the_pose_puts_them():
    # Arms and legs wide apart, so that no part covers another.
    targets = {
        "left_hand": (45, 215),
        "right_hand": (155, 215),
        "left_foot": (55, 60),
        "right_foot": (145, 60),
    }
    pose = build_pose(BODY, (100, 130), targets)
    surface = drawing.open_window(WALL)
    draw_climber(surface, WALL, BODY, pose, None)
    for name, limb in pose.limbs.items():
        assert has_color(surface, limb.joint, SKIN_COLOR)
        if name.endswith("foot"):
            assert has_color(surface, limb.end, SHOE_COLOR)
        else:
            # A line between two fingers is right on the hold, so look next to it.
            assert has_color(surface, limb.end, SKIN_COLOR, distance=2)


def player_of(subject):
    """Both replays are played by a Player. replay.py has nothing around it."""
    return subject if isinstance(subject, Player) else subject.player


HIDDEN_HAND = (108, 160)  # behind the chest, away from the folds in the shirt


def hidden_hand_poses():
    """A pose with the right hand behind the body, and one with it elsewhere.

    Only that hand is different, so the shirt looks the same in both.
    """
    targets = {
        "left_hand": (45, 215),
        "right_hand": HIDDEN_HAND,
        "left_foot": (55, 60),
        "right_foot": (145, 60),
    }
    hidden = build_pose(BODY, (100, 130), targets)
    elsewhere = replace(hidden.limbs["right_hand"], end=(170, 160))
    return hidden, replace(hidden, limbs={**hidden.limbs, "right_hand": elsewhere})


def test_a_hand_in_front_of_the_chest_is_covered_by_the_shirt():
    hidden, elsewhere = hidden_hand_poses()
    surface = drawing.open_window(WALL)
    draw_climber(surface, WALL, BODY, hidden, None)
    assert has_color(surface, HIDDEN_HAND, SHIRT_COLOR)
    # The hand is really drawn there. Only the body is in front of it.
    assert hidden.limbs["right_hand"].end == pytest.approx(HIDDEN_HAND)


@pytest.mark.parametrize(
    "module, make_subject, is_visible",
    [
        (drawing, lambda: Game(BODY, WALL, CONFIG), True),
        (replay, make_player, False),
        (replay_network, make_network_replay, False),
    ],
    ids=["main", "replay", "replay_network"],
)
def test_only_main_shows_where_a_covered_hand_is(
    module, make_subject, is_visible, monkeypatch
):
    subject = make_subject()
    wall = WALL if module is drawing else player_of(subject).run.wall
    surface = drawing.open_window(wall)
    wall_picture = WallPicture(wall)
    x, y = to_screen(HIDDEN_HAND, wall)

    def picture_around_the_hand(pose):
        if module is drawing:
            subject.pose = pose
            drawing.draw_game(surface, subject, wall_picture)
        else:
            player = player_of(subject)
            frame = replace(player.frame(), pose=pose)
            monkeypatch.setattr(player, "frame", lambda: frame)
            module.draw_replay(surface, subject, wall_picture)
        part = surface.subsurface((x - 12, y - 12, 24, 24))
        return pygame.image.tobytes(part, "RGB")

    hidden, elsewhere = (picture_around_the_hand(p) for p in hidden_hand_poses())
    assert (hidden != elsewhere) == is_visible


@pytest.mark.parametrize("limb", ["left_hand", "right_hand", "left_foot", "right_foot"])
def test_a_covered_limb_still_gets_its_yellow_line(limb):
    # Both hands are behind the chest, and the feet are right below the hips.
    targets = {
        "left_hand": (92, 160),
        "right_hand": HIDDEN_HAND,
        "left_foot": (96, 80),
        "right_foot": (104, 80),
    }
    pose = build_pose(BODY, (100, 130), targets)
    surface = pygame.Surface(drawing.window_size(WALL))
    draw_climber(surface, WALL, BODY, pose, None)
    assert count_pixels(surface, SELECTED_COLOR) == 0
    draw_climber(surface, WALL, BODY, pose, limb)
    assert count_pixels(surface, SELECTED_COLOR) > 50


def test_no_part_of_the_climber_is_cut_off(monkeypatch):
    # Only a small box around the climber is drawn. If something touches its
    # border, the box is too small.
    real_shrink = Painter.shrink

    def checked_shrink(painter):
        width, height = painter.big.get_size()
        used = painter.big.get_bounding_rect()
        assert used.left > 0 and used.right < width
        assert used.top > 0 and used.bottom < height
        return real_shrink(painter)

    monkeypatch.setattr(Painter, "shrink", checked_shrink)
    surface = pygame.Surface(drawing.window_size(WALL))
    rng = random.Random(0)
    for _ in range(100):
        targets = {}
        for limb in WALL.start:
            low, high = (-40, 150) if limb.endswith("hand") else (-110, 30)
            targets[limb] = (100 + rng.uniform(-110, 110), 130 + rng.uniform(low, high))
        pose = build_pose(BODY, (100, 130), targets)
        selected = rng.choice(list(targets))
        draw_climber(surface, WALL, BODY, pose, selected, show_hidden=True)


def test_a_smooth_line_goes_through_all_its_points():
    points = [(0, 0), (10, 2), (14, 9), (3, 12)]
    assert smooth_line(points)[::SPLINE_STEPS] == [pytest.approx(p) for p in points]


def test_toes_turn_gradually_when_the_foot_crosses_over():
    angles = []
    for x in range(20, 181):  # one cm at a time, from far left to far right
        pose = build_pose(BODY, (100, 130), {"right_foot": (x, 125)})
        toes_x, toes_y = Figure(BODY, pose).toes("right_foot")
        angles.append(math.degrees(math.atan2(toes_y, toes_x)))

    assert angles[0] < -90 < angles[-1]  # first to the left, at the end to the right
    steps = [abs(after - before) for before, after in zip(angles, angles[1:])]
    assert max(steps) < 5


def test_a_hand_is_not_longer_than_a_forearm_that_points_at_the_wall():
    pose = build_pose(BODY, (100, 130), {})
    limb = replace(pose.limbs["left_hand"], joint=(50, 150), end=(50, 153))
    figure = Figure(BODY, replace(pose, limbs={**pose.limbs, "left_hand": limb}))

    wrist = figure.before_hold("left_hand", WRIST_BEFORE_HOLD)
    assert 150 < wrist[1] < 153


def test_the_sides_of_a_tapered_limb_touch_both_circles():
    start, end = (10, 20), (40, 60)
    corners = tangent_corners(start, 8, end, 3)
    for corner, center, radius in zip(corners, (start, end, end, start), (8, 3, 3, 8)):
        assert math.dist(corner, center) == pytest.approx(radius)
    # A side that only touches a circle is at a right angle to its radius.
    for a, b in ((corners[0], corners[1]), (corners[3], corners[2])):
        side = (b[0] - a[0], b[1] - a[1])
        radius = (a[0] - start[0], a[1] - start[1])
        assert side[0] * radius[0] + side[1] * radius[1] == pytest.approx(0, abs=1e-9)


def test_no_gap_to_fill_if_one_circle_is_inside_the_other():
    assert tangent_corners((0, 0), 5, (1, 0), 2) is None
    assert tangent_corners((0, 0), 5, (0, 0), 5) is None


@pytest.mark.parametrize(
    "energy, color",
    [
        (100, ENERGY_HIGH_COLOR),
        (50.1, ENERGY_HIGH_COLOR),
        (50, ENERGY_MIDDLE_COLOR),
        (20, ENERGY_MIDDLE_COLOR),
        (19.9, ENERGY_LOW_COLOR),
        (0, ENERGY_LOW_COLOR),
    ],
)
def test_energy_color_changes_at_50_and_20(energy, color):
    assert drawing.energy_color(energy) == color


@pytest.mark.parametrize(
    "effort, color",
    [
        (0.49, EFFORT_LOW_COLOR),
        (0.496, EFFORT_MIDDLE_COLOR),  # shown as 50%, so it gets the color of 50%
        (0.50, EFFORT_MIDDLE_COLOR),
        (0.79, EFFORT_MIDDLE_COLOR),
        (0.80, EFFORT_HIGH_COLOR),
    ],
)
def test_effort_bar_changes_color_at_50_and_80(effort, color):
    surface = pygame.Surface(drawing.window_size(WALL))
    # No energy, so only the lower bar has a color.
    y = drawing.draw_bars(surface, 0, 100, effort, 0)
    x = drawing.panel_x(surface)
    width = drawing.PANEL_WIDTH - drawing.MARGIN
    end = x + round(width * round(effort, 2))

    assert surface.get_at((x, y))[:3] == color
    assert surface.get_at((end - 1, y))[:3] == color
    assert surface.get_at((end, y))[:3] == BAR_BACK_COLOR


@pytest.mark.parametrize(
    "module, make_subject",
    [
        (drawing, lambda: Game(BODY, WALL, CONFIG)),
        (replay, make_player),
        (replay_network, make_network_replay),
    ],
    ids=["main", "replay", "replay_network"],
)
def test_every_window_shows_the_effort_bar(module, make_subject, monkeypatch):
    subject = make_subject()
    wall = WALL if module is drawing else player_of(subject).run.wall
    surface = drawing.open_window(wall)
    wall_picture = WallPicture(wall)
    if module is drawing:
        subject.effort = 0.9
        drawing.draw_game(surface, subject, wall_picture)
    else:
        player = player_of(subject)
        frame = replace(player.frame(), effort=0.9)
        monkeypatch.setattr(player, "frame", lambda: frame)
        module.draw_replay(surface, subject, wall_picture)

    # The energy is still 100, which is green. So everything red is the effort.
    panel = surface.subsurface(
        (drawing.panel_x(surface), 0, drawing.PANEL_WIDTH, surface.get_height())
    )
    filled = round((drawing.PANEL_WIDTH - drawing.MARGIN) * 0.9)
    assert count_pixels(panel, EFFORT_HIGH_COLOR) == filled * drawing.BAR_THICKNESS
