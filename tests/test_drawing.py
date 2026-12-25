"""The windows are drawn without a screen, by SDL's "dummy" video driver."""

import math

import pygame
import pytest
import torch

import drawing
import replay
import replay_network
from attempt import run_attempt
from chosen_climber import build_climbers
from colors import (
    ENERGY_HIGH_COLOR,
    ENERGY_LOW_COLOR,
    ENERGY_MIDDLE_COLOR,
    FINISH_COLOR,
    HOLD_COLORS,
    SELECTED_COLOR,
    SHOE_COLOR,
    SKIN_COLOR,
)
from game import CLICK_RADIUS, Game
from network import MoveNetwork, WasteNetwork
from pictures import (
    WallPicture,
    darker,
    draw_climber,
    hold_color,
    hold_shape,
    tangent_corners,
    to_screen,
)
from playback import REST_TIME, SLIDE_TIME, Player, SavedRun
from pose import build_pose
from rules import PositionCache
from test_attempt import CLIMB_TO_FINISH
from test_replay_network import SETTINGS
from test_rules import BODY, CONFIG, WALL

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
    climbers = build_climbers(MoveNetwork(), WasteNetwork(), SETTINGS)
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
        end_color = darker(SKIN_COLOR) if name.endswith("hand") else SHOE_COLOR
        for point, color in ((limb.joint, SKIN_COLOR), (limb.end, end_color)):
            drawn = surface.get_at(to_screen(point, WALL))
            # Shrinking rounds, so a color can be off by a little.
            assert tuple(drawn)[:3] == pytest.approx(tuple(color)[:3], abs=3)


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
