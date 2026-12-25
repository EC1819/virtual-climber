"""None of these tests climbs a test wall."""

import json
from dataclasses import replace

import pygame
import pytest
import torch

import replay_network
from attempt import FINISHED
from chosen_climber import build_climbers
from features import move_features
from final_comparison import describe_attempt
from network import MoveNetwork, WasteNetwork, chance_works
from network_climber import NO_NEW_MOVES, climb, peeking_chooser
from playback import ReplayError
from random_wall import make_random_wall
from replay_network import (
    check_same_as_saved,
    handle_key,
    load_test_result,
    make_replay,
    message_for,
)
from rules import BALANCE, ENERGY, REACH
from test_rules import BODY, CONFIG, OWN_BODY

SEEDS = range(12)  # not in any of the three groups
FAR_FUTURE = 1000
SETTINGS = {
    "confidence_level": 0.5,
    "waste_confidence_level": 0.5,
    "use_waste_network": True,
}


@pytest.fixture
def climbers():
    torch.manual_seed(0)
    return build_climbers(MoveNetwork(), WasteNetwork(), SETTINGS, OWN_BODY)


def peeking_climbers(climbers, seed):
    """Untrained networks fall at once. This climber makes long climbs."""
    choose = peeking_chooser(make_random_wall(seed), BODY, CONFIG)
    return replace(climbers, energy_rule=choose)


def result_with(attempt):
    return {
        "climbers": [
            {"chosen": False, "attempts": []},
            {"chosen": True, "attempts": [attempt]},
        ]
    }


def test_replayed_climb_ends_the_same_way_as_the_saved_one(climbers):
    endings = set()
    for seed in SEEDS:
        for tested in (climbers, peeking_climbers(climbers, seed)):
            # Save a climb like the final test does, through a JSON file's text.
            attempt = climb(make_random_wall(seed), BODY, CONFIG, tested.chosen)
            saved = json.loads(json.dumps(describe_attempt(seed, attempt)))

            replay = make_replay(seed, BODY, CONFIG, tested)
            check_same_as_saved(seed, replay.attempt, result_with(saved))
            replay.player.advance(FAR_FUTURE)
            end = replay.player.frame()

            assert end.energy == saved["energy_left"]
            assert end.move_number == len(saved["moves"]) == len(replay.predictions)
            message = message_for(end, replay.attempt)
            expected = {
                FINISHED: "Reached the top!",
                REACH: "Fell: reach",
                BALANCE: "Fell: balance",
                ENERGY: "Fell: energy",
                NO_NEW_MOVES: "Gave up",
            }
            assert message.startswith(expected[saved["ending"]])
            endings.add(saved["ending"])
    assert {FINISHED, REACH} <= endings


def test_a_different_climb_than_the_saved_one_is_an_error(climbers):
    replay = make_replay(0, BODY, CONFIG, climbers)
    saved = describe_attempt(0, replay.attempt)

    with pytest.raises(ReplayError, match="have changed"):
        changed = {**saved, "ending": "something else"}
        check_same_as_saved(0, replay.attempt, result_with(changed))


def test_test_walls_are_refused_until_the_result_is_saved(tmp_path, monkeypatch):
    path = tmp_path / "final.json"
    monkeypatch.setattr(replay_network, "RESULT_FILE", path)

    assert load_test_result(20000) is None  # a validation wall is always fine
    with pytest.raises(ReplayError, match="test wall"):
        load_test_result(40000)
    path.write_text('{"climbers": []}', encoding="utf-8")
    assert load_test_result(40000) == {"climbers": []}


def test_height_test_walls_are_refused_until_that_test_was_run(tmp_path, monkeypatch):
    path = tmp_path / "height_test.json"
    monkeypatch.setattr(replay_network, "HEIGHT_TEST", path)

    for seed in (50000, 50129):
        with pytest.raises(ReplayError, match="--test"):
            load_test_result(seed)
    path.write_text("{}", encoding="utf-8")
    assert load_test_result(50000) is None  # not a wall of the final test


def test_predictions_are_about_the_moves_that_were_played(climbers):
    replay = make_replay(0, BODY, CONFIG, peeking_climbers(climbers, 0))
    playback = replay.player.playback
    assert len(replay.predictions) > 2

    for index, prediction in enumerate(replay.predictions):
        features = move_features(
            playback.states[index],
            replay.attempt.moves[index],
            make_random_wall(0),
            playback.hip_centers[index],
            OWN_BODY,
        )
        chance = chance_works(climbers.network, torch.tensor([features])).item()
        assert prediction.chance == chance
        assert prediction.waste is not None


def test_no_waste_is_shown_if_the_second_network_was_dropped(climbers):
    dropped = replace(climbers, use_waste_network=False)
    replay = make_replay(0, BODY, CONFIG, dropped)
    assert all(prediction.waste is None for prediction in replay.predictions)


def test_space_pauses_and_r_starts_again(climbers):
    player = make_replay(0, BODY, CONFIG, climbers).player
    player.advance(1)
    handle_key(pygame.K_SPACE, player)
    player.advance(1)
    assert (player.time, player.paused) == (1, True)
    handle_key(pygame.K_r, player)
    assert (player.time, player.paused) == (0, False)
