"""None of these tests climbs a test wall."""

import pytest
from PIL import Image

import replay_network
from drawing import window_size
from make_gif import END_TIME, climb_seconds, save_gif
from playback import frame_at
from replay_network import load_replay, make_replay
from test_replay_network import climbers, peeking_climbers  # noqa: F401 (a fixture)
from test_rules import BODY, CONFIG

FAR_FUTURE = 1000


@pytest.fixture(params=["falls", "climbs on"])
def replay(request, climbers):  # noqa: F811
    if request.param == "climbs on":
        climbers = peeking_climbers(climbers, 0)
    return make_replay(0, BODY, CONFIG, climbers)


def test_a_short_climb_gives_a_moving_gif_of_the_whole_window(replay, tmp_path):
    path = tmp_path / "docs" / "climb.gif"  # the folder does not exist yet
    save_gif(replay, path)

    with Image.open(path) as gif:
        assert gif.n_frames > 1
        assert gif.size == window_size(replay.player.run.wall)
        # Equal frames in a row are saved as one frame that is shown longer.
        milliseconds = 0
        for number in range(gif.n_frames):
            gif.seek(number)
            milliseconds += gif.info["duration"]
    expected = climb_seconds(replay.player.playback) + END_TIME
    assert milliseconds / 1000 == pytest.approx(expected, abs=0.05)


def test_the_climb_has_just_ended_after_climb_seconds(replay):
    playback = replay.player.playback
    end = climb_seconds(playback)
    last = frame_at(playback, FAR_FUTURE)
    assert frame_at(playback, end + 0.01) == last
    # Just before that, a fallen climber is still standing up, or the message is
    # not there yet.
    assert frame_at(playback, end - 0.01) != last


def test_a_test_wall_is_refused_until_the_final_test_was_run(tmp_path, monkeypatch):
    monkeypatch.setattr(replay_network, "RESULT_FILE", tmp_path / "final.json")
    with pytest.raises(SystemExit, match="test wall"):
        load_replay(40000)
