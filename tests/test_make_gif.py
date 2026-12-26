"""None of these tests climbs a test wall."""

import pytest
from PIL import Image

import body_options
import make_gif
from drawing import window_size
from make_gif import END_TIME, climb_seconds, save_gif
from playback import frame_at
from replay_network import load_replay, make_replay
from test_replay_network import climbers, peeking_climbers  # noqa: F401 (a fixture)
from test_rules import BODY, CONFIG
from test_secret_walls import no_results  # noqa: F401 (a fixture)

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


@pytest.mark.parametrize("seed", [40000, 60000, 70000])
def test_a_test_wall_is_refused_until_its_test_was_run(seed, no_results):
    with pytest.raises(SystemExit, match="test wall"):
        load_replay(seed, {"height": 160})


@pytest.mark.parametrize(
    "arguments, weight, strength",
    [([], 70, 35), (["--weight", "60", "--strength", "18"], 60, 18)],
)
@pytest.mark.parametrize("round_number", [None, 0, 2])
def test_weight_strength_and_round(
    arguments, weight, strength, round_number, tmp_path, monkeypatch, capsys
):
    own = {"height": 160, "weight": 70, "hand_strength": 35}
    made = []

    def fake_save_gif(replay, path):
        made.append(replay)
        path.write_bytes(b"a small file")

    monkeypatch.setattr(body_options, "load_climber_measurements", lambda folder: own)
    monkeypatch.setattr(make_gif, "load_replay", lambda *about: about)
    monkeypatch.setattr(make_gif, "save_gif", fake_save_gif)
    path = tmp_path / "fall.gif"
    if round_number is not None:
        arguments = [*arguments, "--round", str(round_number)]
    make_gif.main(["--seed", "3", "--output", str(path), *arguments])

    measurements = {"height": 160, "weight": weight, "hand_strength": strength}
    assert made == [(3, measurements, round_number)]
    assert str(path) in capsys.readouterr().out
