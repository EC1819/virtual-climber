"""These tests use a made-up height of 100, so they don't depend on climber.json."""

import json

import pytest

from body import (
    NOT_LENGTHS,
    build_body,
    load_climber_measurements,
    scale_measurements,
    standing_reach_difference,
)

ONLY_HEIGHT = {
    "height": 100,
    "arm_span": None,
    "standing_reach": None,
    "hip_height": None,
    "shoulder_height": None,
}
ALL_MEASURED = {
    "height": 160,
    "arm_span": 168,
    "standing_reach": 204,
    "hip_height": 88,
    "shoulder_height": 130,
}


def test_estimates_are_used_when_values_are_null():
    body = build_body(ONLY_HEIGHT)

    assert body.shoulder_width == pytest.approx(20)
    assert body.hip_width == pytest.approx(10)
    assert body.arm_length == pytest.approx(40)  # (100 - 20) / 2
    assert body.upper_arm == pytest.approx(16.8)  # 42% of 40
    assert body.forearm == pytest.approx(23.2)  # 58% of 40
    assert body.leg_length == pytest.approx(53)
    assert body.thigh == pytest.approx(24.38)  # 46% of 53
    assert body.lower_leg == pytest.approx(28.62)  # 54% of 53
    assert body.torso == pytest.approx(28.8)  # 81.8 - 53
    assert body.weight == pytest.approx(22)  # 22 x 1 meter squared
    assert body.hand_strength == pytest.approx(11)  # half of 22


def test_measured_values_replace_estimates():
    body = build_body(
        {**ONLY_HEIGHT, "arm_span": 110, "hip_height": 50, "shoulder_height": 80}
    )

    assert body.arm_length == pytest.approx(45)  # (110 - 20) / 2
    assert body.leg_length == pytest.approx(50)
    assert body.torso == pytest.approx(30)


def test_weight_and_hand_strength():
    # 22 x 1.6 squared = 56.32
    estimated = build_body(ALL_MEASURED)
    assert estimated.weight == pytest.approx(56.32)
    assert estimated.hand_strength == pytest.approx(28.16)

    # A measured weight also changes the estimate of the strength.
    heavy = build_body({**ALL_MEASURED, "weight": 70, "hand_strength": None})
    assert (heavy.weight, heavy.hand_strength) == (70, 35)

    strong = build_body({**ALL_MEASURED, "weight": 70, "hand_strength": 50})
    assert (strong.weight, strong.hand_strength) == (70, 50)


def test_one_measured_value_leaves_the_other_estimates_alone():
    body = build_body({**ONLY_HEIGHT, "arm_span": 110})

    assert body.arm_length == pytest.approx(45)
    assert body.leg_length == pytest.approx(53)
    assert body.torso == pytest.approx(28.8)


def test_standing_reach_is_compared_but_does_not_change_the_body():
    measurements = {**ONLY_HEIGHT, "standing_reach": 125}
    body = build_body(measurements)

    # The model reaches 81.8 + 40 = 121.8.
    assert standing_reach_difference(measurements, body) == pytest.approx(3.2)
    assert body == build_body(ONLY_HEIGHT)


def test_no_difference_when_standing_reach_is_null():
    assert standing_reach_difference(ONLY_HEIGHT, build_body(ONLY_HEIGHT)) is None


def write_heights(folder, heights):
    for name, height in heights.items():
        text = json.dumps({**ONLY_HEIGHT, "height": height})
        (folder / name).write_text(text, encoding="utf-8")


def test_own_measurements_win_over_the_example(tmp_path, capsys):
    write_heights(tmp_path, {"climber.json": 123, "climber.example.json": 100})

    assert load_climber_measurements(tmp_path)["height"] == 123
    # Only the file name is printed, nothing that was measured.
    assert capsys.readouterr().out == "Using the measurements in climber.json\n"


def test_example_is_used_without_own_measurements(tmp_path, capsys):
    write_heights(tmp_path, {"climber.example.json": 100})

    assert load_climber_measurements(tmp_path)["height"] == 100
    printed = capsys.readouterr().out
    assert printed == "Using the measurements in climber.example.json\n"


def test_every_measurement_is_scaled():
    # 200 / 160 = 1.25
    assert scale_measurements(ALL_MEASURED, 200) == pytest.approx(
        {
            "height": 200,
            "arm_span": 210,
            "standing_reach": 255,
            "hip_height": 110,
            "shoulder_height": 162.5,
        }
    )
    assert ALL_MEASURED["height"] == 160  # the original did not change


def test_every_body_length_is_scaled():
    body = build_body(ALL_MEASURED)
    taller = build_body(scale_measurements(ALL_MEASURED, 200))

    lengths = [name for name in vars(body) if name not in NOT_LENGTHS]
    assert len(lengths) == 9
    for name in lengths:
        assert getattr(taller, name) == pytest.approx(1.25 * getattr(body, name))


def test_weight_and_hand_strength_are_not_scaled():
    measured = {**ALL_MEASURED, "weight": 60, "hand_strength": 40}
    scaled = scale_measurements(measured, 200)
    assert (scaled["weight"], scaled["hand_strength"]) == (60, 40)

    # Without a measured weight, it is estimated again: 22 x 2 squared = 88.
    body = build_body(scale_measurements(ALL_MEASURED, 200))
    assert (body.weight, body.hand_strength) == pytest.approx((88, 44))


def test_missing_measurements_stay_missing():
    scaled = scale_measurements({**ONLY_HEIGHT, "arm_span": 110}, 150)

    assert scaled == {**ONLY_HEIGHT, "height": 150, "arm_span": pytest.approx(165)}


def test_own_height_changes_nothing():
    own = {**ALL_MEASURED, "height": 160.7, "arm_span": 165.3}

    assert scale_measurements(own, 160.7) == own  # exactly, not approximately


def test_only_heights_from_140_to_200_are_allowed():
    for height in (140, 200):
        assert scale_measurements(ALL_MEASURED, height)["height"] == pytest.approx(height)
    for height in (139.9, 200.1):
        with pytest.raises(ValueError):
            scale_measurements(ALL_MEASURED, height)


def test_scaling_does_not_change_climber_json(tmp_path):
    path = tmp_path / "climber.json"
    path.write_text(json.dumps(ALL_MEASURED), encoding="utf-8")
    before = path.read_bytes()

    build_body(scale_measurements(load_climber_measurements(tmp_path), 200))

    assert path.read_bytes() == before
    assert [file.name for file in tmp_path.iterdir()] == ["climber.json"]
