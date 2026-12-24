"""Turn a person's measurements into the body lengths of the climber (in cm)."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Body:
    height: float
    shoulder_width: float  # distance between the shoulder joints
    hip_width: float  # distance between the hip joints
    shoulder_height: float
    torso: float
    upper_arm: float
    forearm: float  # includes the hand
    thigh: float
    lower_leg: float  # includes the foot

    @property
    def arm_length(self):
        return self.upper_arm + self.forearm

    @property
    def leg_length(self):
        return self.thigh + self.lower_leg


def load_climber_measurements(folder):
    """Load climber.json from the folder, or the example if it does not exist.

    climber.json holds real measurements and is not in Git. So this prints which
    file was used, but never what is in it.
    """
    path = folder / "climber.json"
    if not path.exists():
        path = folder / "climber.example.json"
    print(f"Using the measurements in {path.name}")
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def measured_or_estimate(measurements, name, estimate):
    """Use the measured value, or the estimate if it is missing or null."""
    value = measurements.get(name)
    return estimate if value is None else value


def build_body(measurements):
    height = measurements["height"]
    arm_span = measured_or_estimate(measurements, "arm_span", height)
    hip_height = measured_or_estimate(measurements, "hip_height", 0.53 * height)
    shoulder_height = measured_or_estimate(
        measurements, "shoulder_height", 0.818 * height
    )

    shoulder_width = 0.20 * height
    arm_length = (arm_span - shoulder_width) / 2
    leg_length = hip_height

    return Body(
        height=height,
        shoulder_width=shoulder_width,
        hip_width=0.10 * height,
        shoulder_height=shoulder_height,
        torso=shoulder_height - hip_height,
        upper_arm=0.42 * arm_length,
        forearm=0.58 * arm_length,
        thigh=0.46 * leg_length,
        lower_leg=0.54 * leg_length,
    )


def standing_reach_difference(measurements, body):
    """Measured standing reach minus the model's reach, or None if not measured."""
    measured = measurements.get("standing_reach")
    if measured is None:
        return None
    return measured - (body.shoulder_height + body.arm_length)
