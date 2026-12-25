"""Turn a person's measurements into the climber's body. Lengths in cm, weights in kg."""

import json
from dataclasses import dataclass

# The heights (in cm) that a climber can be scaled to.
MIN_HEIGHT = 140
MAX_HEIGHT = 200

# These measurements are in kg, so they don't grow with the height.
NOT_LENGTHS = ("weight", "hand_strength")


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
    weight: float  # kg
    hand_strength: float  # kg; the most that one hand can hold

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


def scale_measurements(measurements, new_height):
    """The measurements of someone with the same proportions, but another height.

    Returns a new dictionary, so the given one does not change. Missing (null)
    measurements stay None, and build_body then estimates them from the new height.
    Weight and hand strength are not lengths, so they stay the same.
    """
    if not MIN_HEIGHT <= new_height <= MAX_HEIGHT:
        raise ValueError(
            f"The height must be from {MIN_HEIGHT} to {MAX_HEIGHT} cm, not {new_height}"
        )
    ratio = new_height / measurements["height"]
    return {
        name: value if value is None or name in NOT_LENGTHS else value * ratio
        for name, value in measurements.items()
    }


def lengths_only(measurements):
    """The measurements without weight and hand strength.

    The networks practice with my lengths, but with many weights and strengths. So
    only another length means that they have to practice again.
    """
    return {
        name: value for name, value in measurements.items() if name not in NOT_LENGTHS
    }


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

    weight = measured_or_estimate(measurements, "weight", 22 * (height / 100) ** 2)
    # Half the weight in each hand is just enough to hang from both.
    hand_strength = measured_or_estimate(measurements, "hand_strength", weight / 2)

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
        weight=weight,
        hand_strength=hand_strength,
    )


def standing_reach_difference(measurements, body):
    """Measured standing reach minus the model's reach, or None if not measured."""
    measured = measurements.get("standing_reach")
    if measured is None:
        return None
    return measured - (body.shoulder_height + body.arm_length)
