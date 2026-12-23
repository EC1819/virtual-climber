"""Show the wall with the climber on the start holds."""

from pathlib import Path

from body import build_body, load_measurements, standing_reach_difference
from drawing import show
from pose import build_pose
from wall import load_wall

PROJECT_FOLDER = Path(__file__).parent
START_HIP_CENTER = (100, 70)


def main():
    measurements = load_measurements(PROJECT_FOLDER / "climber.json")
    body = build_body(measurements)
    wall = load_wall(PROJECT_FOLDER / "walls" / "wall_1.json")

    difference = standing_reach_difference(measurements, body)
    if difference is not None:
        print(f"Measured standing reach minus model reach: {difference:+.1f} cm")

    targets = {limb: wall.holds[hold_id] for limb, hold_id in wall.start.items()}
    pose = build_pose(body, START_HIP_CENTER, targets)
    for name, limb in pose.limbs.items():
        if not limb.reached:
            print(f"Warning: {name} cannot reach hold {wall.start[name]}")

    show(wall, body, pose)


if __name__ == "__main__":
    main()
