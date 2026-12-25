"""The options --weight and --strength, for every script that has them."""

import argparse
import math
from pathlib import Path

from body import load_climber_measurements

PROJECT_FOLDER = Path(__file__).parent


def kilograms(text):
    """Read a weight from the command line. argparse shows the error."""
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if not (number > 0 and math.isfinite(number)):
        raise argparse.ArgumentTypeError(f"{text!r} is not a number above 0")
    return number


def read_options(parser, arguments=None):
    """Add --weight and --strength to a script's own options, and read them all.

    Returns the options and my measurements, with the given values instead of mine.
    """
    parser.add_argument("--weight", type=kilograms, help="in kg, only for this run")
    parser.add_argument(
        "--strength",
        type=kilograms,
        help="the most that one hand can hold in kg, only for this run",
    )
    options = parser.parse_args(arguments)

    measurements = load_climber_measurements(PROJECT_FOLDER)
    # This only changes the copy in memory, never the file.
    if options.weight is not None:
        measurements["weight"] = options.weight
    if options.strength is not None:
        measurements["hand_strength"] = options.strength
    return options, measurements
