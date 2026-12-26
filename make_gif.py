"""Save a climb of the chosen network climber as a GIF, without a window.

python make_gif.py --seed 20000

With --weight and --strength, both in kg, another climber makes the climb. With
--round 0 it is the climber of that round of practice, instead of the chosen round.
"""

import argparse
from pathlib import Path

import pygame
from PIL import Image

from body_options import read_options
from drawing import window_size
from final_comparison import PROJECT_FOLDER
from pictures import WallPicture
from playback import DROP_TIME, HANG_TIME, LAND_TIME, REST_TIME, SLIDE_TIME
from replay_network import add_round_option, draw_replay, load_replay

FRAMES_PER_SECOND = 20
END_TIME = 1  # seconds of standing still at the end
COLORS = 256  # the most a GIF can have
SAMPLE_EVERY = 10  # look at every 10th frame to choose the colors
MAX_MEGABYTES = 3


def climb_seconds(playback):
    """How long the replay takes until nothing changes anymore."""
    good_moves = len(playback.states) - 1
    seconds = REST_TIME + good_moves * (SLIDE_TIME + REST_TIME)
    if good_moves < len(playback.attempt.moves):  # the last move is a fall
        seconds += SLIDE_TIME + HANG_TIME + DROP_TIME + LAND_TIME
    return seconds


def draw_frame(replay, wall_picture, number):
    """Draw one frame of the replay window, and turn it into a Pillow image."""
    replay.player.time = number / FRAMES_PER_SECOND
    surface = pygame.Surface(window_size(replay.player.run.wall))
    draw_replay(surface, replay, wall_picture)
    return Image.frombytes(
        "RGB", surface.get_size(), pygame.image.tobytes(surface, "RGB")
    )


def choose_colors(images):
    """Choose the colors that fit all these images best.

    The images are put below each other, so that all of them count.
    """
    width, height = images[0].size
    strip = Image.new("RGB", (width, height * len(images)))
    for index, image in enumerate(images):
        strip.paste(image, (0, index * height))
    return strip.quantize(COLORS)


def save_gif(replay, path):
    pygame.font.init()  # for the text; the window itself is never opened
    wall_picture = WallPicture(replay.player.run.wall)
    seconds = climb_seconds(replay.player.playback) + END_TIME
    numbers = range(round(seconds * FRAMES_PER_SECOND))

    samples = [
        draw_frame(replay, wall_picture, number) for number in numbers[::SAMPLE_EVERY]
    ]
    colors = choose_colors(samples)
    # Every frame uses the same colors, or the wall would flicker. Without
    # dithering, flat areas stay flat, which also makes the file smaller.
    frames = [
        draw_frame(replay, wall_picture, number).quantize(
            palette=colors, dither=Image.Dither.NONE
        )
        for number in numbers
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // FRAMES_PER_SECOND,  # milliseconds per frame
        loop=0,  # 0 means repeat forever
    )


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Save a network climb as a GIF.")
    parser.add_argument("--seed", type=int, required=True, help="for example 20000")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_FOLDER / "docs" / "climb.gif"
    )
    add_round_option(parser)
    options, measurements = read_options(parser, arguments)

    save_gif(load_replay(options.seed, measurements, options.round), options.output)
    megabytes = options.output.stat().st_size / 1_000_000
    print(f"Saved {options.output} ({megabytes:.1f} MB)")
    if megabytes > MAX_MEGABYTES:
        print(f"Warning: that is more than {MAX_MEGABYTES} MB.")


if __name__ == "__main__":
    main()
