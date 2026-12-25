"""Draw the wall, its holds and the climber.

Everything is drawn BIG times too large and then shrunk, for smooth edges.
"""

import math
import random

import pygame

from colors import (
    BACKGROUND,
    BOLT_HOLE_COLOR,
    FINISH_COLOR,
    FINISH_RING_COLOR,
    HAIR_COLOR,
    HOLD_BOLT_COLOR,
    HOLD_COLORS,
    MAT_COLOR,
    MAT_EDGE_COLOR,
    NUMBER_COLOR,
    OUTLINE_COLOR,
    PANEL_LINE_COLOR,
    SELECTED_COLOR,
    SHIRT_COLOR,
    SHOE_COLOR,
    SHORTS_COLOR,
    SKIN_COLOR,
    WALL_COLOR,
)

PIXELS_PER_CM = 2
MARGIN = 20  # empty pixels around the wall
BIG = 3  # how many times too large everything is drawn before shrinking
BIG_PIXELS_PER_CM = BIG * PIXELS_PER_CM

# All in cm
PANEL_SIZE = (100, 120)  # width and height of one wall panel
BOLT_HOLE_SPACING = 20
FINISH_RING_RADIUS = 8
SHADOW_SHIFT = (1.2, -1.6)  # to the right and down

SHADOW_DARKNESS = 90  # from 0 (invisible) to 255 (black)

# The climber's sizes, as a fraction of the height. The widths are radii, so
# half of how thick that part looks.
SHOULDER_RADIUS = 0.031
ELBOW_RADIUS = 0.024
WRIST_RADIUS = 0.015
HAND_RADIUS = 0.021
HIP_RADIUS = 0.046
KNEE_RADIUS = 0.032
ANKLE_RADIUS = 0.018
HEAD_RADIUS = 0.065
CLOTHES_EXTRA = 0.004  # how much wider clothes are than the skin under them
OUTLINE_WIDTH = 0.005
SELECTED_OUTLINE_WIDTH = 0.008
CLOTHES_LENGTH = 0.55  # how much of the upper arm or thigh is covered
BOX_ROOM = 0.07  # more than any part sticks out from its joint


def picture_size(wall):
    """The pixels for the wall and its margins, without the text panel."""
    return (
        round(wall.width * PIXELS_PER_CM) + 2 * MARGIN,
        round(wall.height * PIXELS_PER_CM) + 2 * MARGIN,
    )


def to_big(point, wall):
    """Turn cm into pixels of the big picture. Screens count y down from the
    top, so y is flipped."""
    x, y = point
    return (
        BIG * MARGIN + x * BIG_PIXELS_PER_CM,
        BIG * MARGIN + (wall.height - y) * BIG_PIXELS_PER_CM,
    )


def to_screen(point, wall):
    """Turn cm into pixels of the window."""
    x, y = to_big(point, wall)
    return round(x / BIG), round(y / BIG)


def to_wall(pixel, wall):
    """The opposite of to_screen: turn a clicked pixel into cm."""
    pixel_x, pixel_y = pixel
    return (
        (pixel_x - MARGIN) / PIXELS_PER_CM,
        wall.height - (pixel_y - MARGIN) / PIXELS_PER_CM,
    )


class WallPicture:
    """The wall and its holds, drawn once and reused for every frame."""

    def __init__(self, wall):
        self.show_numbers = True
        self._picture = make_wall_picture(wall)
        self._numbers = make_numbers_picture(wall)

    def handle_key(self, key):
        if key == pygame.K_n:
            self.show_numbers = not self.show_numbers

    def draw(self, surface):
        surface.fill(BACKGROUND)
        surface.blit(self._picture, (0, 0))
        if self.show_numbers:
            surface.blit(self._numbers, (0, 0))


def make_wall_picture(wall):
    width, height = picture_size(wall)
    big = pygame.Surface((width * BIG, height * BIG))
    draw_panels(big, wall)
    draw_shadows(big, wall)
    finish_holds = set(wall.finish.values())
    for hold_id, position in wall.holds.items():
        draw_hold(big, wall, hold_id, position, hold_id in finish_holds)
    return pygame.transform.smoothscale(big, (width, height))


def draw_panels(big, wall):
    """Draw the empty wall: panels, bolt holes and the mat."""
    big.fill(BACKGROUND)
    left, top = to_big((0, wall.height), wall)
    right, floor = to_big((wall.width, 0), wall)
    pygame.draw.rect(big, WALL_COLOR, (left, top, right - left, floor - top))

    panel_width, panel_height = PANEL_SIZE
    thick = 2 * BIG
    for x in range(panel_width, math.ceil(wall.width), panel_width):
        line_x, _ = to_big((x, 0), wall)
        pygame.draw.line(big, PANEL_LINE_COLOR, (line_x, top), (line_x, floor), thick)
    for y in range(panel_height, math.ceil(wall.height), panel_height):
        _, line_y = to_big((0, y), wall)
        pygame.draw.line(big, PANEL_LINE_COLOR, (left, line_y), (right, line_y), thick)

    # Start half a step in, so no bolt hole is on the edge between two panels.
    half = BOLT_HOLE_SPACING // 2
    for x in range(half, math.ceil(wall.width), BOLT_HOLE_SPACING):
        for y in range(half, math.ceil(wall.height), BOLT_HOLE_SPACING):
            pygame.draw.circle(big, BOLT_HOLE_COLOR, to_big((x, y), wall), 2 * BIG)

    # The mat fills everything below the floor line, y = 0.
    pygame.draw.rect(big, MAT_COLOR, (0, floor, big.get_width(), big.get_height()))
    pygame.draw.rect(big, MAT_EDGE_COLOR, (0, floor, big.get_width(), 4 * BIG))


def hold_shape(hold_id):
    """The outline of a hold, as points in cm around its center.

    The hold's number is the seed, so a hold has the same shape every time.
    """
    rng = random.Random(hold_id)
    half_width = rng.uniform(6.5, 7.8)
    half_height = rng.uniform(5, 6.5)
    corners = 8
    points = []
    for corner in range(corners):
        angle = 2 * math.pi * corner / corners
        push = rng.uniform(0.72, 1)  # how far this corner is pushed inward
        points.append(
            (push * half_width * math.cos(angle), push * half_height * math.sin(angle))
        )
    return round_corners(points, times=3)


def round_corners(points, times):
    """Cut every corner off, a few times. Each time the shape gets rounder."""
    for _ in range(times):
        cut = []
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
            # Replace each side by its middle half, which leaves out the corners.
            cut.append((0.75 * x1 + 0.25 * x2, 0.75 * y1 + 0.25 * y2))
            cut.append((0.25 * x1 + 0.75 * x2, 0.25 * y1 + 0.75 * y2))
        points = cut
    return points


def hold_color(hold_id, is_finish):
    return FINISH_COLOR if is_finish else HOLD_COLORS[hold_id % len(HOLD_COLORS)]


def place_shape(shape, center, wall, size=1, shift=(0, 0)):
    """Move a shape to its place on the big picture, made smaller by size."""
    return [
        to_big((center[0] + size * x + shift[0], center[1] + size * y + shift[1]), wall)
        for x, y in shape
    ]


def draw_shadows(big, wall):
    """Draw a black copy of every hold on a see-through layer, and blur it."""
    layer = pygame.Surface(big.get_size(), pygame.SRCALPHA)
    for hold_id, position in wall.holds.items():
        points = place_shape(hold_shape(hold_id), position, wall, shift=SHADOW_SHIFT)
        pygame.draw.polygon(layer, (0, 0, 0, SHADOW_DARKNESS), points)
    big.blit(pygame.transform.gaussian_blur(layer, 2 * BIG), (0, 0))


def draw_hold(big, wall, hold_id, position, is_finish):
    """Draw a hold as three layers: a dark edge, its color and a light top."""
    shape = hold_shape(hold_id)
    color = pygame.Color(hold_color(hold_id, is_finish))
    dark = color.lerp("black", 0.35)  # 35% of the way to black
    light = color.lerp("white", 0.25)

    pygame.draw.polygon(big, dark, place_shape(shape, position, wall))
    pygame.draw.polygon(
        big, color, place_shape(shape, position, wall, size=0.84, shift=(0, 0.7))
    )
    pygame.draw.polygon(
        big, light, place_shape(shape, position, wall, size=0.5, shift=(-0.6, 1.6))
    )
    center = to_big(position, wall)
    pygame.draw.circle(big, HOLD_BOLT_COLOR, center, 0.9 * BIG_PIXELS_PER_CM)
    if is_finish:
        radius = FINISH_RING_RADIUS * BIG_PIXELS_PER_CM
        pygame.draw.circle(big, FINISH_RING_COLOR, center, radius, 2 * BIG)


def make_numbers_picture(wall):
    """The hold numbers on a see-through picture, so they can be left out."""
    picture = pygame.Surface(picture_size(wall), pygame.SRCALPHA)
    font = pygame.font.Font(None, 17)
    for hold_id, position in wall.holds.items():
        number = font.render(str(hold_id), True, NUMBER_COLOR)
        x, y = to_screen(position, wall)
        picture.blit(number, number.get_rect(midleft=(x + 13, y - 12)))
    return picture


def draw_climber(surface, wall, body, pose, selected):
    """Draw the climber from behind. selected is a limb name, or None."""
    box = climber_box(wall, body, pose)
    big = pygame.Surface((box.width * BIG, box.height * BIG), pygame.SRCALPHA)
    painter = ClimberPainter(big, box, wall, body)

    # Later parts cover earlier ones. The selected limb is last, so it is
    # never hidden.
    others = [name for name in pose.limbs if name != selected]
    for name in others:
        if name.endswith("foot"):
            painter.draw_leg(name, pose.limbs[name], OUTLINE_COLOR)
    painter.draw_torso(pose)
    painter.draw_head(pose)
    for name in others:
        if name.endswith("hand"):
            painter.draw_arm(pose.limbs[name], OUTLINE_COLOR)

    if selected is not None:
        painter.outline_width = SELECTED_OUTLINE_WIDTH * body.height
        if selected.endswith("foot"):
            painter.draw_leg(selected, pose.limbs[selected], SELECTED_COLOR)
        else:
            painter.draw_arm(pose.limbs[selected], SELECTED_COLOR)

    small = pygame.transform.smoothscale(big, box.size)
    # Shrinking mixed the edge pixels with the empty (black) ones around them.
    # "Premultiplied" tells pygame so, or the edges would get too dark.
    surface.blit(small, box, special_flags=pygame.BLEND_PREMULTIPLIED)


def climber_box(wall, body, pose):
    """The part of the window the climber is in, with some room around it.

    Drawing only this part is much faster than drawing the whole wall's size.
    """
    x, shoulder_y = pose.shoulder_center
    points = [(x, shoulder_y + body.height - body.shoulder_height)]  # top of the head
    for limb in pose.limbs.values():
        points += [limb.root, limb.joint, limb.end]
    pixels = [to_screen(point, wall) for point in points]
    left, right = min(x for x, _ in pixels), max(x for x, _ in pixels)
    top, bottom = min(y for _, y in pixels), max(y for _, y in pixels)
    room = math.ceil(BOX_ROOM * body.height * PIXELS_PER_CM)
    return pygame.Rect(
        left - room, top - room, right - left + 2 * room, bottom - top + 2 * room
    )


def tangent_corners(start, start_radius, end, end_radius):
    """The four corners of the shape that fills the gap between two circles.

    Its long sides touch both circles without cutting into them, like a belt
    around two wheels. Returns None if one circle is inside the other.
    """
    dx, dy = end[0] - start[0], end[1] - start[1]
    distance = math.hypot(dx, dy)
    if distance <= abs(start_radius - end_radius):
        return None

    direction = math.atan2(dy, dx)
    # A belt around equal wheels touches them at 90 degrees from the direction.
    # If the end is thinner, both sides lean toward it, so the angle is smaller.
    lean = math.acos((start_radius - end_radius) / distance)

    def on_circle(center, radius, angle):
        return (
            center[0] + radius * math.cos(angle),
            center[1] + radius * math.sin(angle),
        )

    return [
        on_circle(start, start_radius, direction + lean),
        on_circle(end, end_radius, direction + lean),
        on_circle(end, end_radius, direction - lean),
        on_circle(start, start_radius, direction - lean),
    ]


def part_way(start, end, fraction):
    """The point at this fraction of the way from start to end."""
    return (
        start[0] + fraction * (end[0] - start[0]),
        start[1] + fraction * (end[1] - start[1]),
    )


def darker(color):
    return pygame.Color(color).lerp("black", 0.18)


class ClimberPainter:
    """Draws body parts on the big picture. All positions and sizes are in cm.

    A piece is (start, start radius, end, end radius): two circles and the
    space between them.
    """

    def __init__(self, big, box, wall, body):
        self.big = big
        self.box = box  # the part of the window that big shows
        self.wall = wall
        self.body = body
        self.outline_width = OUTLINE_WIDTH * body.height

    def place(self, point):
        """Turn cm into pixels of the big picture, which starts at the box."""
        x, y = to_big(point, self.wall)
        return x - BIG * self.box.left, y - BIG * self.box.top

    def fill_circle(self, color, center, radius):
        radius *= BIG_PIXELS_PER_CM
        pygame.draw.circle(self.big, color, self.place(center), radius)

    def fill_polygon(self, color, points):
        points = [self.place(point) for point in points]
        pygame.draw.polygon(self.big, color, points)

    def fill_piece(self, color, piece, extra=0):
        """Fill a piece, made wider on every side by extra."""
        start, start_radius, end, end_radius = piece
        start_radius += extra
        end_radius += extra
        self.fill_circle(color, start, start_radius)
        self.fill_circle(color, end, end_radius)
        corners = tangent_corners(start, start_radius, end, end_radius)
        if corners is not None:
            self.fill_polygon(color, corners)

    def draw_pieces(self, color, outline, *pieces):
        """Draw pieces as one part: first all outlines, then all insides.

        That way there is no line where two pieces meet, as in an elbow.
        """
        for piece in pieces:
            self.fill_piece(outline, piece, extra=self.outline_width)
        for piece in pieces:
            self.fill_piece(color, piece)

    def draw_limb(self, limb, radii, clothes_color, outline):
        """Draw a bare limb, and a sleeve or trouser leg over its first part."""
        root_radius, joint_radius, end_radius = (
            radius * self.body.height for radius in radii
        )
        self.draw_pieces(
            SKIN_COLOR,
            outline,
            (limb.root, root_radius, limb.joint, joint_radius),
            (limb.joint, joint_radius, limb.end, end_radius),
        )
        extra = CLOTHES_EXTRA * self.body.height
        hem = part_way(limb.root, limb.joint, CLOTHES_LENGTH)
        hem_radius = root_radius + CLOTHES_LENGTH * (joint_radius - root_radius)
        self.draw_pieces(
            clothes_color,
            outline,
            (limb.root, root_radius + extra, hem, hem_radius + extra),
        )

    def draw_arm(self, limb, outline):
        radii = (SHOULDER_RADIUS, ELBOW_RADIUS, WRIST_RADIUS)
        self.draw_limb(limb, radii, darker(SHIRT_COLOR), outline)
        radius = HAND_RADIUS * self.body.height
        self.draw_pieces(
            darker(SKIN_COLOR), outline, (limb.end, radius, limb.end, radius)
        )

    def draw_leg(self, name, limb, outline):
        radii = (HIP_RADIUS, KNEE_RADIUS, ANKLE_RADIUS)
        self.draw_limb(limb, radii, darker(SHORTS_COLOR), outline)
        # The shoe goes over the hold, with its toes pointing outward.
        height = self.body.height
        outward = -height if name.startswith("left") else height
        x, y = limb.end
        heel = (x - 0.012 * outward, y + 0.004 * height)
        toes = (x + 0.028 * outward, y - 0.005 * height)
        self.draw_pieces(
            SHOE_COLOR, outline, (heel, 0.021 * height, toes, 0.016 * height)
        )

    def draw_torso(self, pose):
        height = self.body.height
        x, hip_y = pose.hip_center
        _, shoulder_y = pose.shoulder_center

        half_hips = self.body.hip_width / 2
        radius = 0.036 * height
        left, right = (x - half_hips, hip_y), (x + half_hips, hip_y)
        self.draw_pieces(SHORTS_COLOR, OUTLINE_COLOR, (left, radius, right, radius))

        half_shoulders = self.body.shoulder_width / 2
        top = shoulder_y + SHOULDER_RADIUS * height
        hem = hip_y + 0.008 * height
        shirt = [
            (x - half_shoulders, top),
            (x + half_shoulders, top),
            (x + 0.086 * height, hem),
            (x - 0.086 * height, hem),
        ]
        # The outline is a thin piece along every side, half hidden by the shirt.
        for start, end in zip(shirt, shirt[1:] + shirt[:1]):
            width = self.outline_width
            self.fill_piece(OUTLINE_COLOR, (start, width, end, width))
        self.fill_polygon(SHIRT_COLOR, shirt)
        # A thin fold down the middle of the back.
        width = 0.002 * height
        fold = ((x, shoulder_y), width, (x, hem + 0.02 * height), width)
        self.fill_piece(darker(SHIRT_COLOR), fold)

    def draw_head(self, pose):
        """The head is only for looks. Its top is at the climber's full height."""
        height = self.body.height
        x, shoulder_y = pose.shoulder_center
        radius = HEAD_RADIUS * height
        head = (x, shoulder_y + height - self.body.shoulder_height - radius)

        neck = 0.024 * height
        self.draw_pieces(
            SKIN_COLOR, OUTLINE_COLOR, ((x, shoulder_y), neck, head, neck)
        )
        ear = 0.014 * height
        for side in (-1, 1):
            center = (x + side * radius, head[1] - 0.005 * height)
            self.draw_pieces(SKIN_COLOR, OUTLINE_COLOR, (center, ear, center, ear))
        self.draw_pieces(HAIR_COLOR, OUTLINE_COLOR, (head, radius, head, radius))
