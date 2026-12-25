"""Draw the climber, seen from behind.

Like the wall, it is drawn BIG times too large and then shrunk, for smooth edges.

First Figure works out the shapes of all body parts, in cm. Then a Painter draws
them from the wall toward us, so that nearer parts cover the ones behind them.
"""

import math
from dataclasses import dataclass, replace

import pygame

from colors import (
    BAG_COLOR,
    BELT_COLOR,
    HAIR_COLOR,
    HIDDEN_LINE_COLOR,
    OUTLINE_COLOR,
    RUBBER_COLOR,
    SELECTED_COLOR,
    SHIRT_COLOR,
    SHOE_COLOR,
    SHORTS_COLOR,
    SKIN_COLOR,
)
from pictures import BIG, BIG_PIXELS_PER_CM, PIXELS_PER_CM, to_big, to_screen

HANDS = ("left_hand", "right_hand")
FEET = ("left_foot", "right_foot")

# Sizes are a fraction of the climber's height, and widths are radii, so half of
# how thick a part looks.

# Arm. The wrist is this far before the hold.
SHOULDER_RADIUS = 0.031
UPPER_ARM_RADIUS = 0.0275  # 45% down the upper arm
ELBOW_RADIUS = 0.0215
FOREARM_RADIUS = 0.024  # 25% down the forearm
WRIST_RADIUS = 0.014
WRIST_BEFORE_HOLD = 0.054

# Hand
PALM_RADIUS = 0.018
PALM_BEFORE_HOLD = 0.022  # where the palm ends and the fingers start
FINGER_PLACES = (-1.5, -0.5, 0.5, 1.5)  # sideways, counted in finger spaces
FINGER_SPACE = 0.0066
FINGER_RADII = (0.0066, 0.0054)  # knuckle and tip
FINGER_PAST_HOLD = 0.018
OUTER_FINGER_SHORTER = 0.004
FINGER_LINE_WIDTH = 0.0012
THUMB_RADII = (0.0085, 0.0068)
THUMB_SIDEWAYS = 0.025
THUMB_BEFORE_HOLD = (0.042, 0.012)  # where it starts and ends

# Leg. The ankle is above the hold, and back from the toes.
HIP_RADIUS = 0.045
KNEE_RADIUS = 0.029
CALF_RADIUS = 0.0315  # 28% down the lower leg
LOW_CALF_RADIUS = 0.021  # 72% down the lower leg
ANKLE_RADIUS = 0.0165
ANKLE_ABOVE_HOLD = 0.030
ANKLE_BACK = 0.030

# Shoe
SHOE_ANKLE_RADIUS = 0.0185
HEEL_RADIUS = 0.0175
HEEL_BELOW_ANKLE = 0.026
HEEL_BACK = 0.014
BALL_RADIUS = 0.0165
BALL_PAST_HOLD = 0.004
TIP_RADIUS = 0.0105
TIP_PAST_HOLD = 0.020
SHOE_TOP_HIGHER = 0.0055  # the colored part, on top of the dark rubber
SHOE_TOP_THINNER = 0.003
TOES_DOWN = 0.45  # how much the toes point down, compared with outward
TOES_TURN = 2.5  # higher: the toes turn sooner when the leg crosses over

# Clothes. A sleeve is (part of the bone it covers, first radius, last radius).
SLEEVE = (0.60, 0.0345, 0.0325)
SHORTS_LEG = (0.62, 0.0485, 0.0415)
HEM_CURVE = 0.006

# The right half of the shirt and the shorts, as (measured from, sideways, up).
# A number means that part of the way from the shoulders to the hips.
SHIRT_POINTS = (
    ("shoulders", 0, 0.044),
    ("shoulders", 0.030, 0.052),
    ("shoulder", -0.032, 0.035),
    ("shoulder", 0.012, 0.027),
    ("shoulder", 0.023, -0.012),
    ("shoulder", 0.001, -0.062),
    (0.60, 0.079, 0),
    (0.86, 0.079, 0),
    ("hips", 0.086, 0.010),
    ("hips", 0, 0.002),
)
SHORTS_POINTS = (
    ("hips", 0, 0.050),
    ("hips", 0.072, 0.050),
    ("hips", 0.080, 0.012),
    ("hips", 0.055, -0.030),
    ("hips", 0, -0.048),
)

# Folds in the shirt, as (sideways, up) from the middle of the shoulders
SHOULDER_BLADE = ((0.045, -0.015), (0.049, -0.035), (0.040, -0.055))
SPINE_BELOW_SHOULDERS = 0.020
SPINE_ABOVE_HIPS = 0.050
FOLD_WIDTH = 0.002

# Belt and chalk bag, from the middle of the hips
BELT_UP = 0.020
BELT_HALF_LENGTH = 0.079
BELT_WIDTH = 0.007
BAG_SIDEWAYS = 0.014  # just right of the middle
BAG_RADIUS = 0.012
BAG_LENGTH = 0.018

# Neck and head. Ovals are (half width, half height).
NECK_RADII = (0.031, 0.026)
HEAD_BELOW_TOP = 0.068
FACE_SIZE = (0.046, 0.058)
HAIR_SIZE = (0.050, 0.061)
HAIR_UP = 0.012
EAR_SIZE = (0.0095, 0.015)
EAR_SIDEWAYS = 0.0475
SHINE_SIZE = (0.011, 0.012)  # the light spot on the hair
SHINE_PLACE = (-0.016, 0.034)
MOST_LEAN = 0.2  # how far the head leans, in radians (about 11 degrees)
MOST_FACE = 0.012  # how far the face shows on the side it looks to

# Lines
OUTLINE_WIDTH = 0.0048
SELECTED_LINE_WIDTH = 0.008
HIDDEN_LINE_WIDTH = 0.004

# Light from the top left: a lighter copy on top of every part
LIGHT_SHIFT = 0.0035  # to the left and up
LIGHT_THICKNESS = 0.80
LIGHT_SIZE = 0.91  # for smooth shapes, such as the shirt
LIGHT_HEM = 0.004  # how much earlier the light part of a sleeve ends
SHADE = 0.17  # how much darker the part under it is
FOLD_SHADE = 0.13
FINGER_LINE_SHADE = 0.30

# The shadow on the wall, in pixels of the window
SHADOW_MOVE = (7, 9)  # to the right and down
SHADOW_DARKNESS = 70  # from 0 (invisible) to 255 (black)
SHADOW_BLUR = 5  # how many times it is shrunk and enlarged again

# More than anything sticks out from these points, with the yellow line around it.
# Room costs time, so there is only a lot of it where a shoe or whole hand is.
BODY_ROOM = 0.06  # shoulders, hips and the top of the head
JOINT_ROOM = 0.05  # elbows, knees, and hands at the end of their arm
END_ROOM = 0.09  # feet, and a hand that is drawn without its arm


def move(point, direction, distance):
    return (point[0] + distance * direction[0], point[1] + distance * direction[1])


def part_way(start, end, fraction):
    """The point at this fraction of the way from start to end."""
    return (
        start[0] + fraction * (end[0] - start[0]),
        start[1] + fraction * (end[1] - start[1]),
    )


def direction_to(start, end, otherwise):
    """An arrow of length 1 from start to end, or `otherwise` if they are equal."""
    distance = math.dist(start, end)
    if distance < 1e-9:
        return otherwise
    return ((end[0] - start[0]) / distance, (end[1] - start[1]) / distance)


def limit(number, most):
    """Keep a number between -most and most."""
    return max(-most, min(most, number))


def darker(color, amount=SHADE):
    return pygame.Color(color).lerp("black", amount)


def spline_weights(steps):
    """How much each of four points counts, for every step between the middle two.

    These four formulas are the Catmull-Rom spline. t goes from 0 to 1.
    """
    return [
        (
            (-t + 2 * t**2 - t**3) / 2,
            (2 - 5 * t**2 + 3 * t**3) / 2,
            (t + 4 * t**2 - 3 * t**3) / 2,
            (-(t**2) + t**3) / 2,
        )
        for t in (step / steps for step in range(steps))
    ]


SPLINE_STEPS = 6  # points on the line for every point in the table
SPLINE_WEIGHTS = spline_weights(SPLINE_STEPS)


def smooth_line(points):
    """A closed Catmull-Rom spline: a smooth line that goes through every point.

    Between two points it follows a curve that also depends on the point before
    and the point after them. So each piece leaves in the direction in which the
    last one arrived, and there are no corners.
    """
    line = []
    for index in range(len(points)):
        x0, y0 = points[index - 1]
        x1, y1 = points[index]  # this piece goes from here
        x2, y2 = points[(index + 1) % len(points)]  # to here
        x3, y3 = points[(index + 2) % len(points)]
        for a, b, c, d in SPLINE_WEIGHTS:
            x = a * x0 + b * x1 + c * x2 + d * x3
            y = a * y0 + b * y1 + c * y2 + d * y3
            line.append((x, y))
    return line


def tangent_corners(start, start_radius, end, end_radius):
    """The four corners of the shape that fills the gap between two circles.

    Its long sides touch both circles without cutting into them, like a belt
    around two wheels. Returns None if one circle is inside the other.
    """
    distance = math.dist(start, end)
    if distance <= abs(start_radius - end_radius):
        return None

    # From a circle's center to where the belt touches it is an arrow of length
    # 1, times the radius. For equal wheels it points straight sideways. If the
    # end is thinner, both sides lean, and the arrow points a bit forward too.
    x, y = (end[0] - start[0]) / distance, (end[1] - start[1]) / distance
    forward = (start_radius - end_radius) / distance
    sideways = math.sqrt(1 - forward**2)
    left = (forward * x - sideways * y, forward * y + sideways * x)
    right = (forward * x + sideways * y, forward * y - sideways * x)
    return [
        move(start, left, start_radius),
        move(end, left, end_radius),
        move(end, right, end_radius),
        move(start, right, start_radius),
    ]


# The three kinds of shapes. Everything is in cm. Each kind can make a wider copy
# of itself for a line around it, and a smaller, moved copy for the light on it.


@dataclass(frozen=True)
class Chain:
    """Circles in a row, joined to each other: an arm, a finger, a shoe."""

    circles: tuple  # of (center, radius)

    def wider(self, extra):
        return Chain(tuple((center, radius + extra) for center, radius in self.circles))

    def light(self, height):
        shift = LIGHT_SHIFT * height
        return Chain(
            tuple(
                ((x - shift, y + shift), radius * LIGHT_THICKNESS)
                for (x, y), radius in self.circles
            )
        )


@dataclass(frozen=True)
class Sleeve:
    """Round at the start, and cut off with a slightly curved hem at the end."""

    start: tuple
    start_radius: float
    end: tuple
    end_radius: float
    direction: tuple  # from start to end
    curve: float  # how far the middle of the hem sticks out

    def wider(self, extra):
        return replace(
            self,
            start_radius=self.start_radius + extra,
            end=move(self.end, self.direction, extra),
            end_radius=self.end_radius + extra,
        )

    def light(self, height):
        shift = LIGHT_SHIFT * height
        end = move(self.end, self.direction, -LIGHT_HEM * height)
        return replace(
            self,
            start=(self.start[0] - shift, self.start[1] + shift),
            start_radius=self.start_radius * LIGHT_THICKNESS,
            end=(end[0] - shift, end[1] + shift),
            end_radius=self.end_radius * LIGHT_THICKNESS,
        )

    def corners(self):
        sideways = (-self.direction[1], self.direction[0])
        hem = [
            move(
                move(self.end, sideways, place * self.end_radius),
                self.direction,
                self.curve * (1 - place**2),
            )
            for place in (1, 0.6, 0.2, -0.2, -0.6, -1)
        ]
        return [
            move(self.start, sideways, self.start_radius),
            *hem,
            move(self.start, sideways, -self.start_radius),
        ]


@dataclass(frozen=True)
class Smooth:
    """A closed line through many points: the shirt, the shorts, the head."""

    points: tuple
    edge: float = 0  # if not 0, only a line this wide on both sides is drawn

    def wider(self, extra):
        """Only the edge. The inside is always covered by the shape itself."""
        return replace(self, edge=self.edge + extra)

    def light(self, height):
        shift = LIGHT_SHIFT * height
        middle = (
            sum(x for x, _ in self.points) / len(self.points),
            sum(y for _, y in self.points) / len(self.points),
        )
        smaller = [part_way(middle, point, LIGHT_SIZE) for point in self.points]
        return Smooth(tuple((x - shift, y + shift) for x, y in smaller))


class Figure:
    """Works out the shapes of all body parts for one pose, in cm."""

    def __init__(self, body, pose):
        self.body = body
        self.height = body.height
        self.limbs = pose.limbs
        self.shoulders = pose.shoulder_center
        self.hips = pose.hip_center

        def across(left, right):
            return direction_to(pose.limbs[left].root, pose.limbs[right].root, (1, 0))

        self.up = direction_to(self.hips, self.shoulders, (0, 1))
        self.across_shoulders = across(*HANDS)
        self.across_hips = across(*FEET)
        self._place_head()

    def _place_head(self):
        """The climber looks at the point between both hands."""
        height = self.height
        hands_x = sum(self.limbs[name].end[0] for name in HANDS) / 2
        # From -1 (left) to 1 (right). It is 1 at one shoulder width to the side.
        turn = limit((hands_x - self.shoulders[0]) / self.body.shoulder_width, 1)
        lean = MOST_LEAN * turn
        self.head_right = (math.cos(lean), -math.sin(lean))
        self.head_up = (math.sin(lean), math.cos(lean))
        # Standing up straight, its top is at the climber's full height.
        neck = height - self.body.shoulder_height - HEAD_BELOW_TOP * height
        self.head = move(self.shoulders, self.head_up, neck)
        self.face_shift = MOST_FACE * turn

    def chain(self, *circles):
        """Circles with their radius as a fraction of the height."""
        return Chain(
            tuple((center, radius * self.height) for center, radius in circles)
        )

    # Arms

    def hand_direction(self, name):
        limb = self.limbs[name]
        return direction_to(limb.joint, limb.end, (0, 1))

    def before_hold(self, name, distance):
        """A point of the hand, this far before the hold.

        If the forearm points almost at the wall, it looks shorter than the hand
        is. Then the hand is made shorter too, or it would start past the elbow.
        """
        limb = self.limbs[name]
        room = math.dist(limb.joint, limb.end) / (1.5 * WRIST_BEFORE_HOLD * self.height)
        distance *= min(1, room) * self.height
        return move(limb.end, self.hand_direction(name), -distance)

    def arm(self, name):
        limb = self.limbs[name]
        wrist = self.before_hold(name, WRIST_BEFORE_HOLD)
        return self.chain(
            (limb.root, SHOULDER_RADIUS),
            (part_way(limb.root, limb.joint, 0.45), UPPER_ARM_RADIUS),
            (limb.joint, ELBOW_RADIUS),
            (part_way(limb.joint, wrist, 0.25), FOREARM_RADIUS),
            (wrist, WRIST_RADIUS),
        )

    def thumb_side(self, name):
        """At a right angle to the fingers. Both thumbs are on the inner side."""
        x, y = self.hand_direction(name)
        return (y, -x) if name == "left_hand" else (-y, x)

    def hand(self, name):
        """The palm, four fingers and the thumb."""
        height = self.height
        forward, side = self.hand_direction(name), self.thumb_side(name)
        wrist = self.before_hold(name, WRIST_BEFORE_HOLD)
        palm_end = self.before_hold(name, PALM_BEFORE_HOLD)
        parts = [self.chain((wrist, WRIST_RADIUS), (palm_end, PALM_RADIUS))]

        knuckle_radius, tip_radius = FINGER_RADII
        for place in FINGER_PLACES:
            sideways = place * FINGER_SPACE * height
            length = FINGER_PAST_HOLD
            if place in (FINGER_PLACES[0], FINGER_PLACES[-1]):
                length -= OUTER_FINGER_SHORTER
            tip = move(self.limbs[name].end, forward, length * height)
            parts.append(
                self.chain(
                    (move(palm_end, side, sideways), knuckle_radius),
                    (move(tip, side, sideways), tip_radius),
                )
            )

        start, end = (self.before_hold(name, place) for place in THUMB_BEFORE_HOLD)
        end = move(end, side, THUMB_SIDEWAYS * height)
        parts.append(self.chain((start, THUMB_RADII[0]), (end, THUMB_RADII[1])))
        return parts

    def finger_lines(self, name):
        """The start and end of the three lines between the fingers."""
        side = self.thumb_side(name)
        start = self.before_hold(name, PALM_BEFORE_HOLD / 2)
        end = move(
            self.limbs[name].end,
            self.hand_direction(name),
            FINGER_PAST_HOLD * self.height,
        )
        shifts = [place * FINGER_SPACE * self.height for place in (-1, 0, 1)]
        return [(move(start, side, shift), move(end, side, shift)) for shift in shifts]

    # Legs

    def toes(self, name):
        """The direction the toes point in: outward and a little down.

        If the foot is far across to the other side of its hip, they point that
        way. It depends on a distance and not on an angle, because the angle
        changes very fast when the foot passes close to the hip.
        """
        limb = self.limbs[name]
        outward = -1 if name == "left_foot" else 1
        across = outward * (limb.end[0] - limb.root[0]) / self.body.leg_length
        x = outward * limit(1 + TOES_TURN * across, 1)
        return direction_to((0, 0), (x, -TOES_DOWN), (0, -1))

    def ankle(self, name):
        above = move(self.limbs[name].end, (0, 1), ANKLE_ABOVE_HOLD * self.height)
        return move(above, self.toes(name), -ANKLE_BACK * self.height)

    def leg(self, name):
        limb, ankle = self.limbs[name], self.ankle(name)
        return self.chain(
            (limb.root, HIP_RADIUS),
            (limb.joint, KNEE_RADIUS),
            (part_way(limb.joint, ankle, 0.28), CALF_RADIUS),
            (part_way(limb.joint, ankle, 0.72), LOW_CALF_RADIUS),
            (ankle, ANKLE_RADIUS),
        )

    def shoe(self, name):
        """The dark rubber: a triangle from ankle to heel to ball, and the tip."""
        height, toes = self.height, self.toes(name)
        hold, ankle = self.limbs[name].end, self.ankle(name)
        below = move(ankle, (0, -1), HEEL_BELOW_ANKLE * height)
        heel = move(below, toes, -HEEL_BACK * height)
        ball = move(hold, toes, BALL_PAST_HOLD * height)
        tip = move(hold, toes, TIP_PAST_HOLD * height)
        triangle = self.chain(
            (ankle, SHOE_ANKLE_RADIUS),
            (heel, HEEL_RADIUS),
            (ball, BALL_RADIUS),
            (ankle, SHOE_ANKLE_RADIUS),
        )
        return [triangle, self.chain((ball, BALL_RADIUS), (tip, TIP_RADIUS))]

    def shoe_top(self, name):
        """The colored part: the shoe without its tip, a bit higher and thinner."""
        triangle, _ = self.shoe(name)
        up, thinner = SHOE_TOP_HIGHER * self.height, SHOE_TOP_THINNER * self.height
        return Chain(
            tuple(
                ((x, y + up), radius - thinner) for (x, y), radius in triangle.circles
            )
        )

    # Clothes and head

    def sleeve(self, name):
        """The sleeve of an arm, or the leg of the shorts."""
        limb = self.limbs[name]
        part, start_radius, end_radius = SLEEVE if name in HANDS else SHORTS_LEG
        return Sleeve(
            limb.root,
            start_radius * self.height,
            part_way(limb.root, limb.joint, part),
            end_radius * self.height,
            direction_to(limb.root, limb.joint, (0, -1)),
            HEM_CURVE * self.height,
        )

    def clothes(self, table):
        """The smooth line around the shirt or the shorts."""
        left = [self._clothes_point(row, "left_hand", -1) for row in table]
        right = [self._clothes_point(row, "right_hand", 1) for row in table]
        # Down the right side and back up the left. The first and last points
        # are in the middle, so they belong to both halves and count only once.
        return Smooth(tuple(smooth_line(right + left[-2:0:-1])))

    def _clothes_point(self, row, arm, side):
        measured_from, sideways, up = row
        across = self.across_shoulders
        if measured_from == "shoulders":
            start = self.shoulders
        elif measured_from == "shoulder":
            start = self.limbs[arm].root
        elif measured_from == "hips":
            start, across = self.hips, self.across_hips
        else:
            start = part_way(self.shoulders, self.hips, measured_from)
            across = part_way(self.across_shoulders, self.across_hips, measured_from)
        point = move(start, across, side * sideways * self.height)
        return move(point, self.up, up * self.height)

    def folds(self):
        """The lines along the spine and the shoulder blades, as (start, end)."""
        height = self.height
        lines = [
            (
                move(self.shoulders, self.up, -SPINE_BELOW_SHOULDERS * height),
                move(self.hips, self.up, SPINE_ABOVE_HIPS * height),
            )
        ]
        for side in (-1, 1):
            points = [
                move(
                    move(self.shoulders, self.across_shoulders, side * x * height),
                    self.up,
                    y * height,
                )
                for x, y in SHOULDER_BLADE
            ]
            lines += zip(points, points[1:])
        return lines

    def on_belt(self, sideways):
        middle = move(self.hips, self.up, BELT_UP * self.height)
        return move(middle, self.across_hips, sideways * self.height)

    def chalk_bag(self):
        top = self.on_belt(BAG_SIDEWAYS)
        bottom = move(top, self.up, -BAG_LENGTH * self.height)
        return self.chain((top, BAG_RADIUS), (bottom, BAG_RADIUS))

    def neck(self):
        return self.chain((self.shoulders, NECK_RADII[0]), (self.head, NECK_RADII[1]))

    def head_oval(self, size, sideways=0, up=0):
        """An oval on the head, which leans with it."""
        corners = 24
        points = []
        for corner in range(corners):
            angle = 2 * math.pi * corner / corners
            x = (sideways + size[0] * math.cos(angle)) * self.height
            y = (up + size[1] * math.sin(angle)) * self.height
            points.append(move(move(self.head, self.head_right, x), self.head_up, y))
        return Smooth(tuple(points))

    # Whole parts, for the lines around them

    def end_shapes(self, name):
        """The hand or the shoe."""
        return self.hand(name) if name in HANDS else self.shoe(name)

    def limb_shapes(self, name):
        """The whole limb, with its sleeve and its hand or shoe."""
        bare = self.arm(name) if name in HANDS else self.leg(name)
        return [bare, self.sleeve(name), *self.end_shapes(name)]


class DrawingBoard:
    """One big see-through surface that is used again for every picture.

    Making a new one every time was a large part of the time of a frame.
    """

    def __init__(self):
        self._surface = pygame.Surface((0, 0), pygame.SRCALPHA)

    def clean_part(self, size):
        """An empty part of the board. What was drawn on it before is gone."""
        width, height = self._surface.get_size()
        if width < size[0] or height < size[1]:
            size_for_both = (max(width, size[0]), max(height, size[1]))
            self._surface = pygame.Surface(size_for_both, pygame.SRCALPHA)
        part = self._surface.subsurface((0, 0, *size))
        part.fill((0, 0, 0, 0))
        return part


BOARD = DrawingBoard()


class Painter:
    """Draws shapes on a big picture of one part (box) of the window.

    There is one drawing board, so finish one painter before making the next.
    """

    def __init__(self, box, wall, height):
        self.box = box
        self.height = height
        self.big = BOARD.clean_part((box.width * BIG, box.height * BIG))
        # Where the point (0, 0) of the wall is on the big picture.
        x, y = to_big((0, 0), wall)
        self.zero_x = x - BIG * box.left
        self.zero_y = y - BIG * box.top

    def place(self, point):
        """Turn cm into pixels of the big picture."""
        return (
            self.zero_x + point[0] * BIG_PIXELS_PER_CM,
            self.zero_y - point[1] * BIG_PIXELS_PER_CM,
        )

    def fill(self, color, shape):
        if isinstance(shape, Chain):
            self.fill_chain(color, shape)
        elif isinstance(shape, Sleeve):
            center, radius = self.place(shape.start), shape.start_radius
            pygame.draw.circle(self.big, color, center, radius * BIG_PIXELS_PER_CM)
            self.fill_polygon(color, shape.corners())
        elif shape.edge:
            # One call for the whole line is much faster than many small pieces.
            points = [self.place(point) for point in shape.points]
            width = round(2 * shape.edge * BIG_PIXELS_PER_CM)
            pygame.draw.lines(self.big, color, True, points, width)
        else:
            self.fill_polygon(color, shape.points)

    def fill_chain(self, color, chain):
        circles = [
            (self.place(center), radius * BIG_PIXELS_PER_CM)
            for center, radius in chain.circles
        ]
        for center, radius in circles:
            pygame.draw.circle(self.big, color, center, radius)
        for start, end in zip(circles, circles[1:]):
            corners = tangent_corners(*start, *end)
            if corners is not None:
                pygame.draw.polygon(self.big, color, corners)

    def fill_polygon(self, color, points):
        points = [self.place(point) for point in points]
        pygame.draw.polygon(self.big, color, points)

    def draw_outline(self, shapes):
        for shape in shapes:
            self.fill(OUTLINE_COLOR, shape.wider(OUTLINE_WIDTH * self.height))

    def draw_part(self, color, *shapes):
        """Draw shapes as one part: all outlines, then the shade, then the light.

        That way there is no line where two shapes meet, as at a shoulder.
        """
        self.draw_outline(shapes)
        shade = darker(color)
        for shape in shapes:
            self.fill(shade, shape)
        for shape in shapes:
            self.fill(color, shape.light(self.height))

    def draw_line(self, color, start, end, width):
        pixels = max(1, round(width * self.height * BIG_PIXELS_PER_CM))
        pygame.draw.line(self.big, color, self.place(start), self.place(end), pixels)

    def shrink(self):
        """The finished picture in its real size.

        Shrinking mixes the edge pixels with the empty (black) ones around them.
        So draw it with BLEND_PREMULTIPLIED, or the edges get too dark.
        """
        return pygame.transform.smoothscale(self.big, self.box.size)


def box_around(points, wall, height):
    """The part of the window with these points and the room each one needs.

    points is a list of (point, room). Drawing only this part is much faster than
    drawing the whole wall's size.
    """
    boxes = []
    for point, room in points:
        x, y = to_screen(point, wall)
        room = math.ceil(room * height * PIXELS_PER_CM)
        boxes.append(pygame.Rect(x - room, y - room, 2 * room, 2 * room))
    return boxes[0].unionall(boxes[1:])


def limb_points(name, limb):
    """The points of a limb, with the room each one needs."""
    end_room = JOINT_ROOM if name in HANDS else END_ROOM
    return [(limb.root, BODY_ROOM), (limb.joint, JOINT_ROOM), (limb.end, end_room)]


def draw_climber(surface, wall, body, pose, selected, show_hidden=False):
    """Draw the climber from behind.

    selected is the name of the limb that gets a yellow line around it, or None.
    show_hidden draws a faint line around hands and shoes, also where the body
    covers them, so that you can find them and click them.
    """
    figure = Figure(body, pose)
    x, shoulder_y = pose.shoulder_center
    top_of_the_head = (x, shoulder_y + body.height - body.shoulder_height)
    points = [(top_of_the_head, BODY_ROOM), (pose.hip_center, BODY_ROOM)]
    for name, limb in pose.limbs.items():
        points += limb_points(name, limb)
    box = box_around(points, wall, body.height)

    painter = Painter(box, wall, body.height)
    draw_body(painter, figure)
    picture = painter.shrink()
    draw_shadow(surface, picture, box)
    surface.blit(picture, box, special_flags=pygame.BLEND_PREMULTIPLIED)

    if show_hidden:
        for name, limb in pose.limbs.items():
            box = box_around([(limb.end, END_ROOM)], wall, body.height)
            shapes = figure.end_shapes(name)
            line = (HIDDEN_LINE_COLOR, HIDDEN_LINE_WIDTH * body.height)
            draw_line_around(surface, Painter(box, wall, body.height), shapes, *line)
    if selected is not None:
        points = limb_points(selected, pose.limbs[selected])
        box = box_around(points, wall, body.height)
        shapes = figure.limb_shapes(selected)
        line = (SELECTED_COLOR, SELECTED_LINE_WIDTH * body.height)
        draw_line_around(surface, Painter(box, wall, body.height), shapes, *line)


def draw_body(painter, figure):
    """Draw all parts from the wall toward us. Later parts cover earlier ones."""
    for name in FEET:
        painter.draw_part(SKIN_COLOR, figure.leg(name))
        shoe = figure.shoe(name)
        painter.draw_outline(shoe)
        for shape in shoe:
            painter.fill(RUBBER_COLOR, shape)
        painter.fill(SHOE_COLOR, figure.shoe_top(name))

    for name in HANDS:
        painter.draw_part(SKIN_COLOR, figure.arm(name), *figure.hand(name))
        color = darker(SKIN_COLOR, FINGER_LINE_SHADE)
        for start, end in figure.finger_lines(name):
            painter.draw_line(color, start, end, FINGER_LINE_WIDTH)

    legs = [figure.sleeve(name) for name in FEET]
    painter.draw_part(SHORTS_COLOR, *legs, figure.clothes(SHORTS_POINTS))
    painter.draw_part(SKIN_COLOR, figure.neck())

    sleeves = [figure.sleeve(name) for name in HANDS]
    painter.draw_part(SHIRT_COLOR, *sleeves, figure.clothes(SHIRT_POINTS))
    for start, end in figure.folds():
        painter.draw_line(darker(SHIRT_COLOR, FOLD_SHADE), start, end, FOLD_WIDTH)
    belt = (figure.on_belt(-BELT_HALF_LENGTH), figure.on_belt(BELT_HALF_LENGTH))
    painter.draw_line(BELT_COLOR, *belt, BELT_WIDTH)
    painter.draw_part(BAG_COLOR, figure.chalk_bag())

    for side in (-1, 1):
        ear = figure.head_oval(EAR_SIZE, side * EAR_SIDEWAYS)
        painter.draw_part(SKIN_COLOR, ear)
    painter.draw_part(SKIN_COLOR, figure.head_oval(FACE_SIZE, figure.face_shift))
    painter.draw_part(HAIR_COLOR, figure.head_oval(HAIR_SIZE, up=HAIR_UP))
    shine = pygame.Color(HAIR_COLOR).lerp("white", 0.14)
    painter.fill(shine, figure.head_oval(SHINE_SIZE, *SHINE_PLACE))


def draw_shadow(surface, picture, box):
    """Draw a dark, blurry copy of the climber's picture on the wall."""
    # Small pictures have no room for details, so enlarging one looks blurry. One
    # empty pixel around the small one is room for the blurred edge.
    tiny_size = (box.width // SHADOW_BLUR, box.height // SHADOW_BLUR)
    tiny = pygame.Surface((tiny_size[0] + 2, tiny_size[1] + 2), pygame.SRCALPHA)
    small = pygame.transform.smoothscale(picture, tiny_size)
    tiny.blit(small, (1, 1), special_flags=pygame.BLEND_PREMULTIPLIED)
    # Multiplying makes every color black, and keeps a part of how solid it is.
    tiny.fill((0, 0, 0, SHADOW_DARKNESS), special_flags=pygame.BLEND_RGBA_MULT)

    room = SHADOW_BLUR  # that one pixel is this large again after enlarging
    size = (box.width + 2 * room, box.height + 2 * room)
    shadow = pygame.transform.smoothscale(tiny, size)
    corner = (box.left - room + SHADOW_MOVE[0], box.top - room + SHADOW_MOVE[1])
    surface.blit(shadow, corner, special_flags=pygame.BLEND_PREMULTIPLIED)


def draw_line_around(surface, painter, shapes, color, width):
    """Draw a line around shapes, on top of everything.

    First fill them a bit too wide. Then wipe out their normal size, by filling
    it with "nothing". Only the edge is left, and there is no line where two
    shapes overlap.
    """
    for shape in shapes:
        painter.fill(color, shape.wider(width))
    for shape in shapes:
        painter.fill((0, 0, 0, 0), shape)
    picture = painter.shrink()
    surface.blit(picture, painter.box, special_flags=pygame.BLEND_PREMULTIPLIED)
