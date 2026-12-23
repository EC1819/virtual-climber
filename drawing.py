"""Draw the wall and the climber. This is the only file that uses pygame."""

import pygame

PIXELS_PER_CM = 2
MARGIN = 20  # empty pixels around the wall
HOLD_RADIUS_CM = 5

BACKGROUND = (40, 44, 52)
WALL_COLOR = (222, 211, 193)
FLOOR_COLOR = (90, 80, 70)
HOLD_COLOR = (52, 101, 164)
FINISH_COLOR = (196, 49, 49)
NUMBER_COLOR = (255, 255, 255)
CLIMBER_COLOR = (30, 30, 30)


def window_size(wall):
    return (
        round(wall.width * PIXELS_PER_CM) + 2 * MARGIN,
        round(wall.height * PIXELS_PER_CM) + 2 * MARGIN,
    )


def to_screen(point, wall):
    """Turn cm into pixels. Screens count y down from the top, so y is flipped."""
    x, y = point
    return (
        round(MARGIN + x * PIXELS_PER_CM),
        round(MARGIN + (wall.height - y) * PIXELS_PER_CM),
    )


def draw_wall(surface, wall):
    surface.fill(BACKGROUND)
    left, top = to_screen((0, wall.height), wall)
    right, bottom = to_screen((wall.width, 0), wall)
    pygame.draw.rect(surface, WALL_COLOR, (left, top, right - left, bottom - top))
    pygame.draw.line(surface, FLOOR_COLOR, (0, bottom), (surface.get_width(), bottom), 4)


def draw_holds(surface, wall):
    font = pygame.font.Font(None, 20)
    finish_holds = set(wall.finish.values())
    for hold_id, position in wall.holds.items():
        color = FINISH_COLOR if hold_id in finish_holds else HOLD_COLOR
        center = to_screen(position, wall)
        pygame.draw.circle(surface, color, center, HOLD_RADIUS_CM * PIXELS_PER_CM)
        number = font.render(str(hold_id), True, NUMBER_COLOR)
        surface.blit(number, number.get_rect(center=center))


def draw_climber(surface, wall, body, pose):
    def line(start, end):
        pygame.draw.line(
            surface, CLIMBER_COLOR, to_screen(start, wall), to_screen(end, wall), 5
        )

    limbs = pose.limbs
    line(pose.hip_center, pose.shoulder_center)
    line(limbs["left_hand"].root, limbs["right_hand"].root)  # shoulders
    line(limbs["left_foot"].root, limbs["right_foot"].root)  # hips
    for limb in limbs.values():
        line(limb.root, limb.joint)
        line(limb.joint, limb.end)
        pygame.draw.circle(surface, CLIMBER_COLOR, to_screen(limb.joint, wall), 4)

    # The head is only for looks. Its top is at the climber's full height.
    head_radius = 0.065 * body.height
    x, shoulder_y = pose.shoulder_center
    head_y = shoulder_y + (body.height - body.shoulder_height) - head_radius
    line(pose.shoulder_center, (x, head_y))
    pygame.draw.circle(
        surface, CLIMBER_COLOR, to_screen((x, head_y), wall), head_radius * PIXELS_PER_CM
    )


def draw_scene(surface, wall, body, pose):
    draw_wall(surface, wall)
    draw_climber(surface, wall, body, pose)
    draw_holds(surface, wall)  # last, so the numbers stay readable


def show(wall, body, pose):
    """Open a window and keep it open until the user closes it."""
    pygame.init()
    # SCALED shrinks the picture if the screen is too small for it.
    surface = pygame.display.set_mode(
        window_size(wall), pygame.SCALED | pygame.RESIZABLE
    )
    pygame.display.set_caption("virtual-climber")
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        draw_scene(surface, wall, body, pose)
        pygame.display.flip()
        clock.tick(30)  # at most 30 pictures per second
    pygame.quit()
