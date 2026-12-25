"""Every color in the windows, in one place. Change them here.

A color is (red, green, blue), each from 0 to 255.
"""

# The window and the panel with text
BACKGROUND = (36, 40, 50)
TEXT_COLOR = (235, 235, 235)
ENERGY_HIGH_COLOR = (88, 166, 92)  # green
ENERGY_MIDDLE_COLOR = (232, 190, 62)  # yellow
ENERGY_LOW_COLOR = (208, 62, 58)  # red
EFFORT_LOW_COLOR = ENERGY_HIGH_COLOR  # little effort is good, so it is green
EFFORT_MIDDLE_COLOR = ENERGY_MIDDLE_COLOR
EFFORT_HIGH_COLOR = ENERGY_LOW_COLOR
BAR_BACK_COLOR = (75, 80, 90)  # the empty part of both bars

# The slider, and the strip of boxes that shows how each height ended
SLIDER_COLOR = (110, 116, 130)
SLIDER_KNOB_COLOR = (252, 194, 40)
BOX_FINISHED_COLOR = (104, 186, 108)  # green
BOX_FELL_COLOR = (234, 104, 96)  # red
BOX_ENERGY_COLOR = (238, 200, 80)  # yellow
BOX_NO_MOVES_COLOR = (160, 166, 176)  # gray
BOX_NO_START_COLOR = (24, 27, 34)  # nearly black: the start can't be held
BOX_TEXT_COLOR = (24, 24, 28)
BOX_CHOSEN_COLOR = (255, 255, 255)  # the box and the slider that are chosen

# The wall
WALL_COLOR = (211, 201, 186)
PANEL_LINE_COLOR = (190, 180, 164)
BOLT_HOLE_COLOR = (176, 166, 150)
MAT_COLOR = (50, 68, 104)
MAT_EDGE_COLOR = (74, 102, 152)

# The holds. Only the finish is red, so keep red out of HOLD_COLORS.
HOLD_COLORS = (
    (58, 130, 200),  # blue
    (84, 164, 92),  # green
    (232, 176, 50),  # yellow
    (142, 98, 180),  # purple
    (232, 124, 62),  # orange
    (62, 160, 164),  # teal
)
FINISH_COLOR = (206, 44, 50)
FINISH_RING_COLOR = (255, 255, 255)
HOLD_BOLT_COLOR = (40, 36, 34)
NUMBER_COLOR = (72, 64, 56)

# The climber
# These are the colors in the light. The shade on each part is made from them.
SKIN_COLOR = (222, 170, 128)
HAIR_COLOR = (62, 40, 30)
SHIRT_COLOR = (38, 132, 140)
SHORTS_COLOR = (44, 50, 74)
SHOE_COLOR = (212, 84, 50)
RUBBER_COLOR = (40, 38, 42)  # the edge of the shoes
BELT_COLOR = (30, 32, 44)
BAG_COLOR = (222, 168, 52)  # the chalk bag
OUTLINE_COLOR = (28, 28, 32)
SELECTED_COLOR = (252, 194, 40)  # the line around the selected or moving limb
# The line around hands and shoes that the body covers. The fourth number is how
# solid it is, from 0 (invisible) to 255.
HIDDEN_LINE_COLOR = (0, 0, 0, 110)
