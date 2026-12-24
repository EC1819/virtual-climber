# virtual-climber

A 2D stick-figure climber with the user's height tries a climbing wall, falls, and improves over generations using an evolutionary algorithm. The project's author is the only user for now.

## Steps

Built one at a time, in this order. All six are built.

1. Draw the wall and a still climber.
2. Let the user move the climber by hand, with reach, balance and energy rules.
3. Random climbers as a baseline.
4. Evolution.
5. Replay the best attempt of any generation.
6. Fair tests against the baseline.

## Not in this version

- Photos
- Video
- Neural networks
- 3D
- A physics engine
- Height or weight sliders

## How to work with me

- Explain the plan and wait for my approval before writing or changing code.
- Work in small steps: one feature or file group at a time.
- After each change, explain the new code and any new concept in plain language, well enough that I could explain it in an interview.
- Never commit or push. I review and commit myself.
- Ask before adding any library, and say why it is needed.
- Keep code simple and readable. Don't rewrite files I wrote myself unless I ask.
- Never put secrets in files.

## Code rules

- Keep the climbing rules separate from the drawing code, so the rules can run thousands of times without opening a window.
- All distances are in centimeters. y = 0 is the floor and y goes up.
- Any randomness takes a seed, so a run can be repeated.
