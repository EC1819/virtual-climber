# virtual-climber

A 2D stick-figure climber with the user's height tries a climbing wall, falls, and improves over generations using an evolutionary algorithm. The project's author is the only user for now.

## Version one (finished)

1. Draw the wall and a still climber.
2. Let the user move the climber by hand, with reach, balance and energy rules.
3. Random climbers as a baseline.
4. Evolution.
5. Replay the best attempt of any generation.
6. Fair tests against the baseline.

## Version two (finished)

A climber that gets one attempt on a wall it has never seen, using a small neural network.

Built one at a time, in this order.

1. Random walls.
2. Practice data: random moves labeled "worked" or "fell" by our rules.
3. A PyTorch network that predicts whether a move will work.
4. First climbs on new walls using that network.
5. A second network that learns the best move, kept only if it helps.
6. Fair test and replay.

Random walls are split by seed into training, validation and test groups. The test walls were used once, for the final comparison. Don't use them to make choices.

## Not in this version

- Photos
- Video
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
