# virtual-climber

A 2D stick-figure climber with the user's height tries a climbing wall, falls, and improves over generations using an evolutionary algorithm. The rules are 2D, but the drawing uses depth to bend the elbows and knees. The project's author is the only user for now.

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

## Height slider (finished)

A window that changes the climber's height from 140 to 200 cm. The networks were not trained again: distances are rescaled to the body they practiced with.

1. Scale the body, and rescale the distances for the networks.
2. Compare seven heights on the validation walls.
3. The slider window.
4. One fair test, on its own group of walls (seeds 50000 to 50129).

The height test walls were used once, for that test. Don't use them to make choices either.

## Weight and strength (finished)

The climber has a weight and a hand strength. If a hand has to hold more than it can, the climber falls. Only strength / weight matters, so the networks get that one number.

1. The strength rule, and the bar that shows how hard the hands work.
2. New practice, with many weights and strengths but only my lengths.
3. The body window: sliders for height, weight and hand strength.
4. One fair test, on its own group of walls (seeds 60000 to 60129).

The strength test walls were used once, for that test. Don't use them to make choices either.

The final test and the height test ran before this stage, with the old rules. That code has the Git tag `before-strength`.

## Practice in rounds (finished)

The climber practices on its own climbs (DAgger). The rules and the solver label every move in the situations it got into, and new networks are trained on all examples together. Round 0 only had random practice. Round 3 is chosen, at confidence level 0.9.

1. Examples from its own climbs.
2. Three rounds of practice, each with its own 500 walls (seeds 2000 to 3499 together).
3. Choose the best round on the validation walls, and watch any round with `--round`.
4. One fair test, on its own group of walls (seeds 70000 to 70129).

The practice test walls were used once, for that test. Don't use them to make choices either.

The final test, the height test and the strength test ran before this stage.

## Not in this version

- Photos
- Video
- 3D
- A physics engine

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
