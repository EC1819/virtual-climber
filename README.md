# virtual-climber

![The network climber reaches the red finish hold](docs/climb.gif)

The network climber gets one attempt on a random wall it did not practice on, and reaches the finish.

A 2D climber tries a climbing wall, falls, and tries again. The rules are 2D, but the drawing uses depth to bend the elbows and knees. Over many generations, an evolutionary algorithm helps it climb better.

**Status:** both versions are finished. In version one you can move the climber by hand, measure random climbers, evolve better ones, replay them, and compare them on four walls. Version two is a climber that gets one attempt on a wall it has never seen, using two small neural networks. It finished 175 of 215 new walls (81%). See [the final test](#the-final-test). There is also a window where you can [change the climber's body](#change-the-body). Climbing at other heights had [its own fair test](#the-fair-test-of-other-heights).

## Run it

In PowerShell, from the project folder:

```
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

## Use your own measurements

Without any changes, the climber uses the measurements in `climber.example.json`. To use your own, copy that file and fill in the copy:

```
Copy-Item climber.example.json climber.json
```

Lengths are in centimeters, measured without shoes. `weight` and `hand_strength` are in kilograms. Only `height` is required. Leave the others as `null` if you don't know them.

- `height`: from the floor to the top of your head.
- `arm_span`: from fingertip to fingertip, with your arms stretched out to the sides. Without it, your height is used.
- `hip_height`: from the floor to your hip joint. Without it, it is estimated from your height.
- `shoulder_height`: from the floor to your shoulder joint. Without it, it is estimated from your height.
- `standing_reach`: from the floor to your fingertips, with one arm straight up. It doesn't change the climber. `main.py` only prints how far it is from the model's reach.
- `weight`: your body weight. Without it, it is estimated as 22 x your height in meters, squared.
- `hand_strength`: the most that one hand can hold, as a weight hanging from it. Without it, half of your weight is used. A climber like that can just hang from both hands.

The scripts print which of the two files they used. `replay.py` uses neither: it reads the measurements saved with the run. `climber.json` is in `.gitignore`, so your measurements stay on your computer. The files in `results/` contain a copy of them, and that folder is ignored too.

## Settings

The settings for energy, balance, leg folding, body position and the force on the hands are in `config.json`.

## Controls

- Click a hand or foot, then click the hold it should move to.
- If both hands share a hold, click it again to switch hands.
- `Esc` deselects. `R` starts again.
- `N` shows or hides the hold numbers.

The goal is to get both hands on the red hold.

To climb a random wall instead of wall 1, give a seed. The same seed always makes the same wall:

```
.venv\Scripts\python main.py --seed 20000
```

The bar "Hands" shows how much of its strength each hand uses: green below 50%, yellow below 80%, and red from there. Above 100% the climber falls. The replays show the same bar. While a limb is off the wall, it shows the effort without that limb.

To try another weight or hand strength for one run, give them in kilograms. This does not change `climber.json`:

```
.venv\Scripts\python main.py --weight 70 --strength 35
```

## Random climbers

```
.venv\Scripts\python run_random.py
```

This runs 10,000 random climbers for each of the seeds 0 to 7, without opening a window. It prints the best score and the number of finishes per seed: the baseline that evolution has to beat.

A score is the highest average height of the four holds in use, in centimeters. Finishing scores 1000 plus the energy left.

## Evolution

```
.venv\Scripts\python run_evolution.py
```

This evolves climbers for each of the seeds 0 to 7, without opening a window. It prints which seeds finished and in which generation, and saves two files per seed in `results/`:

- `seed_0.json`: the best score and best candidate of every generation, with the wall, measurements and settings used.
- `seed_0.png`: a chart with two panels. The top one shows the height reached before the first finish, compared with the best random climber. The bottom one shows the energy left from the first finish onward.

Running it again replaces those files. The settings are in `evolution.json`.

## Replay

After running the evolution, watch the best climber of any generation:

```
.venv\Scripts\python replay.py results/seed_6.json
```

- Left / Right: previous / next generation. `Home` / `End`: first / last.
- `F`: the first generation that finished.
- `Space`: pause. `R`: replay from the start.
- `N`: show or hide the hold numbers.

## Results

```
.venv\Scripts\python run_comparison.py
```

This makes the table below in about a minute. For each wall and each of the seeds 0 to 7, random climbers and evolution get the same number of attempts: 10,000. The table was made with my own measurements, which are not in this repository. With `climber.example.json` or your own, you will get other numbers.

| Wall | Method | Seeds finished | Median first finish | Energy left | Best possible |
|---|---|---|---|---|---|
| wall_1 | random | 0 of 8 | - | - | 55.29 (6 moves) |
| wall_1 | evolution | 6 of 8 | generation 19.5 | 46.34 to 54.09 | 55.29 (6 moves) |
| wall_2 | random | 0 of 8 | - | - | 55.51 (6 moves) |
| wall_2 | evolution | 8 of 8 | generation 22 | 44.36 to 51.07 | 55.51 (6 moves) |
| wall_3 | random | 0 of 8 | - | - | 62.57 (5 moves) |
| wall_3 | evolution | 8 of 8 | generation 15 | 42.31 to 61.39 | 62.57 (5 moves) |
| wall_impossible | random | 0 of 8 | - | - | no finish exists |
| wall_impossible | evolution | 0 of 8 | - | - | no finish exists |

- **Median first finish** is the middle generation in which a climber first finished, counting only the seeds that finished.
- **Energy left** is the lowest and highest over those seeds, out of 100, for the best climber of each.
- **Best possible** is the most energy any climber could have left. `solver.py` works it out with Dijkstra's algorithm.
- `wall_impossible` is wall 1 with its top holds moved out of reach. It checks that nothing "finishes" a wall that cannot be climbed.

### Limits

- The model is 2D, with an upright torso. The hips stand in for the center of mass.
- The energy costs are made up. They were not measured on real climbers.
- Only part of the body is measured. For the table, height, arm span, hip height and shoulder height were measured. The shoulder width, the hip width, and how each arm and leg divides into two parts are still estimates.
- Evolution learns one wall at a time. What it learns on one wall does not help it on another.
- Eight seeds per wall is a small sample.
- The rules were adjusted while looking at wall 1, so walls 2 and 3 are the fairer test. No setting was changed after seeing the results.
- The body measurements did change after the first results. The first table used lengths estimated from height, and this one uses measured lengths. Only the body changed, not the rules or the evolution settings.

## Random walls

Version two uses random walls, split by seed so that no wall is in two groups:

- training: seeds 1000 to 1499
- validation: seeds 20000 to 20129
- test: seeds 40000 to 40249
- height test: seeds 50000 to 50129, only for [the fair test of other heights](#the-fair-test-of-other-heights)

The test group first used seeds 30000 to 30249. An early experiment outside this repository had already used those walls, so they were replaced before any climber here was tested on them.

```
.venv\Scripts\python solve_walls.py
```

This finds the best possible climb on every validation and test wall, which takes a few minutes. It saves whether each wall can be climbed, and with how much energy left, in `results/random_walls.json`. Not every random wall can be climbed.

## Practice data

```
.venv\Scripts\python practice_data.py
```

On every training and validation wall, two climbers try 1,000 random moves each. Both have your lengths, but each has its own random weight (40 to 100 kg) and hand strength (10 to 50 kg). A climber who can't hold the start is skipped. The moves are saved in `data/training.npz` and `data/validation.npz`. Each move is described by 23 numbers and labeled 1 if it worked, or 0 if the climber would fall. One of those numbers is about the climber: its hand strength divided by its weight. It takes about a minute. The test walls are not used.

## The network

```
.venv\Scripts\python train_network.py
```

This trains a small PyTorch network on the practice data in about two minutes. It saves the network and a chart of the loss in `models/`. That folder is not in Git, because the network learns from the measurements in `climber.json`.

If you change your weight or hand strength later, the networks don't have to practice again. Only run `solve_walls.py` again, because which walls can be climbed does depend on them. If you change a length, everything has to be made again.

Accuracy on the validation walls, which the network never trained on:

| Method | Accuracy |
|---|---|
| Always answer "fell" | 64.3% |
| Logistic regression | 76.3% |
| Network | 97.9% |

These numbers were made with my own measurements. With others, they will be a little different.

## Climb with the network

```
.venv\Scripts\python compare_climbers.py
```

The climber gets one attempt per wall. At each position it asks the network which moves are likely to work. Among the moves the network is sure enough about, it picks the one that gains the most height. It never asks the rules about a move before playing it.

The script tries seven confidence levels on the 107 validation walls that can be climbed, and saves the best one in `climbing.json`. Then it compares the climber with simple baselines:

| Climber | Finished | Fell | Ran out of energy | No new moves |
|---|---|---|---|---|
| Network, confidence level 0.95 | 89 | 6 | 12 | 0 |
| Random moves | 0 | 107 | 0 | 0 |
| Highest move, no network | 0 | 107 | 0 | 0 |
| Highest safe move, **peeks at the real rules** | 103 | 0 | 1 | 3 |

The last row is not a fair climber. It shows how far the height rule gets when it is never wrong about a move. The confidence level was chosen on these same walls, so 89 is a little flattering.

## The second network: wasting less energy

```
.venv\Scripts\python waste_data.py
.venv\Scripts\python train_waste_network.py
.venv\Scripts\python compare_rules.py
```

The most common failure above is running out of energy. So a second network predicts how much energy a move wastes: how much more the climb costs with this move than with the best move from the same position. The best move wastes 0. The solver works out the right answers, and anything above 30, or a move after which the finish can't be reached, counts as 30.

- `waste_data.py` makes the examples from the training and validation walls, with the same two climbers per wall as the practice data. It takes a few minutes, and saves them in `data/`.
- `train_waste_network.py` trains the network three times, with seeds 0, 1 and 2, and saves all three in `models/`.
- `compare_rules.py` compares two rules. The old rule plays the highest move the first network is sure about. The new rule plays the one with the lowest predicted waste. It saves the decision in `climbing.json`. Run it again after `compare_climbers.py`, which rewrites that file.

Average error on the validation walls, in units of energy:

| Method | Average error |
|---|---|
| Always answer 7.47, the average of the training data | 3.45 |
| Network, seed 0 | 1.73 |
| Network, seed 1 | 1.78 |
| Network, seed 2 | 1.72 |

Finishes on the 107 climbable validation walls:

| Rule | Confidence level | Seed 0 | Seed 1 | Seed 2 | Average |
|---|---|---|---|---|---|
| Old | 0.95 | - | - | - | 89 |
| New | 0.8 | 83 | 86 | 86 | 85.00 |
| New | 0.9 | 90 | 91 | 86 | 89.00 |
| **New** | **0.95** | 92 | 91 | 92 | **91.67** |
| New | 0.98 | 89 | 88 | 90 | 89.00 |

**The second network is kept**, at confidence level 0.95. The rule for this was fixed before seeing any results: take the level with the best average over the three seeds, and keep the network only if that average beats the old rule. Seed 0 is the one that is used, because that was also decided in advance.

With seed 0 at that level, the climber runs out of energy on 9 walls instead of 12, and falls on 6, the same as before. On the 85 walls that both rules finish, it has 46.60 energy left on average instead of 42.18.

The gain in finishes is small: 2.67 walls out of 107 on average, which could be partly luck. The new rule only beat the old one at one of the four levels, and both rules had their level chosen on these same walls. The final test gives the fair answer.

## The final test

```
.venv\Scripts\python final_comparison.py
```

All settings were frozen first. Then every climber got the same 215 test walls that can be climbed, which nothing had been trained or adjusted on. The test ran once, and no setting was changed after seeing the result. The script saves it in `results/`, and shows the saved result if you run it again. With `--trial` it uses 5 validation walls instead.

| Climber | Attempts per wall | Finished | Fell | Out of energy | No new moves | Out of moves | Energy left | Best possible |
|---|---|---|---|---|---|---|---|---|
| Random moves | 1 | 0 | 215 | 0 | 0 | 0 | - | - |
| Highest move, no network | 1 | 0 | 215 | 0 | 0 | 0 | - | - |
| First network + height rule | 1 | 179 | 16 | 20 | 0 | 0 | 40.67 | 57.87 |
| **First network + energy network (chosen)** | 1 | **175** | 19 | 21 | 0 | 0 | 46.83 | 57.81 |
| Height rule that peeks at the real rules, **not fair** | 1 | 207 | 0 | 7 | 1 | 0 | 47.23 | 57.50 |
| Evolution, seed 0 | 10,000 | 202 | 11 | 1 | 0 | 1 | 52.63 | 57.56 |

- **Energy left** is the average over the walls that climber finished, out of 100. **Best possible** is the most that any climber could have left on those same walls.
- For evolution, the ending is that of its best attempt. It plays lists of 25 moves, so it can also run out of moves.

It does not always work. On 40 of the 215 test walls the chosen climber did not finish: it fell on 19 and ran out of energy on 21. This is what a fall looks like:

![The network climber falls on its fourth move](docs/fall.gif)

This is wall 20003, a validation wall and not one of the 215 test walls. The first network was almost sure that this move would work.

What the test shows:

- **The first network makes the difference.** Without it, both simple climbers fell on every wall. With it, the climber finished about 8 out of 10 walls it had never seen, in one attempt.
- **The second network did not lead to more finishes.** On the validation walls it finished slightly more than the height rule, so it was kept. On the test walls it finished slightly fewer: 175 against 179. The height rule alone finished 13 walls, and the energy network alone finished 9. A difference that small can easily be luck, in either direction. The energy network stays the chosen climber, because changing the choice now would mean choosing with the test walls.
- **It did save energy, but not where it mattered.** On the 166 walls that both finished, it had 46.86 energy left on average instead of 41.23. But it ran out of energy just as often: on 21 walls instead of 20.
- **Knowing the rules is still better.** The height rule finished 207 walls when it could peek at the real rules, against 179 with the first network's predictions.
- **Evolution finished more walls, 202**, but it needed 10,000 attempts on each one.

### Limits of the test

- The walls are random and 2D, and the energy costs are made up.
- The networks learned from these rules and one body. For other proportions, they must be trained again. For the same proportions at another height, see [Other heights](#other-heights).
- 215 walls is a small test. A finish rate near 80% could be off by about 5 percentage points either way from luck alone.
- Evolution learns each wall from scratch with 10,000 attempts. The network climber gets one attempt, but practiced on 500 other walls first.

## Other heights

```
.venv\Scripts\python compare_heights.py
```

This changes the climber's height from 140 to 200 cm, with the same proportions, and compares the chosen climber in two ways. No network is trained again.

The networks only practiced with one body. But a taller climber on a wall is like the original climber on a smaller wall. So before asking the networks, every distance is multiplied by the original height / the new height.

The solver first finds which of the 130 validation walls each height can climb. That takes about six minutes, and is saved in `results/height_walls.json`. The next run uses that file. If your measurements or settings change, delete it to solve the walls again. The test walls are not used.

| Height | Climbable walls | Distances | Finished | Fell | Out of energy |
|---|---|---|---|---|---|
| 140 cm | 80 | not rescaled | 4 | 76 | 0 |
| | | rescaled | **46** | 7 | 27 |
| 150 cm | 97 | not rescaled | 32 | 60 | 5 |
| | | rescaled | **68** | 10 | 19 |
| 160 cm | 104 | not rescaled | **93** | 5 | 6 |
| | | rescaled | 91 | 3 | 10 |
| 170 cm | 112 | not rescaled | 90 | 6 | 16 |
| | | rescaled | **99** | 5 | 8 |
| 180 cm | 115 | not rescaled | 93 | 2 | 20 |
| | | rescaled | **107** | 2 | 6 |
| 190 cm | 117 | not rescaled | 93 | 1 | 23 |
| | | rescaled | **110** | 4 | 3 |
| 200 cm | 123 | not rescaled | 92 | 2 | 29 |
| | | rescaled | **113** | 2 | 8 |

- **Compare the two rows of one height, not one height with another.** Every height has its own list of climbable walls.
- **Rescaling helps at every height except 160 cm.** That is almost the original height of 160.7 cm, so the numbers barely change, and a difference of 2 walls can easily be luck.
- **Without it, short climbers mostly fall and tall ones mostly run out of energy.** The networks still judge moves by the original reach.
- **Rescaling is not perfect.** Three settings in `config.json` stay fixed in centimeters: `balance_margin`, `centering_distance` and `grid_step`. The networks also never practiced on walls that small or that large.

### The fair test of other heights

```
.venv\Scripts\python compare_heights.py --test
```

The table above uses the validation walls, which had also been used to choose the settings. So the same comparison ran once on 130 walls that nothing had used before. The question was fixed first: over all seven heights together, does the chosen climber finish more walls with rescaled distances than without? Nothing was changed after seeing the result. The script saves it in `results/height_test.json`, and only shows the saved result if you run it again.

| Height | Climbable walls | Distances | Finished | Fell | Out of energy |
|---|---|---|---|---|---|
| 140 cm | 82 | not rescaled | 3 | 78 | 1 |
| | | rescaled | **46** | 13 | 23 |
| 150 cm | 100 | not rescaled | 36 | 59 | 5 |
| | | rescaled | **72** | 3 | 25 |
| 160 cm | 108 | not rescaled | **93** | 5 | 10 |
| | | rescaled | 92 | 5 | 11 |
| 170 cm | 112 | not rescaled | 96 | 2 | 14 |
| | | rescaled | **98** | 5 | 9 |
| 180 cm | 115 | not rescaled | 97 | 1 | 17 |
| | | rescaled | **104** | 4 | 7 |
| 190 cm | 119 | not rescaled | 97 | 5 | 17 |
| | | rescaled | **108** | 3 | 8 |
| 200 cm | 124 | not rescaled | 94 | 4 | 26 |
| | | rescaled | **115** | 0 | 9 |
| **All heights** | 760 | not rescaled | 516 | 154 | 90 |
| | | rescaled | **635** | 33 | 92 |

- **The answer is yes.** With rescaled distances the climber finished 635 of 760 climbs (84%), against 516 (68%) without. It finished 145 climbs only with rescaling, and 26 only without.
- **Most of the gain is at 140 and 150 cm**, where the climber mostly fell without it: 79 of the 119 extra finishes.
- **At 160 and 170 cm there is almost no difference**: 1 finish fewer and 2 more. That is close to the original height, and differences that small can easily be luck.

### Limits of the height test

- All body parts grow by the same amount, but real people have different proportions.
- The model has no weight or strength, so being taller is an advantage here: a longer reach costs nothing. That is not true for real climbing. Only 1 of the 130 test walls could be climbed at some height but not at the next taller one.
- The networks practiced only with my body, and they are weakest for short climbers. With rescaling, they finished 56% of the climbable walls at 140 cm and 72% at 150 cm, against 85% to 93% at the other heights.
- All seven heights climbed the same 130 walls, so the 760 climbs are not 760 separate tests.

## Watch the network climb

```
.venv\Scripts\python replay_network.py --seed 20000
```

This shows the chosen climber on the random wall of that seed. The panel shows how sure the first network was that the current move works, and how much energy the second one expected it to waste. The guess can be a little below 0, although no real move wastes less than 0.

- `Space`: pause. `R`: replay from the start.
- `N`: show or hide the hold numbers.
- Some validation walls to try: 20000 (it finishes), 20003 (it falls) and 20018 (it runs out of energy). These endings are for my measurements.
- Test walls (seeds 40000 to 40249) only work after the final test was run, and height test walls (seeds 50000 to 50129) after `compare_heights.py --test`.

To save a climb as a GIF, without opening a window:

```
.venv\Scripts\python make_gif.py --seed 20000
.venv\Scripts\python make_gif.py --seed 20003 --output docs/fall.gif
```

These two commands made the GIFs in this README. Without `--output`, the script saves `docs/climb.gif` and replaces the old one. Test walls follow the same rule as above.

## Change the body

To open the window with the three sliders, run this from the project folder. It needs the trained networks in `models/`.

```
.venv\Scripts\python body_lab.py --seed 20003
```

This opens the random wall of that seed. The sliders change the height (140 to 200 cm), the weight (40 to 100 kg) and what one hand can hold (10 to 50 kg). They start at your own values, which have a small white mark. Changing the height doesn't change the weight or the strength. When you let go of a slider, the climber with that body makes one attempt, with the rescaled distances of [Other heights](#other-heights).

To start with other values than your own, add `--weight` or `--strength`, both in kg:

```
.venv\Scripts\python body_lab.py --seed 20003 --weight 70 --strength 40
```

The strip under each slider shows how the climb ends if only that one thing changes: green for finished, red for fell, yellow for out of energy and gray for no new moves. A dark box means that climber can't hold the start position. An empty box isn't ready yet. If the climb doesn't finish, the window says which single change would have been enough, using the nearest green box of each strip.

- Drag a slider, or use `Left` / `Right`: change it by whole centimeters or kilograms. Hold the key to keep going.
- `Tab`: choose the next slider. The chosen one has a white ring.
- Click a box: go to that value.
- `B`: back to your own body.
- `Up` / `Down`: next / previous wall.
- `Space`: pause. `R`: replay from the start.
- `S`: ask the solver if this climber can climb this wall at all, and with how much energy left. This can take a few seconds.
- `N`: show or hide the hold numbers.

Both groups of test walls (seeds 40000 to 40249 and 50000 to 50129) are refused. This window writes no files.

## Test it

```
.venv\Scripts\python -m pytest
```
