# virtual-climber

A 2D stick-figure climber tries a climbing wall, falls, and tries again. Over many generations, an evolutionary algorithm helps it climb better.

**Status:** all six steps are built. You can move the climber by hand, measure random climbers, evolve better ones, replay them, and compare them on four walls.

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

All values are in centimeters, measured without shoes. Only `height` is required. Leave the others as `null` if you don't know them.

- `height`: from the floor to the top of your head.
- `arm_span`: from fingertip to fingertip, with your arms stretched out to the sides. Without it, your height is used.
- `hip_height`: from the floor to your hip joint. Without it, it is estimated from your height.
- `shoulder_height`: from the floor to your shoulder joint. Without it, it is estimated from your height.
- `standing_reach`: from the floor to your fingertips, with one arm straight up. It doesn't change the climber. `main.py` only prints how far it is from the model's reach.

The scripts print which of the two files they used. `replay.py` uses neither: it reads the measurements saved with the run. `climber.json` is in `.gitignore`, so your measurements stay on your computer. The files in `results/` contain a copy of them, and that folder is ignored too.

## Settings

The settings for energy, balance, leg folding and body position are in `config.json`.

## Controls

- Click a hand or foot, then click the hold it should move to.
- If both hands share a hold, click it again to switch hands.
- `Esc` deselects. `R` starts again.

The goal is to get both hands on the red hold.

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

## Results

```
.venv\Scripts\python run_comparison.py
```

This makes the table below in about a minute. For each wall and each of the seeds 0 to 7, random climbers and evolution get the same number of attempts: 10,000. The table was made with `climber.example.json`. With other measurements, you will get other numbers.

| Wall | Method | Seeds finished | Median first finish | Energy left | Best possible |
|---|---|---|---|---|---|
| wall_1 | random | 0 of 8 | - | - | 55.75 (6 moves) |
| wall_1 | evolution | 8 of 8 | generation 20.5 | 49.92 to 55.31 | 55.75 (6 moves) |
| wall_2 | random | 0 of 8 | - | - | 54.05 (7 moves) |
| wall_2 | evolution | 8 of 8 | generation 21.5 | 38.18 to 52.66 | 54.05 (7 moves) |
| wall_3 | random | 0 of 8 | - | - | 50.81 (7 moves) |
| wall_3 | evolution | 8 of 8 | generation 17 | 40.61 to 50.56 | 50.81 (7 moves) |
| wall_impossible | random | 0 of 8 | - | - | no finish exists |
| wall_impossible | evolution | 0 of 8 | - | - | no finish exists |

- **Median first finish** is the middle generation in which a climber first finished, counting only the seeds that finished.
- **Energy left** is the lowest and highest over those seeds, out of 100, for the best climber of each.
- **Best possible** is the most energy any climber could have left. `solver.py` works it out with Dijkstra's algorithm.
- `wall_impossible` is wall 1 with its top holds moved out of reach. It checks that nothing "finishes" a wall that cannot be climbed.

### Limits

- The model is 2D, with an upright torso. The hips stand in for the center of mass.
- The energy costs are made up. They were not measured on real climbers.
- Most body lengths are estimated from height.
- The climber learns one wall at a time. What it learns on one wall does not help it on another.
- Eight seeds per wall is a small sample.
- The rules were adjusted while looking at wall 1, so walls 2 and 3 are the fairer test. No setting was changed after seeing these results.

## Test it

```
.venv\Scripts\python -m pytest
```
