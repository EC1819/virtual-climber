# virtual-climber

A 2D stick-figure climber tries a climbing wall, falls, and tries again. Over many generations, an evolutionary algorithm helps it climb better.

**Status:** step 5 of 6. You can move the climber by hand, measure random climbers, evolve better ones, and replay them.

## Run it

In PowerShell, from the project folder:

```
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

Your measurements go in `climber.json`, in centimeters. A `null` value means "not measured yet", and an estimate based on height is used instead.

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

## Test it

```
.venv\Scripts\python -m pytest
```
