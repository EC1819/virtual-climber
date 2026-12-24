# virtual-climber

A 2D stick-figure climber tries a climbing wall, falls, and tries again. Over many generations, an evolutionary algorithm helps it climb better.

**Status:** step 2 of 6. You can move the climber by hand, with reach, balance and energy rules.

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

## Test it

```
.venv\Scripts\python -m pytest
```
