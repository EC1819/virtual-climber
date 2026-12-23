# virtual-climber

A 2D stick-figure climber tries a climbing wall, falls, and tries again. Over many generations, an evolutionary algorithm helps it climb better.

**Status:** step 1 of 6. It draws the wall and a still climber on the start holds.

## Run it

In PowerShell, from the project folder:

```
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

Your measurements go in `climber.json`, in centimeters. A `null` value means "not measured yet", and an estimate based on height is used instead.

## Test it

```
.venv\Scripts\python -m pytest
```
