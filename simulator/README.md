# The simulator

**Being checked. Don't use its numbers yet.**

It works out how likely an earthquake is to cut off the world's most advanced chips. For every quake that official models say could happen, it estimates the shaking at each chip site, how long the plants there would be down, and how much of the world's output that takes away.

| Step | File |
|---|---|
| Which quakes could happen, and how often | `sources_oq.py` (Taiwan and South Korea), `sources_japan.py`, `sources_us.py` |
| How hard each site shakes | `shaking.py` |
| How long plants are down | `recovery.py`, learned from past quakes (`cases.py`) |
| Where the chips are made | `places.py` |
| How much of the world's output is lost, and how often | `loss.py` and `odds.py` |
| All of it together, for every rival view | `run.py` |
| What insurance against it would cost | `price.py` |
| What moving some output to another site would save | `build.py` |

Nobody knows which quake model, shaking formula or recovery model is right. So every mix of them is run, and the answer is always a range.

An AI wrote most of this code. The main README says more about that.

## Run the tests

```bash
uv venv --python 3.13 env
uv pip install --python env/bin/python --no-deps openquake-engine==3.26.2
uv pip install --python env/bin/python -r requirements.txt
env/bin/python -m pytest
```

## Licences

The code here is under the AGPL-3.0, because it builds on [OpenQuake](https://github.com/gem/oq-engine), which has that licence. The rest of the project's code is under the MIT licence, and its dataset is under CC BY 4.0. See the main README for the lists in `data/` here.

The quake models belong to the people who made them, and some can't be passed on. So they aren't in this folder. `data/models.csv` says where each one comes from.
