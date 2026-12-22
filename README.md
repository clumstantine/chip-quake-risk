# chip-quake-risk

Most of the world's most advanced chips are made in Taiwan, where big earthquakes are common. This project is building an open model of how likely a quake is to cut that supply off. It would be the first open, worldwide model of this that we could find.

It sets out to answer three questions:

1. How likely is it, in any year, that a quake stops 25% or more of the world's most advanced chips for 30 days or more?
2. What is a fair price for insuring against that?
3. Which new factory sites in Arizona, Texas and Japan cut the risk most for each dollar of subsidy?

**Nothing here is finished, and there are no results yet.** Work started in December 2026. The first piece is an open dataset of past chip-plant shutdowns: what stopped each plant, and how long it took to come back.

## How AI was used

Claude, an AI made by Anthropic, wrote most of this code, and the idea for the project came out of the author's chats with it. The code is not yet reviewed by a person. In the dataset, each row says whether a person has checked it, and an AI can't mark a row as checked.

## Run the tests

Install [uv](https://docs.astral.sh/uv/), then run this in the project's folder:

```bash
uv run pytest
```

## Collect the articles

The articles belong to their publishers, so they aren't here. You can collect your own copies with a free key from [Tavily](https://www.tavily.com), a search service. Put it in `TAVILY_API_KEY`, then run:

```bash
uv run chipquake collect --private ../my-articles
```

## Licences

- The code is under the [MIT licence](LICENSE).
- The dataset, which is everything in `data/`, is under [CC BY 4.0](LICENSE-DATA).
- The earthquake simulator isn't here yet. It will be under AGPL-3.0, because it builds on [OpenQuake](https://github.com/gem/oq-engine), which is.
