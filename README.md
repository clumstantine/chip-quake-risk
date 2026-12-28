# chip-quake-risk

Most of the world's most advanced chips are made in Taiwan, where big earthquakes are common. This project is building an open model of how likely a quake is to cut that supply off. It would be the first open, worldwide model of this that we could find.

It sets out to answer three questions:

1. How likely is it, in any year, that a quake stops 25% or more of the world's most advanced chips for 30 days or more?
2. What is a fair price for insuring against that?
3. How much would moving production from Taiwan to the US or Japan cut the risk, and is that worth what the subsidies cost?

**Nothing here is finished, and there are no results yet.** Work started in December 2026. The first piece is an open dataset of past chip-plant shutdowns: what stopped each plant, and how long it took to come back. It also lists plants that a disaster reached but didn't stop.

## How AI was used

Claude, an AI made by Anthropic, wrote most of this code. It also found the shutdowns in the dataset and wrote up each one from the sources it quotes. The idea for the project came out of the author's chats with it. The code is not yet reviewed by a person. In the dataset, each row says whether a person has checked it. The AI never marks a row as checked.

## What's here

| Where | What it is |
|---|---|
| `data/` | The dataset and the search words. [Its README](data/README.md) explains every column |
| `src/chipquake/record.py` | The rules for a shutdown, such as no number without a quote and a link |
| `src/chipquake/store.py` | Keeps private copies of the articles, and checks that every quote is really in one |
| `src/chipquake/search.py`, `fetch.py` | Find articles in four languages and read web pages |
| `reading_page/`, `src/chipquake/reading.py` | The page where a person reads the articles by hand, and the code that reads the answers back |
| `src/chipquake/privacy.py` | Looks for personal details before anything is saved here |
| `tests/` | What has to stay true. GitHub runs these after every change |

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

## Read the articles by hand

`reading_page/` is the page where a person reads each article and records what it says, with a quote for every number. Those answers are what the AI's reading will be marked against.

1. Make `reading_page/articles.json`, the list of articles to read. `build_batch` in `src/chipquake/reading.py` makes it from the ones you've collected.
2. Start a small web server, because the page can't load the articles when it's opened with a double-click. Then go to `http://localhost:8000`.

   ```bash
   uv run python -m http.server --directory reading_page
   ```

3. The answers stay in that browser. When you've finished, press "Save them as a file".
4. `read_answers`, also in `reading.py`, turns that file into records. It lists each answer it had to leave out, and why.

The page's tests run in a real browser, with [Node](https://nodejs.org) 22 or later:

```bash
npm install --no-save playwright && npx playwright install chromium
node --test tests/reading_page.test.mjs
```

## Licences

- The code outside `simulator/` is under the [MIT licence](LICENSE).
- The dataset, which is everything in `data/`, is under [CC BY 4.0](LICENSE-DATA). The short quotes in it still belong to their publishers.
- The earthquake simulator, in `simulator/`, is under [AGPL-3.0](simulator/LICENSE), because it builds on [OpenQuake](https://github.com/gem/oq-engine), which is. The lists we wrote for it, in `simulator/data/`, are under CC BY 4.0. Quotes and values copied from other people's work keep the terms of their sources.
