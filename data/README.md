# The dataset

Past shutdowns of chip plants, from 1995 on, and how long each plant took to come back.

**No person has checked these records yet.** An AI wrote them from the sources they quote, and a second AI compared nearly all of them with those sources. Don't rely on a row until its `person_check` says `agrees`.

- `shutdowns/` has one JSON file for each shutdown. This is the full record. Every number has a short quote from its source, in the original language, and a link.
- `shutdowns.csv` has one row for each shutdown, for a spreadsheet. It's built from the JSON files and holds only what happened.
- `forecasts.csv` has what companies, analysts and the press expected at the time. These often turned out wrong, so they're kept apart.
- `kept_running.csv` has plants that a disaster reached but didn't stop. Without them, it would look as if every plant near a quake always stops, and the odds would come out too high.

## Columns in `shutdowns.csv`

| Column | Meaning |
|---|---|
| `id` | The day it began, the company and the plant. The JSON file has the same name |
| `event` | The disaster. Plants hit by the same quake share it |
| `plant` | The plant's short name. If the plant is in `search_terms.csv`, it has the same name there |
| `company`, `country` | Who ran the plant at the time, and where it is |
| `start` | The day the shutdown began. If `start_precision` is `month`, only the month is known |
| `cause` | Earthquake, fire, power cut, flood, storm, contamination or malware |
| `days_stopped` | Days until any of the stopped production restarted. Test runs don't count. 0 means no whole line stopped, though some machines may have |
| `days_to_50`, `days_to_90`, `days_to_full` | Days until half, 90% and all of normal output was back |
| `_low`, `_high` | The range the sources give. A blank `_high` beside a filled `_low` means "at least". Both blank means no source says |
| `_measures` | What the source counted: tools running, wafer starts, output or shipments |
| `part_of` | The `id` of a wider record that already includes this plant, such as one for all of a company's plants. Count one or the other, never both |
| `person_check` | `agrees` or `differs` if a person has compared the row with its sources, and `none` if nobody has yet |
| `links` | The pages the row comes from |

The JSON files also say when a source wrote "about", and which date it gave.

**Read the notes in the JSON file before you rely on a row.** They say when:

- only part of a plant stopped, so the days are for that part
- a source said "almost" or "largely" back, which counts as full here
- good sources disagree or count different things, so the range covers them all. SK Hynix in 2013 is one: wafers going in were back to normal after 76 days, and chips coming out by day 146
- customers got their chips some other way. Renesas Naka in 2011 is back to full when shipments are, and other plants helped with those

## Columns in `forecasts.csv`

`id`, `event`, `plant`, `company`, `start` and `links` mean the same as above. The others are:

| Column | Meaning |
|---|---|
| `milestone` | What the forecast was about, named as in the table above |
| `low`, `high` | How many days it expected, counted from `start`. A blank `high` means "at least" |
| `made_by` | Whose forecast it was: the company, an analyst, the press or someone else |
| `published` | The day the page with the forecast came out |

## Columns in `kept_running.csv`

`event`, `plant`, `company`, `country` and `cause` mean the same as in `shutdowns.csv`. The others are:

| Column | Meaning |
|---|---|
| `start` | The day the disaster began |
| `quote` | The words that say production carried on, copied from the source |
| `url`, `language`, `published` | The page the quote comes from, its language, and the day it came out |

A plant is here only if a source says its production went on. A source that only says "no damage" isn't enough. If a source says that some of its machines stopped, it's in `shutdowns.csv` with 0 `days_stopped` instead, so count both when you ask how often plants stop. Nobody has checked these rows by hand yet either.

## Search lists

- `search_terms.csv` has the names of the first 25 plants we searched for, in English, Japanese, Korean, and Chinese in both of its scripts. Some plants with records aren't in it yet.
- `search_windows.csv` has the dates to search for each plant.
- `shutdown_words.csv` has words such as "shutdown" in each language. The keyword search that the AI has to beat uses this list. It was locked in [this change](https://github.com/clumstantine/chip-quake-risk/commit/7aa299fb790ea24fa95e29618731d3ac728fbaf4), before anyone read the test articles, and a test fails if it's ever different.

## Found a mistake?

Please [open an issue](https://github.com/clumstantine/chip-quake-risk/issues) with the record's id and a link to a source. Nobody has checked these records by hand yet.

## Licence

The dataset is under [CC BY 4.0](../LICENSE-DATA). The short quotes in it still belong to whoever published them.
