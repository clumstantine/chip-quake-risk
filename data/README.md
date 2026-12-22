# The dataset

Past shutdowns of chip plants, from 1995 on, and how long each plant took to come back.

**These are only the first records, and no person has checked them yet.** An AI wrote them from the sources they quote. Don't rely on a row until its `person_check` says `agrees`.

- `shutdowns/` has one JSON file for each shutdown. This is the full record. Every number has a short quote from its source, in the original language, and a link.
- `shutdowns.csv` has one row for each shutdown, for a spreadsheet. It's built from the JSON files and holds only what happened.
- `forecasts.csv` has what companies, analysts and the press expected at the time. These often turned out wrong, so they're kept apart.

## Columns in `shutdowns.csv`

| Column | Meaning |
|---|---|
| `event` | The disaster. Plants hit by the same quake share it |
| `plant` | The plant's short name, the same as in `search_terms.csv` |
| `start` | The day the shutdown began. If `start_precision` is `month`, only the month is known |
| `cause` | Earthquake, fire, power cut, flood, storm, contamination or malware |
| `days_stopped` | Days until any production restarted. Test runs don't count. 0 means the plant kept running |
| `days_to_50`, `days_to_90`, `days_to_full` | Days until half, 90% and all of normal output was back |
| `_low`, `_high` | The range the sources give. A blank `_high` beside a filled `_low` means "at least". Both blank means no source says |
| `_measures` | What the source counted: tools running, wafer starts, output or shipments |
| `person_check` | `agrees` or `differs` if a person has compared the row with its sources, and `none` if nobody has yet |

The JSON files also say when a source wrote "about", and which date it gave.

## Search lists

- `search_terms.csv` has each plant's name in English, Japanese, Korean, and Chinese in both of its scripts.
- `search_windows.csv` has the dates to search for each plant.
- `shutdown_words.csv` has words such as "shutdown" in each language. The keyword search that the AI has to beat uses this list. It was locked with the git tag `shutdown-words-v1` before anyone read the test articles.
