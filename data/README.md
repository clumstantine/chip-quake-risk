# The dataset

Past shutdowns of chip plants, from 1995 on, and how long each plant took to come back. **It's empty for now.** The first records are due in January 2027.

- `shutdowns/` has one JSON file for each shutdown. This is the full record. Every number has a short quote from its source, in the original language, and a link.
- `shutdowns.csv` has one row for each shutdown, for a spreadsheet. It's built from the JSON files and holds only what happened.
- `forecasts.csv` has what companies, analysts and the press expected at the time. These often turned out wrong, so they're kept apart.

## Columns in `shutdowns.csv`

| Column | Meaning |
|---|---|
| `event` | The disaster. Plants hit by the same quake share it |
| `start` | The day the shutdown began. If `start_precision` is `month`, only the month is known |
| `cause` | Earthquake, fire, power cut, flood, storm, contamination or malware |
| `days_stopped` | Days until any production restarted. 0 means the plant kept running |
| `days_to_50`, `days_to_90`, `days_to_full` | Days until half, 90% and all of normal output was back |
| `_low`, `_high` | The range the sources give. A blank `_high` beside a filled `_low` means "at least". Both blank means no source says |
| `_measures` | What the source counted: tools running, wafer starts, output or shipments |
| `person_check` | `agrees` or `differs` if a person has compared the row with its sources, and `none` if nobody has yet |

The JSON files also say when a source wrote "about", and which date it gave.
