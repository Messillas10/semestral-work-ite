# Design

## Data

One CSV row = one player in one season (1991–2021, 14 092 rows), from the public
[Dataquest MVP dataset](https://github.com/dataquestio/project-walkthroughs/tree/master/mvp).
It is stored in the repository as `data/player_mvp_stats.csv` (source and terms: [data/README.md](../data/README.md)).

| Group | Columns used |
|---|---|
| Identification | `Player`, `Pos`, `Year`, `Tm` |
| Player stats (per game) | `G`, `MP`, `PTS`, `AST`, `TRB`, `STL`, `BLK`, `TOV`, `FG%`, `3P%`, `FT%` |
| Team | `W`, `L`, `W/L%` |
| MVP voting (target) | `Share` = points won / maximum points (0 = no votes) |

`Pts Won` and `Pts Max` are **not** used as features: they are the target itself.

**Eligible player** = played at least half of their team's games (`G >= (W + L) / 2`).
A relative rule works for short seasons too (1999: 50 games, 2012: 66 games).

## Inputs

Command-line arguments:

| Command | Arguments | Meaning |
|---|---|---|
| `predict` | `SEASON`, `--top N` (default 5) | Predict the MVP race of one past season |
| `evaluate` | — | Predict every season, measure how often the model is right, check the residuals |
| `explain` | — | Show which statistics the model weighs most |

Common options: `--data PATH` (CSV location, default `data/player_mvp_stats.csv`), `--output DIR` (where charts are saved, default `output/`).

Web app (`streamlit run app.py`): the season is chosen in a drop-down list instead of an argument. It calls the
same functions of `src/` and shows the same charts, so it adds no new logic.

## Outputs

- A text report printed to the console.
- PNG charts saved to `output/`:

| Command | Charts |
|---|---|
| `predict` | `season_YYYY.png`: predicted vs real share of the top players |
| `evaluate` | `accuracy.png`: rank of the real MVP per season · `actual_vs_predicted.png`: real vs predicted share · `residuals.png`: residuals vs predicted + histogram |
| `explain` | `coefficients.png`: standardised coefficients · `stats_vs_share.png`: `PTS` and `W/L%` vs share with the least-squares line |

- On invalid input (unknown season, missing file or columns) a short error
  message and exit code 1.

Example of the text report: see [Usage in the README](../README.md#usage).

## Logic

1. **Load**: read the CSV, check the required columns.
2. **Clean**: empty percentages (e.g. `3P%` of players who never shot a three) become 0; keep eligible players.
3. **Predict a season** (*leave-one-season-out*): train a linear regression on `Share` with the vote
   receivers (`Share > 0`) of all the other seasons, predict `Share` for every eligible player of the asked
   season and rank them. The asked season is never seen during training, so the result is an honest test.
   A negative prediction is shown as 0 (a share cannot be negative).
4. **Evaluate**: repeat step 3 for all 31 seasons; report top-1 accuracy (predicted MVP = real MVP) and
   top-3 accuracy (real MVP among the 3 highest predictions). The residuals (real − predicted share) of the vote
   receivers show where the linear model fails.
5. **Explain**: train on all seasons and show the coefficients. The features are standardised
   (mean 0, std 1), so the coefficients are comparable: a bigger value = a bigger effect on the share.

Activity diagram of the program flow:

![Activity diagram](diagrams/activity.png)

Components (modules) and their dependencies:

![Component diagram](diagrams/components.png)
