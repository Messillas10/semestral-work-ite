# NBA MVP Predictor

Can a player's season statistics tell who wins the NBA MVP award?

The program trains a linear regression on the MVP vote share of past seasons (1991–2021) and uses it to
**predict** the MVP of each season and **evaluate** how often it gets the real winner right.

Each season is predicted by a model trained on **all the other seasons** (*leave-one-season-out*), so the
model never sees the season it predicts: the accuracy below is an honest test, not a memorised result.

Target audience: NBA fans and analysts, and data-science students looking for a small, complete example of
honest model validation.

Design (inputs, outputs, program logic, UML diagrams): [docs/design.md](docs/design.md)

## Installation

Requirements: Python 3 (tested with 3.14) and Git. The dataset is included in `data/`.

```bash
git clone https://github.com/Messillas10/semestral-work-ite.git
cd semestral-work-ite
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dependencies: pandas (data), scikit-learn (linear regression), matplotlib and numpy (charts), streamlit (web app).

## Usage

```bash
python main.py predict 2016 --top 5   # MVP race of one season (2016 = season 2015-16)
python main.py evaluate               # predict all 31 seasons: accuracy + charts of the errors
python main.py explain                # which statistics the model weighs most
python main.py --help                 # all options
```

Each command prints a text report and saves its charts as PNG in `output/` (`--output DIR` to change it,
`--data PATH` to use another CSV). Example:

```
$ python main.py predict 2016 --top 3
Season 2016: model trained on the other 30 seasons

Rank  Player                     Predicted share  Real share
1     Stephen Curry                        0.626       1.000
2     Russell Westbrook                    0.407       0.371
3     Kevin Durant                         0.369       0.112

Predicted MVP: Stephen Curry  | Real MVP: Stephen Curry  -> correct
```

Invalid input (unknown season, missing file or columns) prints a short error and exits with code 1:
`Error: Season 1950 not in data (1991-2021)`.

### Web app

```bash
streamlit run app.py
```

Opens the same analysis in the browser (http://localhost:8501): choose a season to see its MVP race, plus the
accuracy over all seasons and the model coefficients.

## Results

| Measure | Result |
|---|---|
| Top-1 accuracy (predicted MVP = real MVP) | **21 / 31** seasons |
| Top-3 accuracy (real MVP among the 3 highest predictions) | **29 / 31** seasons |

**1. The model almost always finds the MVP or comes close.** Most misses are a 2nd or 3rd place: in 2017 it gives
Harden 0.541 and Westbrook (the real MVP) 0.538. The only big miss is Steve Nash (2005, 2006): his value was making
his teammates better, and in 2005 the model ranks two of his teammates (Stoudemire 2nd, Marion 4th) above him (11th).

![Rank of the real MVP in every season](docs/images/accuracy.png)

**2. The MVP is the top scorer of a winning team.** Points (`PTS`) and team record (`W/L%`) have the largest
coefficients. In 2017 Westbrook scored more, Harden's team won more, and the model sees them almost tied.

![Standardised coefficients](docs/images/coefficients.png)

Each one alone is not enough: Allen Iverson scored 33.0 points in 2006 on a losing team (share 0.001), Draymond
Green played for the 73-9 Warriors in 2016 with 14 points (share 0.038). 23 of the 31 MVPs had at least 25 points
**and** a team winning at least 65 % of its games.

![PTS and W/L% vs MVP share](docs/images/stats_vs_share.png)

**3. The model ranks well, but the predicted share is too low for the winners.** All 31 MVPs are above the line of
perfect prediction: on average they got 0.91 of the votes and the model predicted 0.46. The vote gives almost
everything to the best player, which a linear model cannot reproduce. The predicted share is only meaningful
inside one season: Karl Malone 1999 is predicted only 0.16 (a shortened 50-game season) and is still ranked 1st.

![Real vs predicted share](docs/images/actual_vs_predicted.png)

The residuals (real − predicted) confirm it: they are not random noise around 0, are not normally distributed and
grow with the prediction. The model is good for ranking, not for exact vote shares or confidence intervals.

![Residual plots](docs/images/residuals.png)

## Limitations

- **The story of the season is not in the statistics**: Steve Nash (2005, 2006), Derrick Rose (2011) and
  Russell Westbrook (2017) won partly for reasons the model cannot see.
- **Teammates are scored separately**: two stars of the same team split the votes, but the model predicts each one
  alone (Kevin Durant 2017: predicted 0.46, real 0.002, teammate of Stephen Curry).
- The predicted share is compressed (maximum ≈ 0.68): read it as a ranking score, not as the real vote.
- `G` (games played) counts absolute games, so all predictions of the 50-game season 1999 are low (maximum 0.16);
  the ranking inside the season still works (Karl Malone ranked 1st, correct).
- Only seasons 1991–2021 (the dataset); the current season is not predicted.
- Players traded during the season get the record of their last team.

## Tests

```bash
python test_main.py
```

Runs every test in `tests/` and prints PASS / FAIL for each one. Approach and sample input/output pairs:
[docs/tests.md](docs/tests.md)

## License

Code: [MIT](LICENSE). Dataset: see [data/README.md](data/README.md).
