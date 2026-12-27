# NBA-Prediction

Predicts the score and win probability of NBA games from pregame information.

The 2021 version of this project, with its notebooks and documentation, is on the
[`original`](https://github.com/RohanPankaj/NBA-Prediction/tree/original) branch.
Project page: https://www.rohanpankaj.com/projects/nba-predictions ·
[YouTube playlist](https://www.youtube.com/playlist?list=PL5BXABxzb1dK7ZQWb4SFr4KqdYknh6x6L) ·
[Releases](https://github.com/RohanPankaj/NBA-Prediction/releases)

## Predict today's games

```
pip install -r requirements.txt
python -m nba_predictor.predict --out-file predictions.json
```

The first run downloads every box score since 2019-20 and takes a while, because the NBA's site limits how fast
it can be read. Later runs only fetch new games. Data is cached in `raw/`, which is not committed.

Absences are read from the NBA's official injury report. Teams that have not submitted one yet are assumed to be
missing whoever was inactive last game. To set a team's absences by hand:

```
python -m nba_predictor.predict --injuries injuries.json   # {"DEN": ["Nikola Jokic"], "MIA": []}
```

## How it works

| File | What it does |
| --- | --- |
| `nba_predictor/fetch.py` | Downloads box scores, the schedule and odds from cdn.nba.com |
| `nba_predictor/injuries.py` | Reads the official injury report |
| `nba_predictor/parse.py` | Turns them, and the 2009-2021 team logs in `data/`, into tables |
| `nba_predictor/features.py` | Replays every game in date order to build features known before tip-off |
| `nba_predictor/dataset.py` | Model inputs and the factor groups |
| `nba_predictor/models.py` | All model types behind one interface |
| `nba_predictor/players.py` | Player nodes and teammate links for the player-level models |
| `nba_predictor/player_models.py` | Models that see only the expected players, including a graph network |
| `nba_predictor/predict.py` | Trains the final blend and predicts a day's games |
| `experiments/` | Factor study and walk-forward model comparison |

To rerun the experiments:

```
export OMP_NUM_THREADS=1
python -m experiments.prepare
python -m experiments.factor_study
python -m experiments.compare_models
python -m experiments.availability
python -m experiments.prepare_players
python -m experiments.compare_players
```

Run the tests with `python -m pytest`. They check that no feature can see a game's own result or anything after it.

## Disclaimer

This repo and its contents are the property of Rohan Pankaj. © Rohan Pankaj 2021

Predictions made by the NBA Predictions Project are for entertainment purposes only. Rohan Pankaj will not be
responsible for any and all losses resultant from the use of this project and/or its derivatives. The software is
provided "as is", without warranty of any kind. See the [License](LICENSE).
