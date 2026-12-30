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

Each game is predicted with 24 likely lineups and averaged. They are drawn from each player's chance of playing, which depends on
his status on the NBA's official injury report, his recent absences and the schedule. Once a team's starting lineup is confirmed, about 30 minutes before tip-off,
its starters are used and its inactive list is added to the absences, so run it again close to tip-off. To set a team's absences by hand:

```
python -m nba_predictor.predict --injuries injuries.json   # {"DEN": ["Nikola Jokic"], "MIA": []}
```

Each game in the output file also lists the points, rebounds and assists expected from every player likely to play
10 minutes or more, with a range that should hold about 8 times in 10. Add `--no-players` to skip this and finish sooner.

## How it works

| File | What it does |
| --- | --- |
| `nba_predictor/fetch.py` | Downloads box scores, the schedule and odds from cdn.nba.com |
| `nba_predictor/injuries.py` | Reads the official injury report |
| `nba_predictor/availability.py`, `chances.txt` | Each player's chance of playing, and the likely lineups drawn from it |
| `nba_predictor/lineups.py` | Reads the confirmed starting lineups |
| `nba_predictor/parse.py` | Turns them, and the 2009-2021 team logs in `data/`, into tables |
| `nba_predictor/features.py` | Replays every game in date order to build features known before tip-off |
| `nba_predictor/dataset.py` | Model inputs and the factor groups |
| `nba_predictor/models.py` | All model types behind one interface |
| `nba_predictor/players.py` | Player nodes and teammate links for the player-level models |
| `nba_predictor/player_models.py` | Models that see only the expected players, including a graph network |
| `nba_predictor/minutes.py` | Inputs on each player's role, the situation and the coach, and a first minutes model |
| `nba_predictor/rotations.py` | Predicts the minutes of a whole team at once, used for the player stats |
| `nba_predictor/player_stats.py` | Predicts each player's points, rebounds and assists |
| `nba_predictor/predict.py` | Trains the final blend and predicts a day's games |
| `nba_predictor/league_graph.py` | A graph network over the whole league: players linked to teams, teams linked by past games |
| `nba_predictor/stints.py`, `chemistry.py` | Who was on the floor together, from play-by-play, and ratings built on it |
| `nba_predictor/coaches.py` | Head coaches since 2019-20 |
| `nba_predictor/tracking.py` | Slowly downloads tracking stats (shot types, drives, touches, passing, speed, hustle) from stats.nba.com, for private use on a home computer |
| `experiments/` | Factor study, walk-forward model comparison and other tests |

To rerun the experiments:

```
export OMP_NUM_THREADS=1
python -m experiments.prepare
python -m experiments.factor_study
python -m experiments.compare_models
python -m experiments.availability
python -m experiments.prepare_players
python -m experiments.compare_players
python -m experiments.minutes            # who plays, and for how long
python -m experiments.better_minutes
python -m experiments.rotations          # the whole team's minutes at once; add "train" to rebuild rotations.npz
python -m experiments.player_stats       # points, rebounds and assists, against simple averages
python -m experiments.travel_tenure      # distance from home, road trips, time with the team
python -m experiments.ages               # birth dates and heights are read from Wikidata
python -m experiments.heights
python -m experiments.scoring_shift
python -m experiments.league             # league-wide graph network
python -m experiments.extra_factors      # form, streaks, motivation, shot quality and more
python -m experiments.clean_data         # leaving out or capping unusual training games
python -m experiments.starters
python -m experiments.losses
python -m experiments.combined           # small improvements put together; margin to win chance
python -m experiments.end_to_end         # ratings, decay and minutes learned together by gradient descent
python -m experiments.staged             # minutes, who uses the ball, shots, pace, then a simulated score
python -m experiments.tune 60            # searches the rating settings for 60 minutes
python -m experiments.tuned
python -m experiments.fatigue            # crediting tired teams in past results
python -m experiments.luck               # three-point luck in past results, settled lineups
python -m experiments.stat_weights       # starting the weights of the stats from known values
python -m experiments.long_training      # the neural networks for 100 epochs, about an hour
python -m experiments.sitting_out        # who will sit out, before the injury report
python -m experiments.crowds             # attendance as a stand-in for ticket sales
```

These need extra data. The first two need a file of past lines (see the top of `betting_lines.py`), the next two need
play-by-play, which `python -m nba_predictor.stints` reads slowly, and the last needs past injury reports, from
`python -m experiments.questionable download`:

```
python -m experiments.betting_lines
python -m experiments.confidence
python -m experiments.substitutions
python -m experiments.chemistry_check
python -m experiments.questionable
python -m experiments.morning            # chances of playing from 11 a.m. injury reports; first run it with `download`
python -m experiments.possessions        # needs play-by-play
python -m experiments.open_shots         # needs tracking data, from nba_predictor.tracking
python -m experiments.passing
python -m experiments.pass_network
```

Run the tests with `python -m pytest`. They check that no feature can see a game's own result or anything after it.

## Disclaimer

This repo and its contents are the property of Rohan Pankaj. © Rohan Pankaj 2021

Predictions made by the NBA Predictions Project are for entertainment purposes only. Rohan Pankaj will not be
responsible for any and all losses resultant from the use of this project and/or its derivatives. The software is
provided "as is", without warranty of any kind. See the [License](LICENSE).
