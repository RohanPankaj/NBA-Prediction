"""Automatic search over the settings behind the ratings: how fast they learn, how much they shrink, what carries over a summer.

Each try rebuilds every rating since 2019-20 and scores the daily blend's linear models, walk-forward, on 2021-22 to 2024-25.
Seasons after that are never looked at. Needs optuna. Several copies can run at once: python -m experiments.tune minutes_to_run
"""
import sys
import time
import warnings

import numpy as np
from scipy.special import expit

from experiments.extra_factors import blend_like_daily
from nba_predictor import features, parse, players
from nba_predictor.evaluate import fit_scale
from nba_predictor.fetch import RAW
from nba_predictor.player_models import PlayerData

warnings.filterwarnings("ignore")
TUNED_ON = [2021, 2022, 2023, 2024]
STUDY = RAW / "tuning.log"
F, P = features, players
SPACE = {  # name -> (modules, low, high, log scale)
    "TEAM_RATE": ([F], .02, .12, True), "CARRY": ([F], .2, .95, False), "HOME_ADV_ELO": ([F], 30, 90, False),
    "SHRINK_MIN": ([F, P], 60, 1500, True), "REPL_BOX": ([F, P], -6, 0, False), "EVIDENCE_DECAY": ([F], .95, .998, False),
    "PLAYER_CARRY": ([F], .3, 1, False), "RAPM_RATE": ([F], .008, .12, True), "RAPM_CARRY": ([F], .4, 1, False),
    "REG_LAMBDA": ([F], 3, 60, True), "REG_PRIOR": ([F, P], .1, .7, False), "MINUTES_RATE": ([F], .03, .25, True),
    "RECENT_MINUTES_RATE": ([F], .15, .7, True), "RECENT_MINUTES_SHARE": ([F], 0, 1, False),
    "RATE_MINUTES": ([P], 80, 2000, True), "RATE_DECAY": ([P], .95, .998, False), "RATE_CARRY": ([P], .3, 1, False),
}
SHAPES = {  # how a game's weight falls with its age in days; h is the age at which it counts half
    "exponential": lambda h: lambda age: 0.5 ** (age / h),
    "sigmoid": lambda h: lambda age: 1 / (1 + np.exp((age - h) / (h / 4))),
    "power law": lambda h: lambda age: 1 / (1 + age / h),
    "step": lambda h: lambda age: np.where(age <= h, 1.0, 0.02),
}


def now():
    return {n: getattr(m[0], n) for n, (m, *_) in SPACE.items()} | {"shape": "power law", "half": features.REG_HALF_LIFE}


def apply(settings):
    for n, (modules, *_) in SPACE.items():
        for m in modules:
            setattr(m, n, settings[n])
    features.game_weight = SHAPES[settings["shape"]](settings["half"])


def tables():
    games, teams, lines = parse.load()
    games = games[games.season >= 2019].reset_index(drop=True)
    return games, teams[teams.game_id.isin(games.game_id)], lines[lines.game_id.isin(games.game_id)]


def rebuild(settings, data):
    apply(settings)
    f, _, nodes, edges = players.build_players(*data, starters="actual")
    return PlayerData(f, nodes, edges)


def score(margin, f):
    """Log loss plus half the log of the squared miss, so that both count."""
    y = f.set_index("game_id").margin[margin.index].to_numpy()
    q = np.clip(expit(margin.to_numpy() / fit_scale(margin.to_numpy(), y)), 1e-3, 1 - 1e-3)
    loss = -np.log(np.where(y > 0, q, 1 - q)).mean()
    return loss + .5 * np.log(((y - margin) ** 2).mean()), loss


def study():
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(study_name="ratings", storage=JournalStorage(JournalFileBackend(str(STUDY))), load_if_exists=True,
                               sampler=optuna.samplers.TPESampler(multivariate=True, constant_liar=True, n_startup_trials=25))


def main():
    end = time.time() + 60 * float(sys.argv[1])
    data, s = tables(), study()
    data = tuple(x[x.season <= 2024] if "season" in x else x for x in data)
    data = (data[0], *(x[x.game_id.isin(data[0].game_id)] for x in data[1:]))
    if not s.trials:
        s.enqueue_trial(now())

    def objective(trial):
        c = {n: trial.suggest_float(n, lo, hi, log=log) for n, (_, lo, hi, log) in SPACE.items()}
        c |= {"shape": trial.suggest_categorical("shape", list(SHAPES)), "half": trial.suggest_float("half", 100, 1500, log=True)}
        d = rebuild(c, data)
        value, loss = score(blend_like_daily(d, d, TUNED_ON), d.f)
        trial.set_user_attr("log_loss", loss)
        print(f"{value:.5f} {loss:.5f}", flush=True)
        return value

    while time.time() < end:
        s.optimize(objective, n_trials=1)
    print("start", s.trials[0].value, "best", s.best_value, s.best_params)


if __name__ == "__main__":
    main()
