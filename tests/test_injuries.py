from nba_predictor.injuries import parse_report
from nba_predictor.predict import match_injuries, plain

import pandas as pd

ROWS = [
    ["12/27/2026", "03:30(ET)", "OKC@HOU", "OklahomaCityThunder", "Caruso,Alex", "Out", "Injury"],
    ["", "", "", "", "Holmgren,Chet", "Doubtful", ""],
    ["", "", "", "HoustonRockets", "SmithJr.,Jabari", "Probable", "Injury"],
    ["", "06:00(ET)", "CHA@MIA", "CharlotteHornets", "", "", "NOTYETSUBMITTED"],
    ["12/28/2026", "09:00(ET)", "OKC@DEN", "OklahomaCityThunder", "Dort,Luguentz", "Out", "Rest"],
]


def test_only_the_statuses_of_the_day_count():
    out, pending = parse_report(ROWS, "2026-12-27")
    assert out == {"OKC": {"Alex Caruso": "Out", "Chet Holmgren": "Doubtful"}, "HOU": {"Jabari SmithJr.": "Probable"}}
    assert pending == ["CHA"]


def test_names_match_across_accents_suffixes_and_spacing():
    assert plain("Jaime JaquezJr.") == plain("Jaime Jaquez Jr.")
    assert plain("Luka Dončić") == plain("Luka Doncic")
    players = pd.DataFrame({"team": ["GSW"], "name": ["Jimmy Butler III"], "player_id": [7]})
    assert match_injuries({"GSW": {"Jimmy ButlerIII": "Out", "No One": "Out"}}, players) == ({"GSW": {7: "Out"}}, ["GSW No One"])
