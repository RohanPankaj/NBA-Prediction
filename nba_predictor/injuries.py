"""Reads the NBA's official injury report (a PDF refreshed every 15 minutes)."""
import io
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests
from nba_api.stats.static import teams

URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{}.pdf"
CODES = {t["full_name"].replace(" ", ""): t["abbreviation"] for t in teams.get_teams()} | {"LAClippers": "LAC"}
OUT = {"Out", "Doubtful"}
STATUSES = {"Out", "Doubtful", "Questionable", "Probable", "Available"}


def latest_pdf(date, now=None, look_back_hours=30):
    """Newest report published for a game day, looking back from now (or from late that evening)."""
    et = ZoneInfo("America/New_York")
    t = min(now or datetime.now(et), datetime.fromisoformat(f"{date}T23:00").replace(tzinfo=et))
    t = t.replace(minute=t.minute // 15 * 15, second=0, microsecond=0)
    for _ in range(look_back_hours * 4):
        r = requests.get(URL.format(t.strftime("%Y-%m-%d_%I_%M%p")), timeout=30)
        if r.ok and r.content[:4] == b"%PDF":
            return t, r.content
        t -= timedelta(minutes=15)
    return None, None


def read_rows(pdf):
    """Words grouped by table column, one tuple per text line."""
    import pdfplumber

    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        edges = None
        for page in doc.pages:
            lines = {}
            for w in page.extract_words():
                lines.setdefault(round(w["top"] / 3), []).append(w)
            for _, words in sorted(lines.items()):
                words.sort(key=lambda w: w["x0"])
                text = "".join(w["text"] for w in words)
                if text.startswith("GameDate"):
                    names = ("GameDate", "GameTime", "Matchup", "Team", "PlayerName", "CurrentStatus", "Reason")
                    joined, starts = "", {}
                    for w in words:
                        for n in names:
                            if n.startswith(w["text"]) and n not in starts and len(joined) <= sum(map(len, names[: names.index(n)])):
                                starts[n] = w["x0"]
                                break
                        joined += w["text"]
                    edges = [starts[n] - 4 for n in names]
                    continue
                if edges is None:
                    continue
                cells = [""] * 7
                for w in words:
                    cells[max(i for i, e in enumerate([-1e9, *edges[1:]]) if w["x0"] >= e)] += w["text"]
                yield cells


def parse_report(rows, date):
    """Return ({team: [players out or doubtful]}, teams that have not submitted) for one game day."""
    day = datetime.fromisoformat(date).strftime("%m/%d/%Y")
    out, pending, on_day, team = {}, [], False, None
    for game_date, _, matchup, name, player, status, reason in rows:
        if re.fullmatch(r"\d\d/\d\d/\d{4}", game_date):
            on_day = game_date == day
        if name in CODES:
            team = CODES[name]
            if on_day:
                out.setdefault(team, [])
        if not on_day or team is None:
            continue
        if "NOTYETSUBMITTED" in (player + status + reason).replace(" ", ""):
            out.pop(team, None)
            pending.append(team)
        elif status in OUT and "," in player:
            last, first = player.split(",", 1)
            out[team].append(f"{first} {last}")
    return out, pending


def official(date, now=None):
    published, pdf = latest_pdf(date, now)
    if pdf is None:
        return None, {}, []
    return published, *parse_report(read_rows(pdf), date)
