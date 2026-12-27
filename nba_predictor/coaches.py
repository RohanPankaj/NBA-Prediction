"""Head coaches since 2019-20: (team, first day in charge, coach), from Wikipedia's season pages."""
import pandas as pd

TENURES = """
ATL 2019-07-01 Lloyd Pierce|ATL 2021-03-01 Nate McMillan|ATL 2023-02-21 Joe Prunty|ATL 2023-02-26 Quin Snyder
BKN 2019-07-01 Kenny Atkinson|BKN 2020-03-07 Jacque Vaughn|BKN 2020-09-03 Steve Nash|BKN 2022-11-01 Jacque Vaughn
BKN 2024-02-19 Kevin Ollie|BKN 2024-04-22 Jordi Fernandez
BOS 2019-07-01 Brad Stevens|BOS 2021-06-28 Ime Udoka|BOS 2022-09-22 Joe Mazzulla
CHA 2019-07-01 James Borrego|CHA 2022-06-24 Steve Clifford|CHA 2024-05-09 Charles Lee
CHI 2019-07-01 Jim Boylen|CHI 2020-09-22 Billy Donovan|CHI 2026-06-16 Tiago Splitter
CLE 2019-07-01 John Beilein|CLE 2020-02-19 J.B. Bickerstaff|CLE 2024-06-28 Kenny Atkinson
DAL 2019-07-01 Rick Carlisle|DAL 2021-06-28 Jason Kidd|DAL 2026-06-23 Dusty May
DEN 2019-07-01 Michael Malone|DEN 2025-04-08 David Adelman
DET 2019-07-01 Dwane Casey|DET 2023-06-02 Monty Williams|DET 2024-07-03 J.B. Bickerstaff
GSW 2019-07-01 Steve Kerr|HOU 2019-07-01 Mike D'Antoni|HOU 2020-10-30 Stephen Silas|HOU 2023-04-25 Ime Udoka
IND 2019-07-01 Nate McMillan|IND 2020-10-20 Nate Bjorkgren|IND 2021-06-24 Rick Carlisle
LAC 2019-07-01 Doc Rivers|LAC 2020-10-20 Tyronn Lue
LAL 2019-07-01 Frank Vogel|LAL 2022-06-06 Darvin Ham|LAL 2024-06-24 JJ Redick
MEM 2019-07-01 Taylor Jenkins|MEM 2025-03-28 Tuomas Iisalo|MIA 2019-07-01 Erik Spoelstra
MIL 2019-07-01 Mike Budenholzer|MIL 2023-06-05 Adrian Griffin|MIL 2024-01-23 Joe Prunty|MIL 2024-01-26 Doc Rivers
MIL 2026-04-30 Taylor Jenkins|MIN 2019-07-01 Ryan Saunders|MIN 2021-02-22 Chris Finch
NOP 2019-07-01 Alvin Gentry|NOP 2020-10-22 Stan Van Gundy|NOP 2021-07-22 Willie Green|NOP 2025-11-15 James Borrego
NOP 2026-05-18 Jamahl Mosley|NYK 2019-07-01 David Fizdale|NYK 2019-12-06 Mike Miller|NYK 2020-07-30 Tom Thibodeau
NYK 2025-07-07 Mike Brown|OKC 2019-07-01 Billy Donovan|OKC 2020-11-11 Mark Daigneault
ORL 2019-07-01 Steve Clifford|ORL 2021-07-11 Jamahl Mosley|ORL 2026-06-01 Sean Sweeney
PHI 2019-07-01 Brett Brown|PHI 2020-10-03 Doc Rivers|PHI 2023-06-01 Nick Nurse
PHX 2019-07-01 Monty Williams|PHX 2023-06-06 Frank Vogel|PHX 2024-05-11 Mike Budenholzer|PHX 2025-06-04 Jordan Ott
POR 2019-07-01 Terry Stotts|POR 2021-06-27 Chauncey Billups|POR 2025-10-23 Tiago Splitter|POR 2026-06-23 Micah Nori
SAC 2019-07-01 Luke Walton|SAC 2021-11-21 Alvin Gentry|SAC 2022-05-09 Mike Brown|SAC 2024-12-27 Doug Christie
SAS 2019-07-01 Gregg Popovich|SAS 2024-11-02 Mitch Johnson|TOR 2019-07-01 Nick Nurse|TOR 2023-06-13 Darko Rajakovic
UTA 2019-07-01 Quin Snyder|UTA 2022-06-29 Will Hardy
WAS 2019-07-01 Scott Brooks|WAS 2021-07-17 Wes Unseld Jr.|WAS 2024-01-25 Brian Keefe|WAS 2026-11-28 Adam Caporn
"""


def table():
    rows = [r.split(" ", 2) for r in TENURES.strip().replace("\n", "|").split("|")]
    return pd.DataFrame(rows, columns=["team", "date", "coach"]).assign(date=lambda t: pd.to_datetime(t.date)).sort_values("date")


def attach(df):
    """Add a coach column to a frame with team and date."""
    left = df.reset_index(names="_i").sort_values("date")
    out = pd.merge_asof(left, table(), on="date", by="team")
    return out.set_index("_i").coach.reindex(df.index)
