#!/usr/bin/env python3
"""Standalone tests for nfl/build_td_slate.py (no pytest -- run with
plain python3). The Nov 8 suite (35 tests) was run from a temp location
and never saved; this file re-covers the date/time plumbing added
Nov 14 plus the refresh/merge guarantees it touches.

Run:  python3 nfl/test_td_slate.py
Uses the cached nflverse files in nfl/data/ (no network): injuries and
ESPN lines are stubbed, since they are force-downloaded / live-fetched
by the code under test.
"""
import csv
import json
import math
import os
import sys
import tempfile
from collections import Counter
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_td_slate as B  # noqa: E402
import score_week as S  # noqa: E402

DATA_DIR = os.path.join(HERE, "data")

PASS = FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


# Stub the two live/network inputs: injuries (force-downloaded by
# refresh) and ESPN lines. Everything else reads the cached files.
B.load_injuries = lambda *a, **k: ({}, {})
B.fetch_lines = lambda dates: {}


def build_week10():
    return B.build(2026, 10, DATA_DIR, today=date(2026, 11, 10))[0]


print("== 1. fmt_gametime (24h ET -> 12h) ==")
cases = {
    "20:15": "8:15 PM", "09:30": "9:30 AM", "13:00": "1:00 PM",
    "16:05": "4:05 PM", "16:25": "4:25 PM", "20:20": "8:20 PM",
    "12:00": "12:00 PM", "00:30": "12:30 AM", "11:59": "11:59 AM",
    "8:15 PM": "8:15 PM", " 7:00  PM ": "7:00 PM",
    "": None, None: None, "TBD": None,
}
for raw, want in cases.items():
    got = B.fmt_gametime(raw)
    check(f"fmt_gametime({raw!r}) == {want!r}", got == want, f"got {got!r}")

print("== 2. build() carries date + time ==")
block = build_week10()
games = block["games"]
# One game per unscored Week 10 game in the cached schedule (WAS@NYG
# went final Thu Nov 12, so the cached build has 13, not 14).
week10 = [g for g in B.load_games(DATA_DIR, 2026)
          if int(g["week"]) == 10 and g["game_type"] == "REG"]
want_n = len([g for g in week10 if not g.get("away_score")])
check("build: one game per unscored Week 10 game",
      len(games) == want_n, f"got {len(games)} want {want_n}")
by_key = {(g["away"], g["home"]): g for g in games}
check("build: final WAS@NYG is excluded",
      ("WAS", "NYG") not in by_key, str(sorted(by_key)))
check("build: NE@DET Sun Nov 15, 9:30 AM",
      by_key[("NE", "DET")].get("date") == "2026-11-15"
      and by_key[("NE", "DET")].get("time") == "9:30 AM",
      str(by_key.get(("NE", "DET"))))
check("build: LAC@BAL Mon Nov 16, 8:15 PM",
      by_key[("LAC", "BAL")].get("date") == "2026-11-16"
      and by_key[("LAC", "BAL")].get("time") == "8:15 PM",
      str(by_key.get(("LAC", "BAL"))))
check("build: every game has date and time",
      all(g.get("date") and g.get("time") for g in games),
      str([(g["away"], g["home"], g.get("date"), g.get("time"))
           for g in games if not (g.get("date") and g.get("time"))]))

print("== 3. refresh backfills missing date/time, shares untouched ==")
data = {"nfl": json.loads(json.dumps(block))}
for g in data["nfl"]["games"]:
    g.pop("date", None)
    g.pop("time", None)
before_players = {f"{g['away']}@{g['home']}": g["players"]
                  for g in data["nfl"]["games"]}
changed, summary = B.refresh_slate(data, 2026, DATA_DIR,
                                   today=date(2026, 11, 11))
check("refresh: reports changed (backfill only)",
      changed is True, str(summary["changes"]))
check("refresh: all games backfilled to schedule values",
      all(g.get("date") and g.get("time") for g in data["nfl"]["games"])
      and data["nfl"]["games"][0].get("date")
      == block["games"][0].get("date")
      and data["nfl"]["games"][0].get("time")
      == block["games"][0].get("time"),
      str([(g["away"], g["home"], g.get("date"), g.get("time"))
           for g in data["nfl"]["games"][:2]]))
check("refresh: no player list moved during backfill",
      all(data["nfl"]["games"][i]["players"]
          == before_players[f"{g['away']}@{g['home']}"]
          for i, g in enumerate(data["nfl"]["games"])),
      "a share/list moved")

print("== 4. refresh preserves date/time through a player change ==")
data2 = {"nfl": json.loads(json.dumps(block))}
first = data2["nfl"]["games"][0]  # earliest unscored Week 10 game
first_date, first_time = first.get("date"), first.get("time")
out_name = first["players"][0]["n"]  # top away player
kept_before = {p["n"]: p["sh"] for p in first["players"][1:]
               if p["s"] == "away"}
B.load_injuries = lambda *a, **k: ({B.nk(out_name): out_name}, {})
changed2, summary2 = B.refresh_slate(data2, 2026, DATA_DIR,
                                     today=date(2026, 11, 11))
B.load_injuries = lambda *a, **k: ({}, {})
g0 = data2["nfl"]["games"][0]
check("refresh: Out player dropped",
      all(B.strip_q(p["n"]) != B.strip_q(out_name)
          for p in g0["players"]),
      f"{out_name} still in {[p['n'] for p in g0['players']]}")
check("refresh: date/time preserved through the drop",
      g0.get("date") == first_date and g0.get("time") == first_time,
      str((g0.get("date"), g0.get("time"))))
check("refresh: kept players' shares unchanged",
      all(g0["players"][i]["sh"] == kept_before.get(p["n"])
          for i, p in enumerate(g0["players"])
          if p["s"] == "away" and p["n"] in kept_before),
      str([(p["n"], p["sh"]) for p in g0["players"] if p["s"] == "away"]))

print("== 5. merge_into preserves date/time, track, basketball keys ==")
tmp = tempfile.mkdtemp()
dj = os.path.join(tmp, "data.json")
json.dump({"slate": {"date": "2026-11-11", "games": []},
           "nfl": {"week": 10, "track": {"weeks": [{"week": 9}]},
                   "as_of": "2026-11-10"}},
          open(dj, "w"))
merged = B.merge_into_data_json(dj, block)
back = json.load(open(dj))
check("merge: games carry date/time",
      back["nfl"]["games"][0].get("date") == block["games"][0].get("date")
      and back["nfl"]["games"][0].get("time")
      == block["games"][0].get("time"),
      str(back["nfl"]["games"][0]))
check("merge: nfl.track preserved",
      back["nfl"].get("track") == {"weeks": [{"week": 9}]},
      str(back["nfl"].get("track")))
check("merge: basketball keys untouched",
      back.get("slate") == {"date": "2026-11-11", "games": []},
      str(back.get("slate")))

print("== 6. Anytime TD block (Poisson) ==")
# Hand-computed: P = 1 - exp(-lam * sh/100).
for lam, sh, want in [(2.5, 20, 0.3935), (2.0, 10, 0.1813),
                      (2.5, 45, 0.6753), (3.0, 30, 0.5934)]:
    got = B.anytime_prob(lam, sh)
    check(f"anytime_prob({lam}, {sh}) == {want}", got == want, f"got {got}")
check("anytime_prob(0, 20) == 0.0", B.anytime_prob(0, 20) == 0.0)
check("anytime_prob(2.5, 0) == 0.0", B.anytime_prob(2.5, 0) == 0.0)

at = block["anytime"]
check("build: anytime block week/season/as_of match First TD",
      at["week"] == 10 and at["season"] == 2026
      and at["as_of"] == "2026-11-10",
      str({k: at.get(k) for k in ("week", "season", "as_of")}))
check("build: anytime has one game per First TD game",
      len(at["games"]) == len(block["games"]),
      f"got {len(at['games'])}")
ft_by_key = {(g["away"], g["home"]): g for g in block["games"]}
at_ok = True
for g in at["games"]:
    ft = ft_by_key.get((g["away"], g["home"]))
    if ft is None or g.get("date") != ft.get("date") \
            or g.get("time") != ft.get("time"):
        at_ok = False
    if [p["n"] for p in g["players"]] != [p["n"] for p in ft["players"]]:
        at_ok = False
    if [p["sh"] for p in g["players"]] != [p["sh"] for p in ft["players"]]:
        at_ok = False
    if not all(0 < p.get("p", 0) < 1 for p in g["players"]):
        at_ok = False
check("build: anytime mirrors First TD games/players/shares, 0<p<1",
      at_ok, "mismatch in games, players, shares, or p range")

# Independent lam check: recompute team TD rates straight from the
# cached PBP + schedule (no builder helpers) and verify one player's p.
games_rows = B.load_games(DATA_DIR, 2026)
completed = [g for g in games_rows if g.get("away_score") not in ("", None)]
gp = Counter()
for g in completed:
    gp[g["away_team"]] += 1
    gp[g["home_team"]] += 1
completed_ids = {g["game_id"] for g in completed}
pbp_rows = B.load_pbp(DATA_DIR, 2026)
team_tds = Counter()
for r in pbp_rows:
    if r["game_id"] in completed_ids and r.get("touchdown") in ("1", "1.0") \
            and r.get("td_team") == r.get("posteam") \
            and (r.get("rush_touchdown") in ("1", "1.0")
                 or r.get("pass_touchdown") in ("1", "1.0")):
        team_tds[r["td_team"]] += 1
lam_league_ind = sum(team_tds.values()) / sum(gp.values())
g0 = at["games"][0]
p0 = g0["players"][0]
team0 = g0["away"] if p0["s"] == "away" else g0["home"]
lam0 = (team_tds[team0] + 5 * lam_league_ind) / (gp[team0] + 5)
want_p = round(1 - math.exp(-lam0 * p0["sh"] / 100.0), 4)
check("build: first anytime p matches independent lam recompute",
      p0["p"] == want_p,
      f"got {p0['p']} want {want_p} (lam {lam0:.4f})")

print("== 7. refresh leaves anytime untouched; merge preserves it ==")
data3 = {"nfl": json.loads(json.dumps(block))}
for g in data3["nfl"]["games"]:
    g.pop("date", None)
    g.pop("time", None)
at_before = json.loads(json.dumps(data3["nfl"]["anytime"]))
changed3, summary3 = B.refresh_slate(data3, 2026, DATA_DIR,
                                     today=date(2026, 11, 11))
check("refresh: anytime block untouched by refresh",
      data3["nfl"]["anytime"] == at_before, "anytime changed")

# Same data, but drop the top away player of the first game: the
# anytime list for that side must mirror the drop (Nov 15 fix --
# a refresh used to leave the dropped player on the Anytime tab).
data4 = {"nfl": json.loads(json.dumps(block))}
g4 = data4["nfl"]["games"][0]
drop_name = g4["players"][0]["n"]
B.load_injuries = lambda *a, **k: ({B.nk(drop_name): drop_name}, {})
changed4, summary4 = B.refresh_slate(data4, 2026, DATA_DIR,
                                      today=date(2026, 11, 11))
B.load_injuries = lambda *a, **k: ({}, {})
at4 = next(g for g in data4["nfl"]["anytime"]["games"]
           if g["away"] == g4["away"] and g["home"] == g4["home"])
check("refresh: anytime mirrors a First TD drop",
      all(B.strip_q(p["n"]) != B.strip_q(drop_name)
          for p in at4["players"])
      and [B.strip_q(p["n"]) for p in at4["players"]]
      == [B.strip_q(p["n"]) for p in g4["players"]]
      and [p["sh"] for p in at4["players"]]
      == [p["sh"] for p in g4["players"]],
      f"dropped {drop_name}; anytime={[p['n'] for p in at4['players']]}")
check("refresh: anytime p stays in range after the mirror",
      all(0 < p.get("p", 0) < 1 for p in at4["players"]),
      str([(p["n"], p["p"]) for p in at4["players"]]))

tmp2 = tempfile.mkdtemp()
dj2 = os.path.join(tmp2, "data.json")
json.dump({"slate": {"date": "2026-11-11", "games": []},
           "nfl": {"week": 10, "track": {"weeks": [{"week": 9}]},
                   "atrack": {"weeks": []}, "as_of": "2026-11-10"}},
          open(dj2, "w"))
B.merge_into_data_json(dj2, block)
back2 = json.load(open(dj2))
check("merge: anytime block lands in nfl.anytime",
      back2["nfl"].get("anytime", {}).get("games", [{}])[0].get("date")
      == block["games"][0].get("date")
      and len(back2["nfl"]["anytime"]["games"]) == len(block["games"]),
      str(back2["nfl"].get("anytime", {}).keys()))
check("merge: nfl.atrack preserved",
      back2["nfl"].get("atrack") == {"weeks": []},
      str(back2["nfl"].get("atrack")))
block_noat = {k: v for k, v in block.items() if k != "anytime"}
B.merge_into_data_json(dj2, block_noat)
back3 = json.load(open(dj2))
check("merge: stored anytime preserved when block lacks it",
      back3["nfl"].get("anytime", {}).get("games", [{}])[0].get("date")
      == block["games"][0].get("date"),
      str(back3["nfl"].get("anytime")))

print("== 8. anytime scoring vs cached Week 8 PBP ==")
# The cached files run through Week 8 (Nov 10 download); Week 9 is
# only 1 game final, so Week 8 is the scorable week. The Week 8 slate
# built here uses post-Week-8 stats (lookahead) -- fine for a
# machinery test, never for real predictions.
w8_block, _w8_meta = B.build(2026, 8, DATA_DIR, today=date(2026, 11, 10))
w8_at = w8_block["anytime"]
players = B.load_players(DATA_DIR)
entry8, summary8 = S.score_anytime(w8_at, pbp_rows, games_rows, 2026,
                                   players)
w8_ids = {g["game_id"] for g in games_rows
          if int(g["week"]) == 8 and g["game_type"] == "REG"
          and g.get("away_score") not in ("", None)}
scored_ids = set()
for r in pbp_rows:
    if r["game_id"] in w8_ids and r.get("touchdown") in ("1", "1.0") \
            and r.get("td_team") == r.get("posteam") \
            and (r.get("rush_touchdown") in ("1", "1.0")
                 or r.get("pass_touchdown") in ("1", "1.0")):
        scored_ids.add(r["game_id"])
check("scoring: Week 8 anytime scores every game with an off TD",
      entry8 is not None and len(entry8["games"]) == len(scored_ids),
      f"scored {len(entry8['games']) if entry8 else 0} "
      f"want {len(scored_ids)}")
if entry8:
    g8 = entry8["games"][0]
    check("scoring: pred is the top-p player, p sorted desc",
          g8["pred"] == g8["p"][0][0] and g8["pred_p"] == g8["p"][0][2]
          and all(g8["p"][i][2] >= g8["p"][i + 1][2]
                  for i in range(len(g8["p"]) - 1)),
          str(g8["p"][:3]))
    check("scoring: hit matches pred-in-act",
          g8["hit"] == (S.nk(g8["pred"])
                        in {S.nk(a) for a in g8["act"]}),
          f"pred {g8['pred']} act {g8['act']} hit {g8['hit']}")
    check("scoring: act is a non-empty list of scorer names",
          isinstance(g8["act"], list) and len(g8["act"]) >= 1
          and all(isinstance(a, str) and a for a in g8["act"]),
          str(g8["act"]))
    entry8b, _ = S.score_anytime(w8_at, pbp_rows, games_rows, 2026,
                                 players)
    check("scoring: idempotent (same entry on re-score)",
          entry8b == entry8, "entries differ")

print("== 9. load_injuries: Out from the latest report row (Nov 15) ==")
# The file stubs B.load_injuries above; restore the real one for this
# section (reload is safe: the module is defs + constants only).
import importlib
importlib.reload(B)
real_load_injuries = B.load_injuries
inj_dir = tempfile.mkdtemp()
inj_rows = [
    # Lamar Jackson: Out in Week 9 (thumb), no Week 10 row at all --
    # the IR case. Must be Out for Week 10.
    ("2026", "8", "Lamar Jackson", "", "Full Participation in Practice", ""),
    ("2026", "9", "Lamar Jackson", "Out", "Did Not Participate In Practice", "Thumb"),
    # Jeremiyah Love: Out Weeks 6-7, full participation Week 8 --
    # comeback confirmed by the later row. Must NOT be Out.
    ("2026", "6", "Jeremiyah Love", "Out", "Did Not Participate In Practice", "Ankle"),
    ("2026", "7", "Jeremiyah Love", "Out", "Did Not Participate In Practice", "Ankle"),
    ("2026", "8", "Jeremiyah Love", "", "Full Participation in Practice", ""),
    # Out in the current week: Out, as before.
    ("2026", "10", "Test Out Now", "Out", "Did Not Participate In Practice", "Knee"),
    # Questionable this week: Q mark, not Out.
    ("2026", "10", "Test Q Now", "Questionable", "Limited Participation in Practice", "Hamstring"),
    # Questionable last week only: Q is current-week only.
    ("2026", "9", "Test Q Last Week", "Questionable", "Limited Participation in Practice", "Ankle"),
    # Doubtful this week: Q mark, not Out.
    ("2026", "10", "Test Doubtful Now", "Doubtful", "Did Not Participate In Practice", "Shoulder"),
    # Out last week, Questionable this week: on the report and not
    # Out -- comeback confirmed by the Q row.
    ("2026", "9", "Test Out Then Q", "Out", "Did Not Participate In Practice", "Groin"),
    ("2026", "10", "Test Out Then Q", "Questionable", "Limited Participation in Practice", "Groin"),
]
for i in range(12):  # filler so the file clears download()'s 1000-byte cache bar
    inj_rows.append(("2026", str(1 + i % 10), f"Filler Player {i:02d}", "",
                     "Full Participation in Practice", ""))
with open(os.path.join(inj_dir, "injuries_2026.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["season", "week", "full_name", "report_status",
                "practice_status", "report_primary_injury"])
    w.writerows(inj_rows)
out10, q10 = real_load_injuries(inj_dir, 2026, 10)
check("injuries: Lamar (Out wk9, no wk10 row) is Out",
      B.nk("Lamar Jackson") in out10, str(sorted(out10)))
check("injuries: Love (Out wk6-7, full wk8) is NOT Out",
      B.nk("Jeremiyah Love") not in out10, str(sorted(out10)))
check("injuries: current-week Out is Out",
      B.nk("Test Out Now") in out10, str(sorted(out10)))
check("injuries: current-week Questionable is Q, not Out",
      B.nk("Test Q Now") in q10 and B.nk("Test Q Now") not in out10,
      f"out={sorted(out10)} q={sorted(q10)}")
check("injuries: last-week Questionable is NOT Q this week",
      B.nk("Test Q Last Week") not in q10
      and B.nk("Test Q Last Week") not in out10,
      f"q={sorted(q10)}")
check("injuries: current-week Doubtful is Q, not Out",
      B.nk("Test Doubtful Now") in q10
      and B.nk("Test Doubtful Now") not in out10,
      f"q={sorted(q10)}")
check("injuries: Out then Questionable is Q, not Out",
      B.nk("Test Out Then Q") in q10
      and B.nk("Test Out Then Q") not in out10,
      f"out={sorted(out10)} q={sorted(q10)}")
out9, q9 = real_load_injuries(inj_dir, 2026, 9)
check("injuries: week cap -- wk10 rows ignored for week 9",
      B.nk("Test Out Then Q") in out9
      and B.nk("Lamar Jackson") in out9
      and B.nk("Test Q Last Week") in q9,
      f"out9={sorted(out9)} q9={sorted(q9)}")

print("== 10. Early-drive usage (improvement #1) ==")


def _pbp_row(gid, drive, team, pt, rusher="", receiver="", passer="",
             td="", yl="50"):
    return {"game_id": gid, "drive": str(drive), "posteam": team,
            "defteam": "OPP", "play_type": pt,
            "rusher_player_name": rusher,
            "receiver_player_name": receiver,
            "passer_player_name": passer, "qb_kneel": "",
            "touchdown": td, "rush_touchdown": "",
            "pass_touchdown": "", "yardline_100": yl,
            "two_point_attempt": "", "td_team": "",
            "td_player_name": ""}


# One completed game: A drives 1, 3, 5, 7, 9; B drives 2, 4, 6, 8.
# RB1 touches: drive 1 x2, drive 3 x1, drive 5 x1, drive 9 x1 (drive 9
# is A's 5th drive, outside the first four). WR1: drive 1 x1.
_rows = [
    _pbp_row("G1", 1, "ARI", "run", rusher="J.Love"),
    _pbp_row("G1", 1, "ARI", "pass", receiver="M.Harrison",
             passer="J.Brissett"),
    _pbp_row("G1", 1, "ARI", "run", rusher="J.Love"),
    _pbp_row("G1", 2, "LAC", "run", rusher="K.Williams"),
    _pbp_row("G1", 3, "ARI", "run", rusher="J.Love"),
    _pbp_row("G1", 5, "ARI", "pass", receiver="J.Love",
             passer="J.Brissett"),
    _pbp_row("G1", 7, "ARI", "run", rusher="T.Allgeier"),
    _pbp_row("G1", 9, "ARI", "run", rusher="J.Love"),
]
_facts = {"G1": {"first_any_off": None, "first_off_team": None,
                 "first_off_scorer": None}}
_st = B.compute_player_stats(_rows, {"G1"}, _facts)
check("early-drive: d1 counts only the team's first drive",
      _st["d1_touches"][("ARI", "J.Love")] == 2
      and _st["d1_touches"][("ARI", "M.Harrison")] == 1
      and _st["team_d1"]["ARI"] == 3, str(dict(_st["d1_touches"])))
check("early-drive: d4 counts the first four drives, not the fifth",
      _st["d4_touches"][("ARI", "J.Love")] == 4
      and _st["team_d4"]["ARI"] == 6, str(dict(_st["d4_touches"])))
# rank_team_players: a player whose early-drive share (0.35 shrunk)
# beats his red-zone share (0.10) gets a higher model share than the
# old 0.5*td + 0.5*rz formula would give (adj 6.7 -> ~11.4 with the
# Nov 29 weights 0.335/0.335/0.33).
_by_team = {(B.nk("J.Love"), "ARI"): ("Jeremiyah Love", "RB", "Jeremiyah"),
            (B.nk("M.Harrison"), "ARI"): ("Marvin Harrison", "WR", "Marvin")}
_stats = {
    "off_tds": Counter({("ARI", "J.Love"): 2}),
    "rz_touches": Counter({("ARI", "J.Love"): 10}),
    "team_off_tds": Counter({"ARI": 20}),
    "team_rz": Counter({"ARI": 100}),
    "played": {("ARI", "J.Love"): {f"G{i}" for i in range(10)}},
    "first_td_count": Counter(),
    "d1_touches": Counter({("ARI", "J.Love"): 20}),
    "d4_touches": Counter({("ARI", "J.Love"): 40}),
    "team_d1": Counter({"ARI": 60}),
    "team_d4": Counter({"ARI": 100}),
}
_players, _w, _u = B.rank_team_players("ARI", "away", _stats, _by_team,
                                       {}, {}, {})
check("early-drive: early usage lifts the share above the old formula",
      len(_players) == 1 and 10.0 < _players[0]["sh"] < 11.5
      and _players[0]["d1"] == 20 and _players[0]["d4"] == 40,
      str(_players))
# Real-data sanity: week-10 build carries d1/d4 on every player and
# the early-drive totals are in the plausible range (5-6 touches per
# first drive, ~22 per team per first four drives).
_all = [p for g in block["games"] for p in g["players"]]
check("early-drive: built slate players carry d1/d4 fields",
      all("d1" in p and "d4" in p for p in _all)
      and all(p["d4"] >= p["d1"] for p in _all),
      str(_all[:2]))

print("== 11. Value-weighted red zone + QB goal line (improvement #5) ==")


def _pbp_row_rz(gid, drive, team, pt, rusher="", receiver="", passer="",
                td="", yl="50", gtg=""):
    row = _pbp_row(gid, drive, team, pt, rusher=rusher, receiver=receiver,
                   passer=passer, td=td, yl=yl)
    row["goal_to_go"] = gtg
    return row


# Two rushers, identical TDs/trials: A touches only at yl 15 (value
# 0.091 each), B only at yl 3 (0.404 each). Value-weighting must rank B
# far above A; the flat count would tie them.
_rz_rows = (
    [_pbp_row_rz("G2", 1, "ARI", "run", rusher="J.Love", yl="15")
     for _ in range(10)]
    + [_pbp_row_rz("G2", 1, "ARI", "run", rusher="T.Allgeier", yl="3")
       for _ in range(10)]
    + [_pbp_row_rz("G2", 2, "ARI", "run", rusher="J.Brissett", yl="3",
                   gtg="1")]
)
_rz_facts = {"G2": {"first_any_off": None, "first_off_team": None,
                    "first_off_scorer": None}}
_rz_pos = {("ARI", B.nk("J.Brissett")): "QB",
           ("ARI", B.nk("J.Love")): "RB",
           ("ARI", B.nk("T.Allgeier")): "RB"}
_rz_st = B.compute_player_stats(_rz_rows, {"G2"}, _rz_facts, _rz_pos)
check("red-zone: zone values sum per player (15yd=0.091, 3yd=0.404)",
      abs(_rz_st["rz_value"][("ARI", "J.Love")] - 0.91) < 1e-9
      and abs(_rz_st["rz_value"][("ARI", "T.Allgeier")] - 4.04) < 1e-9,
      str(dict(_rz_st["rz_value"])))
check("red-zone: QB goal-line rush valued 0.493, counted separately",
      abs(_rz_st["rz_value"][("ARI", "J.Brissett")] - 0.493) < 1e-9
      and _rz_st["qb_gl_rush"][("ARI", "J.Brissett")] == 1
      and _rz_st["gtg_touches"][("ARI", "J.Brissett")] == 1,
      str(dict(_rz_st["rz_value"])))
check("red-zone: rz10/rz5 split counts are disjoint",
      _rz_st["rz10_touches"].get(("ARI", "J.Love"), 0) == 0
      and _rz_st["rz5_touches"][("ARI", "T.Allgeier")] == 10
      and _rz_st["rz5_touches"].get(("ARI", "J.Love"), 0) == 0)
check("red-zone: no positions map -> no QB split (values still counted)",
      B.compute_player_stats(_rz_rows, {"G2"}, _rz_facts)
      ["rz_value"][("ARI", "J.Brissett")] == 0.404)
_by_team5 = {(B.nk("J.Love"), "ARI"): ("Jeremiyah Love", "RB", "Jeremiyah"),
             (B.nk("T.Allgeier"), "ARI"): ("Tyler Allgeier", "RB", "Tyler"),
             (B.nk("J.Brissett"), "ARI"): ("Jacoby Brissett", "QB", "Jacoby")}
_stats5 = {
    "off_tds": Counter({("ARI", "J.Love"): 2, ("ARI", "T.Allgeier"): 2}),
    "rz_touches": Counter({("ARI", "J.Love"): 10,
                           ("ARI", "T.Allgeier"): 10}),
    "team_off_tds": Counter({"ARI": 20}),
    "team_rz": Counter({"ARI": 100}),
    "played": {("ARI", "J.Love"): {f"G{i}" for i in range(10)},
               ("ARI", "T.Allgeier"): {f"G{i}" for i in range(10)}},
    "first_td_count": Counter(),
    "d1_touches": Counter(), "d4_touches": Counter(),
    "team_d1": Counter(), "team_d4": Counter(),
    "rz_value": Counter({("ARI", "J.Love"): 0.91,
                         ("ARI", "T.Allgeier"): 4.04}),
    "team_rz_value": Counter({"ARI": 4.95}),
    "rz10_touches": Counter(), "rz5_touches": Counter(),
    "gtg_touches": Counter(), "qb_gl_rush": Counter(),
}
_players5, _w5, _u5 = B.rank_team_players("ARI", "away", _stats5, _by_team5,
                                          {}, {}, {})
check("red-zone: inside-5 player outranks 15-yard player on equal TDs",
      len(_players5) == 2
      and _players5[0]["n"] == "Tyler Allgeier"
      and _players5[1]["n"] == "Jeremiyah Love"
      and _players5[0]["sh"] > 2 * _players5[1]["sh"],
      str(_players5))
check("red-zone: rank falls back to flat counts without value counters",
      B.rank_team_players("ARI", "away",
                          {k: v for k, v in _stats5.items()
                           if k not in ("rz_value", "team_rz_value",
                                        "rz10_touches", "rz5_touches",
                                        "gtg_touches", "qb_gl_rush")},
                          _by_team5, {}, {}, {})[0][0]["sh"]
      == B.rank_team_players("ARI", "away",
                             {k: v for k, v in _stats5.items()
                              if k not in ("rz_value", "team_rz_value",
                                           "rz10_touches", "rz5_touches",
                                           "gtg_touches", "qb_gl_rush")},
                             _by_team5, {}, {}, {})[0][1]["sh"])
# Real-data sanity: the built week-10 slate carries the split fields
# and an explicit dst_share (fitted, ~0.02 — not the 5% research
# figure: only 1 return first-TD in 137 games).
check("red-zone: built slate players carry rz10/rz5/gtg/qb_gl",
      all("rz10" in p and "rz5" in p and "gtg" in p and "qb_gl" in p
          for p in _all),
      str(_all[:2]))
check("red-zone: built slate has explicit dst_share ~0.02",
      "dst_share" in block and 0.0 <= block["dst_share"] <= 0.05
      and abs(block["dst_share"] - (1 - block["poff"])) < 1e-9,
      str({k: block.get(k) for k in ("poff", "dst_share")}))

print("== 12. Team records on By game headers (Nov 19) ==")
check("records: fmt_record hides a zero tie",
      B.fmt_record(7, 9) == "7-9" and B.fmt_record(7, 9, 0) == "7-9",
      str((B.fmt_record(7, 9), B.fmt_record(7, 9, 0))))
check("records: fmt_record shows a nonzero tie",
      B.fmt_record(7, 9, 1) == "7-9-1", B.fmt_record(7, 9, 1))
_rows = [
    {"game_type": "REG", "week": "1", "gameday": "2026-09-10",
     "away_team": "AAA", "away_score": "21",
     "home_team": "BBB", "home_score": "17"},
    {"game_type": "REG", "week": "1", "gameday": "2026-09-13",
     "away_team": "BBB", "away_score": "10",
     "home_team": "AAA", "home_score": "10"},  # tie
    {"game_type": "PRE", "week": "0", "gameday": "2026-08-20",
     "away_team": "AAA", "away_score": "30",
     "home_team": "BBB", "home_score": "0"},  # preseason: ignored
    {"game_type": "REG", "week": "2", "gameday": "2026-09-20",
     "away_team": "AAA", "away_score": "",
     "home_team": "CCC", "home_score": ""},  # unscored: ignored
    {"game_type": "REG", "week": "2", "gameday": "2026-09-21",
     "away_team": "CCC", "away_score": "14",
     "home_team": "AAA", "home_score": "28"},
]
check("records: fixture W/L/T + tie, preseason + unscored ignored",
      B.team_records(_rows, through="2026-09-21")
      == {"AAA": "2-0-1", "BBB": "0-1-1", "CCC": "0-1"},
      str(B.team_records(_rows, through="2026-09-21")))
check("records: through-date cutoff excludes later games",
      B.team_records(_rows, through="2026-09-20")
      == {"AAA": "1-0-1", "BBB": "0-1-1"},
      str(B.team_records(_rows, through="2026-09-20")))
check("records: no through date counts every completed game",
      B.team_records(_rows) == {"AAA": "2-0-1", "BBB": "0-1-1",
                                 "CCC": "0-1"},
      str(B.team_records(_rows)))
# Built-slate check: Week 10 build (today 2026-11-10, cached schedule).
# Records come from the same games.csv the build loads; spot values
# below are read off that file through 2026-11-10.
_bygame = {(g["away"], g["home"]): g for g in block["games"]}
check("records: every First TD game carries awayRec/homeRec",
      all(g.get("awayRec") and g.get("homeRec") for g in block["games"]),
      str([(g["away"], g["home"], g.get("awayRec"), g.get("homeRec"))
           for g in block["games"]
           if not (g.get("awayRec") and g.get("homeRec"))]))
check("records: NE@DET is 5-4 @ 6-2 through 2026-11-10",
      _bygame.get(("NE", "DET"), {}).get("awayRec") == "5-4"
      and _bygame.get(("NE", "DET"), {}).get("homeRec") == "6-2",
      str(_bygame.get(("NE", "DET"))))
check("records: every Anytime TD game carries the same records",
      all(g.get("awayRec") and g.get("homeRec")
          for g in block["anytime"]["games"])
      and all(block["anytime"]["games"][i].get("awayRec")
              == block["games"][i].get("awayRec")
              and block["anytime"]["games"][i].get("homeRec")
              == block["games"][i].get("homeRec")
              for i in range(len(block["games"]))),
      str([(g["away"], g["home"], g.get("awayRec"), g.get("homeRec"))
           for g in block["anytime"]["games"][:2]]))
_recs10 = B.team_records(B.load_games(DATA_DIR, 2026),
                         through="2026-11-10")
check("records: every slate record matches an independent recompute "
      "(BUF 7-1)",
      _recs10.get("BUF") == "7-1"
      and all(g.get("awayRec") == _recs10.get(g["away"])
              and g.get("homeRec") == _recs10.get(g["home"])
              for g in block["games"]),
      str({k: _recs10.get(k) for k in ("BUF", "NE", "DET")}))

print("== 13. Matchup team prob + spread line (improvement #2) ==")
check("parse_spread: favorite form, home favorite -> negative",
      B.parse_spread("CIN -3, total 52.5", "DET", "CIN") == -3.0,
      str(B.parse_spread("CIN -3, total 52.5", "DET", "CIN")))
check("parse_spread: favorite form, away favorite -> positive",
      B.parse_spread("CIN -3, total 52.5", "CIN", "DET") == 3.0,
      str(B.parse_spread("CIN -3, total 52.5", "CIN", "DET")))
check("parse_spread: spread form passes through",
      B.parse_spread("spread -3, total 52.5", "DET", "CIN") == -3.0
      and B.parse_spread("spread 2.5, total 48", "DET", "CIN") == 2.5,
      str(B.parse_spread("spread 2.5, total 48", "DET", "CIN")))
check("parse_spread: half point + no spread -> None",
      B.parse_spread("CIN -3.5, total 48", "DET", "CIN") == -3.5
      and B.parse_spread("total 48", "DET", "CIN") is None
      and B.parse_spread("", "DET", "CIN") is None
      and B.parse_spread(None, "DET", "CIN") is None)
check("line_first_td_prob: -7/-3/0/+3 map to 0.619/0.553/0.5/0.447",
      abs(B.line_first_td_prob(-7) - 0.6188) < 1e-4
      and abs(B.line_first_td_prob(-3) - 0.5528) < 1e-4
      and B.line_first_td_prob(0) == 0.5
      and abs(B.line_first_td_prob(3) - 0.4472) < 1e-4,
      str([B.line_first_td_prob(s) for s in (-7, -3, 0, 3)]))
# Synthetic matchup: A scores 0.30 TD/drive, B 0.10; both allow the
# league 0.20; A converts in the red zone (40/50 trips), B does not
# (10/50), and the RZ-allowed rates mirror that. The race must favor
# A outright and be exactly 0.5 when the sides are identical.
_m = {
    "AAA": {"drives": 100, "off_tds": 30, "def_drives": 100,
            "def_tds": 20, "rz_trips": 50, "rz_tds": 40,
            "rz_trips_faced": 50, "rz_tds_allowed": 10},
    "BBB": {"drives": 100, "off_tds": 10, "def_drives": 100,
            "def_tds": 20, "rz_trips": 50, "rz_tds": 10,
            "rz_trips_faced": 50, "rz_tds_allowed": 40},
}
check("matchup: strong offense vs weak offense favors the strong side",
      B.matchup_team_prob("AAA", "BBB", _m) > 0.5
      and B.matchup_team_prob("BBB", "AAA", _m) < 0.5,
      str((B.matchup_team_prob("AAA", "BBB", _m),
           B.matchup_team_prob("BBB", "AAA", _m))))
check("matchup: identical teams race at exactly 0.5",
      B.matchup_team_prob("AAA", "AAA", _m) == 0.5)
check("matchup: no data at all -> 0.5",
      B.matchup_team_prob("AAA", "BBB", {}) == 0.5)
check("matchup: RZ factor matters (rz_exp 0 vs 1 differ)",
      B.matchup_team_prob("AAA", "BBB", _m, rz_exp=0.0)
      != B.matchup_team_prob("AAA", "BBB", _m, rz_exp=1.0))
# w_raw=1 with no matchup/line reproduces the old log5 + home shift.
_rA, _rH = 0.6111, 0.5000
_old = round(100 * _rA * (1 - _rH)
             / (_rA * (1 - _rH) + _rH * (1 - _rA)), 1)
_hp = (100 - _old) / 100
_hp = 1 / (1 + math.exp(-(math.log(_hp / (1 - _hp)) + B.HOME_LOGIT)))
_old = round(100 * (1 - _hp), 1)
check("team prob: w_raw=1, no matchup/line == old log5 + home shift",
      B.team_first_td_prob("AAA", "BBB", _rA, _rH, w_raw=1.0) == _old,
      f"got {B.team_first_td_prob('AAA', 'BBB', _rA, _rH, w_raw=1.0)} "
      f"want {_old}")
# IND case (Nov 29): raw rate 0.65 vs 0.474 says home 76.7%; the
# matchup race has them ~even, so the blend must pull IND down.
_m_ind = {
    "NYG": {"drives": 104, "off_tds": 21, "def_drives": 105,
            "def_tds": 24, "rz_trips": 29, "rz_tds": 17,
            "rz_trips_faced": 27, "rz_tds_allowed": 16},
    "IND": {"drives": 115, "off_tds": 19, "def_drives": 113,
            "def_tds": 27, "rz_trips": 29, "rz_tds": 16,
            "rz_trips_faced": 37, "rz_tds_allowed": 16},
}
_old_ind = B.team_first_td_prob("NYG", "IND", 0.474, 0.650, w_raw=1.0)
_new_ind = B.team_first_td_prob("NYG", "IND", 0.474, 0.650,
                                matchup=_m_ind)
check("team prob: IND 8/10 raw rate pulled down by weak matchup "
      "(76.7 -> ~64.8)",
      _old_ind == 23.3 and 33.0 < _new_ind < 37.0,
      f"old {_old_ind} new {_new_ind}")
check("team prob: a -3 home favorite line moves the prob toward home",
      B.team_first_td_prob("AAA", "BBB", 0.5, 0.5, line="BBB -3, total 48")
      < B.team_first_td_prob("AAA", "BBB", 0.5, 0.5),
      str((B.team_first_td_prob("AAA", "BBB", 0.5, 0.5,
                                line="BBB -3, total 48"),
           B.team_first_td_prob("AAA", "BBB", 0.5, 0.5))))
# Real-data sanity: the built week-10 slate carries matchup-blended
# team probs (all in range) and the note names the new formula.
check("team prob: built slate awayFirstTD all in (0, 100), note names "
      "the matchup race",
      all(0 < g["awayFirstTD"] < 100 for g in block["games"])
      and "matchup race" in block.get("note", ""),
      str(block.get("note", "")[:120]))

print("== 14. Drive-1 share (improvement #3) ==")
# Two players, identical TDs / red-zone / first-4-drive usage: only
# the drive-1 touches differ (A 30 of 60, B 0). d1_share A = 0.4,
# B = 0.025; usage A 0.2828 vs B 0.1590 -> sh ~12.8 vs ~8.6.
_stats_d1 = {
    "off_tds": Counter({("ARI", "J.Love"): 2, ("ARI", "T.Allgeier"): 2}),
    "rz_touches": Counter({("ARI", "J.Love"): 10,
                           ("ARI", "T.Allgeier"): 10}),
    "team_off_tds": Counter({"ARI": 20}),
    "team_rz": Counter({"ARI": 100}),
    "played": {("ARI", "J.Love"): {f"G{i}" for i in range(10)},
               ("ARI", "T.Allgeier"): {f"G{i}" for i in range(10)}},
    "first_td_count": Counter(),
    "d1_touches": Counter({("ARI", "J.Love"): 30}),
    "d4_touches": Counter({("ARI", "J.Love"): 40,
                           ("ARI", "T.Allgeier"): 40}),
    "team_d1": Counter({"ARI": 60}),
    "team_d4": Counter({"ARI": 100}),
}
_players_d1, _, _ = B.rank_team_players("ARI", "away", _stats_d1,
                                        _by_team5, {}, {}, {})
check("drive-1: d1-heavy player outranks his identical twin "
      "(~12.8 vs ~8.6)",
      len(_players_d1) == 2
      and _players_d1[0]["n"] == "Jeremiyah Love"
      and abs(_players_d1[0]["sh"] - 12.8) < 0.2
      and abs(_players_d1[1]["sh"] - 8.6) < 0.2,
      str(_players_d1))
check("drive-1: d1 field is stored on the player",
      _players_d1[0]["d1"] == 30 and _players_d1[1]["d1"] == 0,
      str(_players_d1))
_saved_w = (B.W_RZ, B.W_D4, B.W_D1)
B.W_RZ, B.W_D4, B.W_D1 = 0.5, 0.5, 0.0
_players_d1_0, _, _ = B.rank_team_players("ARI", "away", _stats_d1,
                                          _by_team5, {}, {}, {})
B.W_RZ, B.W_D4, B.W_D1 = _saved_w
check("drive-1: with W_D1=0 the twins tie (d1 adds nothing)",
      len(_players_d1_0) == 2
      and _players_d1_0[0]["sh"] == _players_d1_0[1]["sh"],
      str(_players_d1_0))

print("== 15. Inside-the-5 split weight (improvement #4) ==")
# Section 11's stats: equal TDs/touches, Love at 15yd (value 0.091),
# Allgeier at 3yd (0.404). alpha=0 (flat) must tie them; alpha=1
# must separate them by more than alpha=0.5 does.
_saved_a = B.RZ_ALPHA
B.RZ_ALPHA = 0.0
_p_a0, _, _ = B.rank_team_players("ARI", "away", _stats5, _by_team5,
                                  {}, {}, {})
B.RZ_ALPHA = 0.5
_p_a5, _, _ = B.rank_team_players("ARI", "away", _stats5, _by_team5,
                                  {}, {}, {})
B.RZ_ALPHA = 1.0
_p_a1, _, _ = B.rank_team_players("ARI", "away", _stats5, _by_team5,
                                  {}, {}, {})
B.RZ_ALPHA = _saved_a
_gap5 = _p_a5[0]["sh"] - _p_a5[1]["sh"]
_gap1 = _p_a1[0]["sh"] - _p_a1[1]["sh"]
check("rz split: alpha=0 ties the flat-count twins",
      len(_p_a0) == 2 and _p_a0[0]["sh"] == _p_a0[1]["sh"],
      str(_p_a0))
check("rz split: alpha=1 separates them more than alpha=0.5",
      _p_a5[0]["n"] == "Tyler Allgeier"
      and _p_a1[0]["n"] == "Tyler Allgeier"
      and 0 < _gap5 < _gap1,
      f"gap0.5={_gap5} gap1.0={_gap1}")

print("== 16. Opponent defensive TD splits (improvement #5) ==")
_def_by_pos = Counter({("DET", "RB"): 10, ("DET", "WR"): 2,
                       ("BUF", "RB"): 5, ("BUF", "WR"): 5,
                       ("BUF", "TE"): 5, ("BUF", "QB"): 5})
_team_def = Counter({"DET": 12, "BUF": 20})
check("def splits: empty inputs -> no multipliers",
      B.def_position_multipliers(Counter(), Counter()) == {})
_m0 = B.def_position_multipliers(_def_by_pos, _team_def, gamma=0.0)
check("def splits: gamma=0 is all 1.0 (off)",
      all(v == 1.0 for t in _m0.values() for v in t.values()),
      str(_m0))
_m1 = B.def_position_multipliers(_def_by_pos, _team_def, gamma=1.0)
check("def splits: DET RB-heavy defense boosts RBs, TE/QB clamp at 0.6",
      abs(_m1["DET"]["RB"] - 1.4667) < 1e-3
      and abs(_m1["DET"]["WR"] - 0.8571) < 1e-3
      and _m1["DET"]["TE"] == 0.6 and _m1["DET"]["QB"] == 0.6,
      str(_m1.get("DET")))
# Renormalization: two equal twins (RB vs WR), def_mult RB 1.5 / WR
# 0.6 -> shares renormalize to 0.714/0.286 of the pair -> sh ~47.6
# vs ~19.0; with no def_mult they tie at ~10.7.
_stats_def = {
    "off_tds": Counter({("ARI", "J.Love"): 2, ("ARI", "T.Allgeier"): 2}),
    "rz_touches": Counter({("ARI", "J.Love"): 10,
                           ("ARI", "T.Allgeier"): 10}),
    "team_off_tds": Counter({"ARI": 20}),
    "team_rz": Counter({"ARI": 100}),
    "played": {("ARI", "J.Love"): {f"G{i}" for i in range(10)},
               ("ARI", "T.Allgeier"): {f"G{i}" for i in range(10)}},
    "first_td_count": Counter(),
    "d1_touches": Counter({("ARI", "J.Love"): 20,
                           ("ARI", "T.Allgeier"): 20}),
    "d4_touches": Counter({("ARI", "J.Love"): 40,
                           ("ARI", "T.Allgeier"): 40}),
    "team_d1": Counter({"ARI": 60}),
    "team_d4": Counter({"ARI": 100}),
}
_by_team_def = {(B.nk("J.Love"), "ARI"): ("Jeremiyah Love", "RB",
                                           "Jeremiyah"),
                (B.nk("T.Allgeier"), "ARI"): ("Tyler Allgeier", "WR",
                                              "Tyler")}
_p_def, _, _ = B.rank_team_players("ARI", "away", _stats_def,
                                   _by_team_def, {}, {}, {},
                                   def_mult={"RB": 1.5, "WR": 0.6})
check("def splits: RB boosted vs WR on a RB-soft defense, shares "
      "renormalized (~47.6 vs ~19.0)",
      len(_p_def) == 2 and _p_def[0]["pos"] == "RB"
      and abs(_p_def[0]["sh"] - 47.6) < 0.2
      and abs(_p_def[1]["sh"] - 19.0) < 0.2,
      str(_p_def))
_p_def0, _, _ = B.rank_team_players("ARI", "away", _stats_def,
                                    _by_team_def, {}, {}, {})
check("def splits: no def_mult -> the twins tie (~11.4)",
      len(_p_def0) == 2 and _p_def0[0]["sh"] == _p_def0[1]["sh"]
      and abs(_p_def0[0]["sh"] - 11.4) < 0.2,
      str(_p_def0))

print(f"\nPASS {PASS}  FAIL {FAIL}")
sys.exit(1 if FAIL else 0)
