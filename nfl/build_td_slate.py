#!/usr/bin/env python3
"""Build an NFL First Touchdown slate block for the Odds Finder site.

Mirrors the NBA first-basket model: for each game, the chance each team
scores the first touchdown, then each offensive skill player's share of
his team's TDs, blended with first-TD history. NO probability is copied
from any other site -- every number is computed from raw stats below.

Sources (all free, all fetchable from this VM):
  - nflverse schedules (games.csv) ......... schedule + completed games
  - nflverse play-by-play (play_by_play_<season>.csv.gz) ... every TD,
    first-TD history, red-zone touches, player TDs
  - nflverse injuries (injuries_<season>.csv) ......... Out / Questionable
  - nflverse players (players.csv) .................... player positions
  - ESPN scoreboard API (site.api.espn.com) .......... lines (DraftKings)
    Covers NFL odds are the preferred line source, but its odds tables
    are JS-rendered and unreadable from this VM without a browser, so the
    script uses the ESPN API odds and records the provider in the output.

Formulas (same shape as the basketball model):
  - Team first-TD rate:  r = (firstOffTDs + 5) / (gamesPlayed + 10)
    where firstOffTDs = games in which the team scored the game's first
    OFFENSIVE touchdown (scoring team is the team in possession,
    td_team == posteam: includes offensive fumble recoveries in the
    end zone, excludes every return TD).
  - Poff = share of completed games whose very first TD was offensive.
  - Per-game team prob (improvement #2, Nov 29): the raw-rate log5
    probability (same shape as basketball tips) blended with a
    matchup race built from raw stats -- each team's offensive TDs
    per drive against the opponent's defensive TDs allowed per
    drive, times a red-zone-efficiency factor (team RZ TD rate x
    opponent RZ TD allowed rate, full strength at rz_exp=1.0) -- and,
    when a line is available, a small weight on the spread-implied
    probability. The raw rate is a minority weight (MATCHUP_W_RAW),
    not the driver: on 11 games it put IND at 72% to score first in
    Week 12, while the matchup race had them ~even.
    Then the fitted home-field shift is applied:
        P_home = logistic(logit(P_home_log5) + HOME_LOGIT)
  - Player model share:  modelShare = 0.5*tdShare + 0.5*usageShare
        tdShare = player offensive TDs / team offensive TDs
        usageShare = W_RZ*rzShare + W_D4*early4Share + W_D1*d1Share
        rzShare = player share of his team's red-zone VALUE (see
        below), blended with the flat touch share by RZ_ALPHA
        (improvement #4: a touch inside the 5 converts at ~40%,
        at 11-20 at ~9%, so the value-weighted split is the inside-
        the-5 split weighted by measured conversion)
        early4Share = team touches on first 4 drives, shrunk toward
        rzShare; d1Share = the same for the team's scripted first
        drive only (improvement #3), shrunk toward rzShare the same
        way. Weights fitted by rolling backtest, weeks 3-10.
        (red-zone touch = rush attempt or pass target with
        yardline<=20)
        Drive-1 touches are stored per player ("d1") as a diagnostic.
  - Opponent adjustment (improvement #5): a player's modelShare is
    multiplied by what the OPPOSING defense allows to his position
    group (RB/WR/TE/QB TDs allowed, shrunk toward the league split
    and clamped), then shares are renormalized within the team so
    they still sum to 1. DEF_GAMMA = 0 disables it.
  - History blend (same K=20 as basketball):
        adjSh = 100*(20*modelShare/100 + c) / (20 + trials)
        c = games this season the player scored the game's first
            offensive TD; trials = games the player played (any rush
            attempt, target, or pass attempt in the PBP).
  - Page probability (computed on the page, not stored here):
        P(player scores first TD) = Poff * teamFirstTD * adjSh/100
  - Anytime TD (parallel block ``nfl.anytime``, same games/players):
        lam_team = (team_off_TDs + 5*lam_league) / (games + 5)
        lam_league = league-average offensive TDs per team per game
        P(player scores >= 1 TD) = 1 - exp(-lam_team * adjSh/100)
        (Poisson; team_off_TDs counts rush+pass TDs, the same counter
        as the shares. The daily refresh mirrors First TD
        drops/promotions into this block, so the two lists never drift.)

Injuries: a player is excluded when his LATEST injury-report row says
Out -- a comeback has to be confirmed by a later row, not assumed
from his absence from the report (that is what catches IR players,
who stop appearing in the weekly report entirely). Questionable/
Doubtful get " (Q)" appended to the name, the same convention as the
basketball page.

Usage:  build_td_slate.py --week 9 --season 2026 [--data-dir DIR]
        [--out FILE] [--sunday-only]  (default: all games of the week
        that have not been played yet at build time)
        build_td_slate.py --week 10 --merge-into data.json
        (Tuesday workflow: build next week's slate straight into
        data.json, basketball keys + nfl.track preserved)
        build_td_slate.py --refresh [--data-json data.json]
        (daily ~11am check: fresh injuries + lines for games that
        have not started; drops newly-Out players, marks new
        Questionables, mirrors drops/promotions into the anytime
        block, never rebuilds shares, never touches
        basketball keys or nfl.track)
"""
import argparse
import csv
import gzip
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date

import requests

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
ESPN_API = ("https://site.api.espn.com/apis/site/v2/sports/football/nfl/"
            "scoreboard")
UA = {"User-Agent": "Mozilla/5.0 (Odds Finder slate builder)"}
K_BLEND = 20          # history-blend constant, same as basketball K
SHRINK_WINS = 5       # team-rate shrinkage wins
SHRINK_GAMES = 10     # team-rate shrinkage games
EARLY_K = 20          # pseudo-count (touches) shrinking a player's
# first-4-drive share toward his red-zone share. Neutral default: with
# ~100 team early-drive touches in a season the prior is worth ~1/6 of
# the estimate. Fit later from the accumulated track (harness #6).
# Home-field logit shift, fitted Nov 7 (leave-one-out logistic fit on the
# 122 completed games: a = 0.467, SE 0.191; slope b = 0.72, SE 0.40, not
# distinguishable from 1, so the log5 slope is kept and only the
# intercept shifts). Home teams scored the first offensive TD in 73/121
# games (60.3%). Applied to the log5 home probability below.
HOME_LOGIT = 0.467
SKILL_POS = {"QB", "RB", "WR", "TE"}

# Matchup-based team first-TD rate (improvement #2, Nov 29). The raw
# rate is a minority weight (MATCHUP_W_RAW), not the driver: on 11
# games it put IND at 72% to score first in Week 12, while the
# matchup race had IND ~even (their 8/10 first-TD count outran a
# 0.165 TD/drive offense). Rolling backtest, weeks 3-10 (116 games,
# data-fresh-20261115): old team log-loss 0.6715, hit 57.8%; new
# 0.6494, hit 66.4% at w_raw=0.3, rz_exp=1.0 (paired +0.022 +- 0.025
# SE -- directionally better, not proven; wins 5 of 8 weeks).
# rz_exp=1.0 is the full red-zone factor (no damping): the grid kept
# improving to 1.5, but 1.0->1.5 is 0.002 and chasing it would be
# fitting noise. W_LINE is NOT backtested: ESPN strips odds from
# completed games, so no historical spread sample exists to fit it --
# the mapping below is the standard spread -> win-prob form (normal
# CDF, sigma 13.5 pts) shrunk toward 0.5, at a small weight. Verify
# it once lines are logged at build time for ~50+ games, then fit
# W_LINE / LINE_SHRINK.
MATCHUP_W_RAW = 0.3
MATCHUP_RZ_EXP = 1.0
MATCHUP_K_ATT = 20    # pseudo-drive shrinkage for TDs per drive
MATCHUP_K_RZ = 5      # pseudo-trip shrinkage for RZ conversion
W_LINE = 0.15
SPREAD_SIGMA = 13.5
LINE_SHRINK = 0.6
# Drive-1 usage (improvement #3): usageShare = W_RZ*rzShare +
# W_D4*early4Share + W_D1*d1Share. Rolling backtest weeks 3-10:
# player log-loss 2.0823 at W_D1=0 -> 2.0648 at 0.33 -> 2.0641 at
# 0.40 -> 2.0936 at 0.50; paired +0.018 +- 0.013 SE at 0.33.
# Small but consistent and monotone to 0.40; 0.33 is the middle of
# the plateau, not the grid maximum.
W_RZ = 0.335
W_D4 = 0.335
W_D1 = 0.33
# Inside-the-5 split (improvement #4): rzShare = RZ_ALPHA *
# value-weighted share + (1 - RZ_ALPHA) * flat touch share.
# RZ_ALPHA = 1 is the value-weighted split as shipped Nov 19
# (a touch inside the 5 is worth ~4.4x a touch at 11-20). The
# backtest cannot distinguish alpha 0 / 0.5 / 1.0 (player log-loss
# 2.0735 / 2.1029 / 2.0823, paired SEs ~0.05) -- the split stays
# at 1.0 on the measured conversion rates, not on a backtest win.
# Refit alpha jointly with the team prob once more weeks land.
RZ_ALPHA = 1.0
# Opponent defensive TD splits by position (improvement #5):
# multiplier = (defense's allowed share to the position / league
# share) ** DEF_GAMMA, clamped. DEF_GAMMA = 0 disables it. The
# backtest REJECTS the split at every tested strength (player
# log-loss 2.0823 at gamma 0 -> 2.0947 at 0.25 -> 2.1137 at 0.5
# -> 2.1220 at 1.0; paired -0.012 +- 0.016 at 0.25), so the
# machinery ships with weight 0: re-enable with one constant
# change if a bigger sample ever supports it. DEF_K_POS is the
# pseudo-TD shrinkage toward the league split (a defense has only
# 10-34 allowed TDs in a season, so the raw split is mostly noise
# without it).
DEF_GAMMA = 0.0
DEF_K_POS = 8
DEF_MULT_LO = 0.6
DEF_MULT_HI = 1.6

# nflverse team codes -> ESPN abbreviations (only the ones that differ)
ESPN_ABBR = {"LA": "LAR", "WAS": "WSH"}


def fmt_gametime(gt):
    """nflverse gametime ("20:15", a 24-hour ET clock time) -> "8:15 PM".

    Returns None for a missing/blank value. A value that already
    carries AM/PM passes through whitespace-normalized. Never guesses:
    an unparseable value returns None, and the page then shows the
    matchup and date only.
    """
    if gt is None:
        return None
    s = str(gt).strip()
    if not s:
        return None
    if re.search(r"[APap][Mm]\s*$", s):
        return " ".join(s.split())
    m = re.match(r"^(\d{1,2}):(\d{2})", s)
    if not m:
        return None
    h, minute = int(m.group(1)), m.group(2)
    if h == 0:
        return f"12:{minute} AM"
    if h < 12:
        return f"{h}:{minute} AM"
    if h == 12:
        return f"12:{minute} PM"
    return f"{h - 12}:{minute} PM"


def fmt_record(w, l, t=0):
    """W-L record string; ties shown only when nonzero ('7-9-1')."""
    return f"{w}-{l}" + (f"-{t}" if t else "")


def team_records(rows, through=None):
    """W-L-T per team from completed regular-season games in `rows`
    (nflverse games.csv rows for one season). `through` is an ISO date
    ('2026-11-19'): only games with gameday <= through count, so a
    slate built mid-week shows records as of the build date. Rows
    without a score are skipped. Pure function of the rows — no I/O,
    so a load failure upstream simply means no records are computed
    (the build already fails loudly on that, as before)."""
    recs = {}
    for r in rows:
        if r.get("game_type") != "REG":
            continue
        if not r.get("away_score") or not r.get("home_score"):
            continue
        if through and (r.get("gameday") or "") > through:
            continue
        try:
            a, h = int(r["away_score"]), int(r["home_score"])
        except (TypeError, ValueError):
            continue
        for team, pts, opp in ((r["away_team"], a, h),
                               (r["home_team"], h, a)):
            w, l, t = recs.get(team, (0, 0, 0))
            if pts > opp:
                w += 1
            elif pts < opp:
                l += 1
            else:
                t += 1
            recs[team] = (w, l, t)
    return {team: fmt_record(w, l, t)
            for team, (w, l, t) in recs.items()}


def team_td_rates(stats, games_played):
    """League-average and per-team expected offensive TDs per game.

    lam_league = total rush+pass TDs / total team-games (completed
    games only). lam_team = (team_off_TDs + 5*lam_league) / (games+5):
    a 5-game prior toward league average. Uses the same rush+pass TD
    counter as the player shares, so lam stays consistent with sh.
    """
    team_off = stats["team_off_tds"]
    total_tds = sum(team_off.values())
    total_games = sum(games_played.values())
    lam_league = total_tds / total_games if total_games else 0.0
    lam = {team: (team_off.get(team, 0) + 5 * lam_league)
           / (games_played[team] + 5)
           for team in games_played}
    return lam_league, lam


def compute_team_matchup(pbp, completed_ids):
    """Per-team matchup inputs for the team first-TD rate (improvement
    #2), from the same PBP the player stats use. Drives are distinct
    (game, drive) numbers with posteam/defteam == team (the same
    convention compute_player_stats uses for first-drive detection);
    red-zone trips are distinct drives with a play at yardline <= 20,
    kneel-downs and 2-pt tries excluded, matching the touch
    definition. Returns {team: {drives, off_tds, def_drives, def_tds,
    rz_trips, rz_tds, rz_trips_faced, rz_tds_allowed}}."""
    drives = defaultdict(set)
    def_drives = defaultdict(set)
    off_tds = Counter()
    def_tds = Counter()
    rz_trips = defaultdict(set)
    rz_trips_faced = defaultdict(set)
    rz_tds = Counter()
    rz_tds_allowed = Counter()
    for r in pbp:
        gid = r["game_id"]
        if gid not in completed_ids:
            continue
        team = r.get("posteam")
        dteam = r.get("defteam")
        try:
            dnum = int(float(r.get("drive"))) if r.get("drive") else None
        except ValueError:
            dnum = None
        if team and dnum is not None:
            drives[team].add((gid, dnum))
        if dteam and dnum is not None:
            def_drives[dteam].add((gid, dnum))
        try:
            yl = float(r.get("yardline_100")) if r.get("yardline_100") else None
        except ValueError:
            yl = None
        kneel = r.get("qb_kneel") in ("1", "1.0")
        two_pt = r.get("two_point_attempt") in ("1", "1.0")
        is_off_td = (r.get("touchdown") in ("1", "1.0")
                     and r.get("td_team")
                     and r.get("td_team") == team)
        if is_off_td:
            off_tds[team] += 1
            if dteam:
                def_tds[dteam] += 1
        if yl is not None and yl <= 20 and not kneel and not two_pt:
            if team and dnum is not None:
                rz_trips[team].add((gid, dnum))
            if dteam and dnum is not None:
                rz_trips_faced[dteam].add((gid, dnum))
            if is_off_td:
                rz_tds[team] += 1
                if dteam:
                    rz_tds_allowed[dteam] += 1
    teams = set(drives) | set(def_drives)
    return {t: {"drives": len(drives.get(t, ())),
                "off_tds": off_tds.get(t, 0),
                "def_drives": len(def_drives.get(t, ())),
                "def_tds": def_tds.get(t, 0),
                "rz_trips": len(rz_trips.get(t, ())),
                "rz_tds": rz_tds.get(t, 0),
                "rz_trips_faced": len(rz_trips_faced.get(t, ())),
                "rz_tds_allowed": rz_tds_allowed.get(t, 0)}
            for t in teams}


def matchup_team_prob(away, home, m, rz_exp=None):
    """Head-to-head P(away scores the first offensive TD) from matchup
    strength (improvement #2). Each side's scoring rate is an
    exponential-race lambda: its offensive TDs per drive (shrunk
    toward the league rate) times the opponent's defensive TDs
    allowed per drive relative to league, times a red-zone factor
    (own RZ TD rate x opponent RZ TD allowed rate, each relative to
    league, raised to rz_exp -- 0.5 damps it because TDs per drive
    already embed red-zone efficiency). P(away first) =
    lam_A / (lam_A + lam_H). A team with no completed games is exactly
    league-average on every input. Returns 0.5 with no data at all.
    rz_exp defaults to MATCHUP_RZ_EXP (resolved at call time, so a
    backtest can monkeypatch it)."""
    if rz_exp is None:
        rz_exp = MATCHUP_RZ_EXP
    tot_off = sum(v["off_tds"] for v in m.values())
    tot_dr = sum(v["drives"] for v in m.values())
    lg = tot_off / tot_dr if tot_dr else 0.0
    tot_rz_td = sum(v["rz_tds"] for v in m.values())
    tot_rz_tr = sum(v["rz_trips"] for v in m.values())
    lg_rz = tot_rz_td / tot_rz_tr if tot_rz_tr else 0.0
    if not lg or not lg_rz:
        return 0.5

    def _lam(off_team, def_team):
        o = m.get(off_team) or {}
        d = m.get(def_team) or {}
        att = ((o.get("off_tds", 0) + MATCHUP_K_ATT * lg)
               / (o.get("drives", 0) + MATCHUP_K_ATT))
        defa = ((d.get("def_tds", 0) + MATCHUP_K_ATT * lg)
                / (d.get("def_drives", 0) + MATCHUP_K_ATT))
        rz = ((o.get("rz_tds", 0) + MATCHUP_K_RZ * lg_rz)
              / (o.get("rz_trips", 0) + MATCHUP_K_RZ))
        rzdef = ((d.get("rz_tds_allowed", 0) + MATCHUP_K_RZ * lg_rz)
                 / (d.get("rz_trips_faced", 0) + MATCHUP_K_RZ))
        return (att * (defa / lg)
                * (rz / lg_rz * rzdef / lg_rz) ** rz_exp)

    lam_a = _lam(away, home)
    lam_h = _lam(home, away)
    if lam_a + lam_h <= 0:
        return 0.5
    return lam_a / (lam_a + lam_h)


def parse_spread(line, away, home):
    """Home-team spread from a slate line string, or None.

    Lines read "CIN -3, total 52.5" (details name the favorite) or
    "spread -3, total 52.5" (already home-perspective: negative =
    home favorite, per fetch_lines). The favorite form is converted
    to home perspective: -3 when the home team is the favorite,
    +3 when the away team is. Returns a float or None when the line
    carries no spread."""
    if not line:
        return None
    m = re.search(r"spread\s+(-?\d+(?:\.\d+)?)", str(line))
    if m:
        return float(m.group(1))
    m = re.search(r"\b([A-Z]{2,3})\s+(-?\d+(?:\.\d+)?)", str(line))
    if not m:
        return None
    # details names the favorite and already carries the sign
    # ("CIN -3" = CIN favored by 3): home spread is the number
    # itself when the favorite is home, its negation when away.
    fav, pts = m.group(1), float(m.group(2))
    if fav == home:
        return pts
    if fav == away:
        return -pts
    return None


def line_first_td_prob(home_spread):
    """Spread-implied P(home scores the first offensive TD).

    Standard spread -> win-prob mapping (normal CDF, sigma
    SPREAD_SIGMA points) shrunk toward 0.5 by LINE_SHRINK: the
    first-TD scorer and the game winner are related but not the same
    event, so the market's win edge is damped. NOT backtested (see
    the W_LINE comment): a -3 home favorite maps to 0.553, a -7 to
    0.619, a +3 home dog to 0.447."""
    win_p = 0.5 * (1 + math.erf(
        (-home_spread / SPREAD_SIGMA) / math.sqrt(2)))
    return 0.5 + LINE_SHRINK * (win_p - 0.5)


def team_first_td_prob(away, home, r_away, r_home, matchup=None,
                       line=None, w_raw=None):
    """P(away scores the first offensive TD), as a percent rounded to
    0.1 (improvement #2). Blends the raw-rate log5 probability
    (weight w_raw) with the matchup race (weight 1 - w_raw); when a
    line is available, blends in the spread-implied probability at
    W_LINE. The fitted home-field logit shift (HOME_LOGIT) applies
    last, exactly as before, so a matchup-only call with w_raw = 1
    and no line reproduces the old number. The total in the line
    string is deliberately unused: it carries no "who scores first"
    information beyond what TDs per drive already capture.
    w_raw defaults to MATCHUP_W_RAW (resolved at call time)."""
    if w_raw is None:
        w_raw = MATCHUP_W_RAW
    denom = r_away * (1 - r_home) + r_home * (1 - r_away)
    raw = (r_away * (1 - r_home) / denom) if denom else 0.5
    p = raw
    if matchup is not None:
        p = w_raw * raw + (1 - w_raw) * matchup_team_prob(away, home,
                                                          matchup)
    if line is not None:
        hs = parse_spread(line, away, home)
        if hs is not None:
            p = ((1 - W_LINE) * p
                 + W_LINE * (1 - line_first_td_prob(hs)))
    p = min(max(p, 0.001), 0.999)
    home_p = 1 - p
    home_p = 1 / (1 + math.exp(
        -(math.log(home_p / (1 - home_p)) + HOME_LOGIT)))
    return round(100 * (1 - home_p), 1)


def anytime_prob(lam_team, sh):
    """P(player scores >= 1 TD) = 1 - exp(-lam_team * sh/100).

    lam_team = the player's team expected offensive TDs this game;
    sh = the player's history-blended share of team TDs (percent).
    Rounded to 4 decimals, like every other stored probability.
    """
    if not lam_team or not sh:
        return 0.0
    return round(1.0 - math.exp(-lam_team * sh / 100.0), 4)


def nk(name):
    """Name key: strip accents, punctuation, suffixes; lowercase."""
    s = unicodedata.normalize("NFD", str(name))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.lower().replace(".", "").replace("'", "")
    s = re.sub(r"\s+(jr|sr|ii|iii|iv)$", "", s)
    return s.strip()


def download(url, path, force=False):
    if not force and os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)
    return path


def load_games(data_dir, season):
    path = download(f"{NFLVERSE}/schedules/games.csv",
                    os.path.join(data_dir, "games.csv"))
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["season"]) == season:
                rows.append(r)
    return rows


def load_pbp(data_dir, season):
    path = download(f"{NFLVERSE}/pbp/play_by_play_{season}.csv.gz",
                    os.path.join(data_dir, f"play_by_play_{season}.csv.gz"))
    rows = []
    with gzip.open(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def load_injuries(data_dir, season, week, force=False):
    """Weekly injury report -> (out, questionable) name-keyed sets.

    Out is determined from each player's LATEST report row across all
    weeks, not just the current week. A player whose latest row says
    Out stays out until a later row shows him back (a blank status
    with full/limited participation, or a Questionable/Doubtful
    designation): his comeback has to be confirmed by the report, not
    assumed from his absence from it. That is what catches IR
    players: once on IR they stop appearing in the weekly report
    entirely (Lamar Jackson: Out in Week 9 with the thumb, no Week 10
    row at all), so a current-week-only read never sees them.
    Questionable/Doubtful marks stay current-week only. Rows from
    weeks after the requested week are ignored.
    """
    path = download(f"{NFLVERSE}/injuries/injuries_{season}.csv",
                    os.path.join(data_dir, f"injuries_{season}.csv"),
                    force=force)
    latest = {}  # nk(name) -> (week, report_status, full_name)
    q = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["season"]) != season:
                continue
            w = int(r["week"])
            if w > week:
                continue
            name = (r.get("full_name") or "").strip()
            if not name:
                continue
            key = nk(name)
            st = (r.get("report_status") or "").strip()
            prev = latest.get(key)
            if prev is None or w >= prev[0]:
                latest[key] = (w, st, name)
            if w == week and st in ("Questionable", "Doubtful"):
                q[key] = name
    out = {key: name for key, (w, st, name) in latest.items()
           if st == "Out"}
    return out, q


def load_players(data_dir):
    """PBP names are short forms ('J.Allen'); resolve them via players.csv.

    Returns {(short_key, team): (display_name, position)} preferring ACT
    rows, plus {short_key: [(display_name, position, team)]} fallback.
    Short names collide often (712 ambiguous), so (short, team) is the
    primary key.
    """
    path = download(f"{NFLVERSE}/players/players.csv",
                    os.path.join(data_dir, "players.csv"))
    by_team = {}
    by_short = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            short = (r.get("short_name") or "").strip()
            pos = (r.get("position") or "").strip()
            team = (r.get("latest_team") or "").strip()
            name = (r.get("display_name") or "").strip()
            first = (r.get("first_name") or "").strip()
            if not short or not pos or not name:
                continue
            key = (nk(short), team)
            if key not in by_team or r.get("status") == "ACT":
                by_team[key] = (name, pos, first)
            by_short[nk(short)].append(
                (name, pos, team, r.get("status"), first))
    return by_team, by_short


def resolve_player(by_team, by_short, team, short):
    """(team, PBP short name) -> (full display name, position) or None.

    PBP short names are not always players.csv short names: the PBP
    lengthens the initial to disambiguate same-team same-last-name
    players ('Bi.Robinson' vs 'Br.Robinson' for Bijan/Brian Robinson)
    and uses legal first names where players.csv uses a nickname
    ('Z.Knight' for Bam Knight). Fallbacks, in order:
      1. exact (short, team)
      2. collapse to first initial ('Bi.Robinson' -> 'B.Robinson'),
         same team; if several, first-name-prefix match
      3. last name + team unique among skill players
      4. short name unique among ACT skill players
    """
    hit = by_team.get((nk(short), team))
    if hit:
        return (hit[0], hit[1])
    m = re.match(r"^([A-Za-z]+)\.(.+)$", short)
    if not m:
        return None
    first_part, last = m.group(1), m.group(2)
    collapsed = nk(f"{first_part[0]}.{last}")
    cands = [c for c in by_short.get(collapsed, [])
             if c[2] == team and c[1] in SKILL_POS]
    if len({c[0] for c in cands}) == 1:
        return (cands[0][0], cands[0][1])
    pref = [c for c in cands
            if c[4].lower().startswith(first_part.lower())]
    if len({c[0] for c in pref}) == 1:
        return (pref[0][0], pref[0][1])
    # last name + team unique among skill players (nickname cases)
    last_cands = [c for lst in by_short.values() for c in lst
                  if c[2] == team and c[1] in SKILL_POS
                  and c[0].split()[-1].lower().rstrip(".") == last.lower()]
    if len({c[0] for c in last_cands}) == 1:
        return (last_cands[0][0], last_cands[0][1])
    act = [c for c in by_short.get(collapsed, [])
           if c[1] in SKILL_POS and c[3] == "ACT"]
    if len({c[0] for c in act}) == 1:
        return (act[0][0], act[0][1])
    return None


def fetch_lines(dates):
    """ESPN scoreboard API (DraftKings) -> {(away, home): line str}.

    ESPN's `spread` is quoted from the home team's perspective
    (negative = home favorite); `details` names the favorite, e.g.
    "CIN -3". Line is rendered like the basketball page:
    "CIN -3, total 52.5".
    """
    lines = {}
    for d in sorted(dates):
        url = f"{ESPN_API}?dates={d.strftime('%Y%m%d')}"
        r = requests.get(url, headers=UA, timeout=30)
        r.raise_for_status()
        for ev in r.json().get("events", []):
            comp = ev["competitions"][0]
            teams = {c["homeAway"]: c["team"]["abbreviation"]
                     for c in comp["competitors"]}
            away, home = teams.get("away"), teams.get("home")
            odds_list = comp.get("odds") or [{}]
            # Prefer the DraftKings entry explicitly: ESPN returns
            # several providers and the [0] slot is not guaranteed
            # stable, so a provider reorder must never flip the line.
            odds = next(
                (o for o in odds_list
                 if "draft" in str((o.get("provider") or {}).get("name", "")).lower()),
                odds_list[0])
            spread, total = odds.get("spread"), odds.get("overUnder")
            details = (odds.get("details") or "").strip()
            # details uses ESPN abbreviations (LAR/WSH); translate to
            # nflverse codes (LA/WAS) so the line matches the slate
            for nfl_code, espn_code in ESPN_ABBR.items():
                details = re.sub(rf"\b{espn_code}\b", nfl_code, details)
            if details and total is not None:
                lines[(away, home)] = f"{details}, total {total:g}"
            elif spread is not None and total is not None:
                lines[(away, home)] = f"spread {spread:g}, total {total:g}"
    # translate ESPN abbreviations back to nflverse codes
    back = {v: k for k, v in ESPN_ABBR.items()}
    return {(back.get(a, a), back.get(h, h)): v
            for (a, h), v in lines.items()}


def first_td_facts(pbp_rows, completed_ids):
    """Per completed game: first TD overall and first OFFENSIVE TD.

    Returns {game_id: (first_td_offensive: bool,
                       first_off_team, first_off_scorer)}.
    A TD is offensive iff the scoring team is the team in possession
    (td_team == posteam). That includes rush/pass TDs AND an offensive
    fumble recovery in the end zone (Week 8 ARI@DAL: J.Mitchell), and
    excludes every return TD (defensive/ST). Verified: this gives
    poff = 118/121 = 0.9752 with team first-TD counts identical to the
    old rush/pass definition. File order is chronological within a game.
    """
    facts = {}
    for r in pbp_rows:
        gid = r["game_id"]
        if gid not in completed_ids:
            continue
        if r.get("touchdown") not in ("1", "1.0"):
            continue
        is_off = (r.get("td_team") and r.get("td_team") == r.get("posteam"))
        cur = facts.setdefault(gid, {"first_any_off": None,
                                     "first_off_team": None,
                                     "first_off_scorer": None})
        if cur["first_any_off"] is None:
            cur["first_any_off"] = is_off
        if is_off and cur["first_off_team"] is None:
            cur["first_off_team"] = r.get("td_team")
            cur["first_off_scorer"] = r.get("td_player_name")
    return facts


def positions_by_team(by_team):
    """{(team, nk(short)): position} from load_players' by_team — the
    map compute_player_stats needs for the QB goal-line split
    (improvement #4). by_team keys are (nk(short), team)."""
    return {(team, short): pos
            for (short, team), (_name, pos, _first) in by_team.items()}


def strip_q(name):
    """Remove a trailing " (Q)" injury marker from a stored name."""
    return re.sub(r"\s*\(Q\)$", "", str(name)).strip()


def compute_player_stats(pbp, completed_ids, facts, positions=None):
    """Per-player counters from PBP (completed games only).

    Returns a dict with the counters build() and --refresh share:
    off_tds, rz_touches, team_off_tds, team_rz, played (game_ids per
    player), first_td_count. PBP names are SHORT forms ('J.Allen');
    all counters are keyed by (team, short name) so same-short-name
    collisions on different teams never mix.

    Trials proxy (kept deliberately, Nov 8): trials = games with a
    rush attempt, target, or pass attempt. The design doc suggested
    swapping this for weekly player-stats games-played, but a
    player-stats row only exists when a player records a stat, so it
    misses blocking-only appearances exactly like the proxy does --
    and it would add a second download plus a new failure mode for no
    measured gain. The proxy already counts pass attempts (passer),
    so QBs are covered. Revisit only with a GP source that counts
    snaps, not stat lines.

    Red-zone split (improvement #4): a red-zone touch is worth its
    measured TD-conversion rate, not one flat count — on 2026 PBP
    (137 completed games) a touch at 11-20 converts at 9.1%, at 6-10
    at 19.8%, at 1-5 at 40.4%. rz_value sums those values per player
    (team_rz_value per team); rank_team_players builds rz_share from
    the value-weighted totals. A QB rushing inside the 5 converts at
    49.3% vs 39.6% for non-QBs, so QB goal-line rushes carry their own
    value (0.493) — positions maps (team, nk(short)) -> pos and is
    optional (None = no QB split; the old flat counters are always
    kept). Goal-to-go touches are counted (gtg_touches) but NOT given
    a separate weight: goal-to-go mixes the 1-5 and 6-10 distances
    (35.6% blended) and would double-count the distance gradient.
    """
    off_tds = Counter()       # (team, short) -> offensive TDs
    rz_touches = Counter()    # (team, short) -> red-zone touches
    team_off_tds = Counter()
    team_rz = Counter()
    played = defaultdict(set)  # (team, short) -> game_ids played
    first_td_count = Counter()  # (team, short) -> games scoring first off TD
    # Value-weighted red-zone counters (improvement #4).
    rz_value = Counter()      # (team, short) -> sum of zone values
    team_rz_value = Counter()
    rz10_touches = Counter()  # (team, short) -> touches at 6-10
    rz5_touches = Counter()   # (team, short) -> touches at 1-5
    gtg_touches = Counter()   # (team, short) -> goal-to-go touches
    qb_gl_rush = Counter()    # (team, short) -> QB rushes inside the 5
    # Opponent defensive TD splits (improvement #5): offensive TDs a
    # defense allows, by the SCORER's position group. A pass TD credits
    # the receiver's position, a rush TD the rusher's; positions comes
    # from the same map as the QB goal-line split above.
    def_td_by_pos = Counter()  # (defteam, pos) -> off TDs allowed
    team_def_td = Counter()    # defteam -> off TDs allowed
    # Early-drive usage (improvement #1): touches on a team's FIRST drive
    # and first FOUR drives of each game. drive is the game-level drive
    # number; a team's drives are the drives with posteam == team, so a
    # team's first drive is its minimum drive number in the game.
    d1_touches = Counter()    # (team, short) -> touches on drive 1
    d4_touches = Counter()    # (team, short) -> touches on drives 1-4
    team_d1 = Counter()
    team_d4 = Counter()
    drives_by_game_team = defaultdict(set)  # (gid, team) -> drive numbers
    for r in pbp:
        gid = r["game_id"]
        if gid not in completed_ids:
            continue
        team = r.get("posteam")
        if not team:
            continue
        try:
            dnum = int(float(r.get("drive"))) if r.get("drive") else None
        except ValueError:
            dnum = None
        if dnum is not None:
            drives_by_game_team[(gid, team)].add(dnum)
    first_drive, first4_drives = {}, {}
    for (gid, team), ds in drives_by_game_team.items():
        ordered = sorted(ds)
        first_drive[(gid, team)] = ordered[0]
        first4_drives[(gid, team)] = set(ordered[:4])
    for r in pbp:
        gid = r["game_id"]
        if gid not in completed_ids:
            continue
        team = r.get("posteam")
        if not team:
            continue
        pt = r.get("play_type")
        # participation (trials): any rush, target, or pass attempt.
        # A kneel-down is not a touch: it does not count as playing.
        rusher = r.get("rusher_player_name") or ""
        receiver = r.get("receiver_player_name") or ""
        passer = r.get("passer_player_name") or ""
        if pt == "run" and rusher and r.get("qb_kneel") not in ("1", "1.0"):
            played[(team, rusher)].add(gid)
        if pt == "pass" and receiver:
            played[(team, receiver)].add(gid)
        if pt == "pass" and passer:
            played[(team, passer)].add(gid)
        # Early-drive touches: a rush attempt or a target on the team's
        # first drive / first four drives. Kneel-downs excluded, like
        # the red-zone touch definition below.
        if r.get("qb_kneel") not in ("1", "1.0"):
            try:
                dnum = int(float(r.get("drive"))) if r.get("drive") else None
            except ValueError:
                dnum = None
            if dnum is not None:
                touch = None
                if pt == "run" and rusher:
                    touch = rusher
                elif pt == "pass" and receiver:
                    touch = receiver
                if touch:
                    if dnum == first_drive.get((gid, team)):
                        d1_touches[(team, touch)] += 1
                        team_d1[team] += 1
                    if dnum in first4_drives.get((gid, team), set()):
                        d4_touches[(team, touch)] += 1
                        team_d4[team] += 1
        # offensive TDs
        if r.get("rush_touchdown") in ("1", "1.0") and rusher:
            off_tds[(team, rusher)] += 1
            team_off_tds[team] += 1
            _add_def_td(def_td_by_pos, team_def_td, r, team, rusher,
                        positions)
        elif r.get("pass_touchdown") in ("1", "1.0") and receiver:
            off_tds[(team, receiver)] += 1
            team_off_tds[team] += 1
            _add_def_td(def_td_by_pos, team_def_td, r, team, receiver,
                        positions)
        # red-zone touches (yardline_100 <= 20). Kneel-downs and 2-pt
        # conversion attempts are not TD-scoring touches: excluded.
        try:
            yl = float(r.get("yardline_100")) if r.get("yardline_100") else None
        except ValueError:
            yl = None
        if (yl is not None and yl <= 20
                and r.get("qb_kneel") not in ("1", "1.0")
                and r.get("two_point_attempt") not in ("1", "1.0")):
            if pt == "run" and rusher:
                rz_touches[(team, rusher)] += 1
                team_rz[team] += 1
                _add_rz_value(rz_value, team_rz_value, rz10_touches,
                              rz5_touches, gtg_touches, qb_gl_rush,
                              team, rusher, pt, yl, r, positions)
            elif pt == "pass" and receiver:
                rz_touches[(team, receiver)] += 1
                team_rz[team] += 1
                _add_rz_value(rz_value, team_rz_value, rz10_touches,
                              rz5_touches, gtg_touches, qb_gl_rush,
                              team, receiver, pt, yl, r, positions)
    for gid, f in facts.items():
        if f["first_off_scorer"] and f["first_off_team"]:
            first_td_count[(f["first_off_team"],
                            f["first_off_scorer"])] += 1
    return {
        "off_tds": off_tds, "rz_touches": rz_touches,
        "team_off_tds": team_off_tds, "team_rz": team_rz,
        "played": played, "first_td_count": first_td_count,
        "d1_touches": d1_touches, "d4_touches": d4_touches,
        "team_d1": team_d1, "team_d4": team_d4,
        "rz_value": rz_value, "team_rz_value": team_rz_value,
        "rz10_touches": rz10_touches, "rz5_touches": rz5_touches,
        "gtg_touches": gtg_touches, "qb_gl_rush": qb_gl_rush,
        "def_td_by_pos": def_td_by_pos, "team_def_td": team_def_td,
    }


def _add_def_td(def_td_by_pos, team_def_td, row, off_team, scorer,
                positions):
    """Count one offensive TD against the defense, by scorer position
    (improvement #4). Fumble-recovery TDs never reach here (they are
    neither rush nor pass TDs), matching the off-TD counter above.
    positions is None (or the scorer unresolvable) -> not counted:
    a TD with no known position cannot enter a by-position split."""
    if positions is None:
        return
    dteam = row.get("defteam")
    if not dteam:
        return
    pos = positions.get((off_team, nk(scorer)))
    if pos not in SKILL_POS:
        return
    def_td_by_pos[(dteam, pos)] += 1
    team_def_td[dteam] += 1


# Measured 2026 TD-conversion rates per red-zone distance (137
# completed games, nflverse PBP; improvement #4). A touch inside the 5
# is worth ~4.4x a touch at 11-20; the flat red-zone count treated
# them as equal.
RZ_VALUE = {20: 0.091, 10: 0.198, 5: 0.404}
QB_GL_VALUE = 0.493  # QB rush inside the 5 (vs 0.396 non-QB)


def _add_rz_value(rz_value, team_rz_value, rz10_touches, rz5_touches,
                  gtg_touches, qb_gl_rush, team, short, pt, yl, row,
                  positions):
    """Value-weight one red-zone touch (improvement #4). zone is the
    distance bucket (20 = 11-20, 10 = 6-10, 5 = 1-5); a QB rushing
    inside the 5 carries QB_GL_VALUE instead of RZ_VALUE[5]."""
    if yl <= 5:
        zone = 5
        rz5_touches[(team, short)] += 1
    elif yl <= 10:
        zone = 10
        rz10_touches[(team, short)] += 1
    else:
        zone = 20
    if row.get("goal_to_go") in ("1", "1.0"):
        gtg_touches[(team, short)] += 1
    value = RZ_VALUE[zone]
    if (zone == 5 and pt == "run" and positions is not None
            and positions.get((team, nk(short))) == "QB"):
        value = QB_GL_VALUE
        qb_gl_rush[(team, short)] += 1
    rz_value[(team, short)] += value
    team_rz_value[team] += value


def def_position_multipliers(def_td_by_pos, team_def_td,
                             gamma=None):
    """Per-defense TD-allowed multipliers by scorer position
    (improvement #5). For each defense, the share of its allowed
    offensive TDs that went to each position group (RB/WR/TE/QB),
    shrunk toward the league split with a DEF_K_POS-TD pseudo-count
    -- a defense allows only 10-34 TDs in a season, so the raw split
    is mostly noise -- divided by the league share and raised to
    gamma, then clamped to [DEF_MULT_LO, DEF_MULT_HI]. gamma = 0
    returns 1.0 everywhere (off). gamma defaults to DEF_GAMMA
    (resolved at call time, so a backtest can monkeypatch it). Teams
    with no allowed-TD data get 1.0s. Returns {team: {pos: mult}}."""
    if gamma is None:
        gamma = DEF_GAMMA
    lg = Counter()
    for (_t, pos), c in (def_td_by_pos or {}).items():
        lg[pos] += c
    total_lg = sum(lg.values())
    if not total_lg:
        return {}
    lg_share = {p: lg.get(p, 0) / total_lg for p in SKILL_POS}
    out = {}
    for team, total in (team_def_td or {}).items():
        mults = {}
        for pos in SKILL_POS:
            share = ((def_td_by_pos.get((team, pos), 0)
                      + DEF_K_POS * lg_share[pos])
                     / (total + DEF_K_POS))
            m = ((share / lg_share[pos]) ** gamma
                 if lg_share[pos] else 1.0)
            mults[pos] = min(DEF_MULT_HI, max(DEF_MULT_LO, m))
        out[team] = mults
    return out


def rank_team_players(team, side, stats, by_team, by_short,
                      out_status, q_status, gameday="", def_mult=None):
    """Rank one team's skill players by blended first-TD share.

    Same formula as the slate build: modelShare = 0.5*TD share +
    0.5*usage share, where usage is W_RZ*red-zone share (VALUE-weighted
    by distance, improvement #4, blended with the flat touch share by
    RZ_ALPHA) + W_D4*first-4-drive share + W_D1*drive-1 share
    (improvement #3); both early-drive shares are shrunk toward the
    red-zone share with an EARLY_K-touch pseudo-count. When def_mult
    is given (the OPPOSING defense's per-position multipliers,
    improvement #5), each modelShare is multiplied by its position's
    multiplier and the shares are renormalized within the team so
    they still sum to 1; history blend K=20. Returns (players,
    warnings, unresolved): the top 5 after dropping Out players, with
    " (Q)" appended for Questionable/Doubtful. This is the single
    implementation used by both build() and --refresh, so a refresh
    can promote the next man up with exactly the ranking the build
    would have produced.
    """
    off_tds = stats["off_tds"]
    rz_touches = stats["rz_touches"]
    team_off_tds = stats["team_off_tds"]
    team_rz = stats["team_rz"]
    played = stats["played"]
    first_td_count = stats["first_td_count"]
    d1_touches = stats.get("d1_touches") or Counter()
    d4_touches = stats.get("d4_touches") or Counter()
    team_d1 = stats.get("team_d1") or Counter()
    team_d4 = stats.get("team_d4") or Counter()
    # Value-weighted red-zone counters (improvement #4); fall back to
    # the flat counts when a stats dict predates them (old tests).
    rz_value = stats.get("rz_value") or Counter()
    team_rz_value = stats.get("team_rz_value") or Counter()
    rz10_touches = stats.get("rz10_touches") or Counter()
    rz5_touches = stats.get("rz5_touches") or Counter()
    gtg_touches = stats.get("gtg_touches") or Counter()
    qb_gl_rush = stats.get("qb_gl_rush") or Counter()
    cands, warnings, unresolved = [], [], []
    keys = {k for k in off_tds if k[0] == team} | \
           {k for k in rz_touches if k[0] == team} | \
           {k for k in rz_value if k[0] == team} | \
           {k for k in d4_touches if k[0] == team}
    for (t, short) in keys:
        hit = resolve_player(by_team, by_short, team, short)
        if hit is None:
            if (team, short) not in unresolved:
                unresolved.append((team, short))
            continue
        name, pos = hit
        if pos not in SKILL_POS:
            continue
        tds = off_tds.get((team, short), 0)
        rz = rz_touches.get((team, short), 0)
        td_share = tds / team_off_tds[team] if team_off_tds[team] else 0
        # Red-zone share (improvement #4): RZ_ALPHA blends the
        # value-weighted share (a touch inside the 5 is worth ~4.4x
        # a touch at 11-20, measured conversion rates) with the flat
        # touch share. Without value counters the two coincide.
        flat_share = rz / team_rz[team] if team_rz[team] else 0
        if team_rz_value.get(team):
            value_share = (rz_value.get((team, short), 0.0)
                           / team_rz_value[team])
        else:
            value_share = flat_share
        rz_share = RZ_ALPHA * value_share + (1 - RZ_ALPHA) * flat_share
        # Early-drive shares (improvements #1, #3): the player's share
        # of his team's first-4-drive touches and of his team's
        # first-drive touches, each shrunk toward his red-zone share
        # with an EARLY_K-touch pseudo-count (a player with few early
        # touches is not assumed to have none). usageShare blends
        # red-zone, first-4-drive, and drive-1 usage; the top-level
        # 0.5/0.5 split with tdShare is unchanged.
        d4 = d4_touches.get((team, short), 0)
        team_d4_n = team_d4.get(team, 0)
        early4_share = ((d4 + EARLY_K * rz_share) / (team_d4_n + EARLY_K)
                        if team_d4_n else rz_share)
        d1 = d1_touches.get((team, short), 0)
        team_d1_n = team_d1.get(team, 0)
        d1_share = ((d1 + EARLY_K * rz_share) / (team_d1_n + EARLY_K)
                    if team_d1_n else rz_share)
        usage_share = (W_RZ * rz_share + W_D4 * early4_share
                       + W_D1 * d1_share)
        model_share = 0.5 * td_share + 0.5 * usage_share
        trials = len(played.get((team, short), set()))
        c = first_td_count.get((team, short), 0)
        cands.append({
            "n": name, "s": side, "pos": pos,
            "model_share": model_share,
            "td": int(tds),
            "g": int(trials), "c": int(c),
            "trials": int(trials),
            "d1": int(d1),
            "d4": int(d4),
            "rz10": int(rz10_touches.get((team, short), 0)),
            "rz5": int(rz5_touches.get((team, short), 0)),
            "gtg": int(gtg_touches.get((team, short), 0)),
            "qb_gl": int(qb_gl_rush.get((team, short), 0)),
        })
    # Opponent adjustment (improvement #5): multiply each modelShare
    # by the opposing defense's multiplier for the player's position,
    # then renormalize within the team so the shares still sum to 1
    # (team prob x share stays a proper distribution).
    if def_mult:
        for c in cands:
            c["model_share"] *= def_mult.get(c["pos"], 1.0)
        total = sum(c["model_share"] for c in cands)
        if total > 0:
            for c in cands:
                c["model_share"] /= total
    for c in cands:
        adj = 100 * (K_BLEND * c.pop("model_share") + c["c"]) \
            / (K_BLEND + c["trials"]) if (K_BLEND + c["trials"]) else 0
        c["sh"] = round(adj, 1)
    cands.sort(key=lambda c: (-c["sh"], c["n"]))
    players, kept = [], 0
    for c in cands:
        if kept >= 5:
            break
        if nk(c["n"]) in out_status:
            warnings.append(
                f"{gameday} {team} {c['n']} excluded (Out)".strip())
            continue
        if nk(c["n"]) in q_status:
            c["n"] = c["n"] + " (Q)"
        players.append(c)
        kept += 1
    return players, warnings, unresolved


def build(season, week, data_dir, today=None):
    today = today or date.today()
    games = load_games(data_dir, season)
    week_games = [g for g in games
                  if int(g["week"]) == week and g["game_type"] == "REG"]
    completed = [g for g in games if g.get("away_score") not in ("", None)]
    completed_ids = {g["game_id"] for g in completed}

    # Team records (Nov 19): W-L-T from completed regular-season games
    # through the build date, for the By game headers. Computed from the
    # same games.csv the build already loads -- no new fetch. A team
    # with no completed game yet simply gets no record (the page renders
    # the header exactly as before).
    records = team_records(completed, through=today.isoformat())

    # --- team games played / first-offensive-TD counts -------------------
    games_played = Counter()
    for g in completed:
        games_played[g["away_team"]] += 1
        games_played[g["home_team"]] += 1

    pbp = load_pbp(data_dir, season)
    facts = first_td_facts(pbp, completed_ids)
    first_off = Counter()
    n_first_td_games = 0
    n_first_off = 0
    for gid, f in facts.items():
        if f["first_any_off"] is None:
            continue  # game with no TD at all
        n_first_td_games += 1
        if f["first_any_off"]:
            n_first_off += 1
        if f["first_off_team"]:
            first_off[f["first_off_team"]] += 1
    poff = round(n_first_off / n_first_td_games, 4) if n_first_td_games else 0.0

    def team_rate(team):
        return ((first_off[team] + SHRINK_WINS)
                / (games_played[team] + SHRINK_GAMES))

    by_team, by_short = load_players(data_dir)
    stats = compute_player_stats(pbp, completed_ids, facts,
                                 positions_by_team(by_team))
    # Matchup inputs (improvement #2) and per-defense position
    # multipliers (improvement #5), both from the same PBP.
    matchup = compute_team_matchup(pbp, completed_ids)
    def_mults = def_position_multipliers(stats["def_td_by_pos"],
                                         stats["team_def_td"])

    out_status, q_status = load_injuries(data_dir, season, week)
    unresolved = []  # (team, short) that could not be resolved to a player

    # --- build the slate --------------------------------------------------
    targets = [g for g in week_games if not g.get("away_score")]
    if not targets:
        targets = week_games
    dates = {date.fromisoformat(g["gameday"]) for g in targets}
    lines = fetch_lines(dates)

    out_games = []
    warnings = []
    for g in sorted(targets, key=lambda x: (x["gameday"], x["gametime"] or "")):
        away, home = g["away_team"], g["home_team"]
        away_first = team_first_td_prob(
            away, home, team_rate(away), team_rate(home),
            matchup=matchup, line=lines.get((away, home)))
        players = []
        for team, side in ((away, "away"), (home, "home")):
            opp = home if side == "away" else away
            side_players, w, u = rank_team_players(
                team, side, stats, by_team, by_short,
                out_status, q_status, gameday=g["gameday"],
                def_mult=def_mults.get(opp))
            warnings.extend(w)
            for item in u:
                if item not in unresolved:
                    unresolved.append(item)
            players.extend(side_players)
        line = lines.get((away, home))
        if line is None:
            warnings.append(f"no line for {away}@{home}")
        out_games.append({
            "away": away, "home": home,
            "date": g["gameday"],
            "time": fmt_gametime(g.get("gametime")),
            "awayFirstTD": away_first,
            "line": line,
            "players": players,
            **({"awayRec": records[away]} if away in records else {}),
            **({"homeRec": records[home]} if home in records else {}),
        })

    block = {
        "week": week,
        "season": season,
        "as_of": today.isoformat(),
        "poff": poff,
        # Explicit D/ST bucket: the share of first TDs that are NOT
        # offensive. The value is the FITTED poff from 2026 PBP
        # (poff ~0.98, so dst_share ~0.02) — NOT the ~5%
        # league-average figure in the research notes: on 137 completed
        # 2026 games only 1 first TD was a return (0 defensive), so
        # overriding the fit with 5% would invent non-offensive TDs
        # the data does not show. Named explicitly so the page can
        # display it without recomputing.
        "dst_share": round(1 - poff, 4),
        "note": (f"Week {week} First TD — team first-TD prob blends the "
                 f"raw-rate log5 (weight {MATCHUP_W_RAW}) with a matchup "
                 f"race from offensive TDs/drive x opponent defensive "
                 f"TDs allowed/drive x red-zone efficiency "
                 f"(rz_exp={MATCHUP_RZ_EXP}), plus {W_LINE} weight on "
                 f"the spread-implied prob when a line is available, "
                 f"then the fitted home-field shift (+{HOME_LOGIT} "
                 f"logit). Player shares 0.5*TD share + 0.5*usage share "
                 f"(usage = {W_RZ}*red-zone value share "
                 f"+ {W_D4}*first-4-drive share + {W_D1}*drive-1 share, "
                 f"opponent position multipliers gamma={DEF_GAMMA}), "
                 f"history blend K=20. Lines: ESPN/DraftKings. "
                 f"Poff (first TD offensive) = {poff}."),
        "games": out_games,
    }

    # --- anytime TD block (parallel to the First TD slate) ---------------
    # Same games, same top-5 players, same history-blended shares. The
    # only new number is p: Poisson P(>= 1 TD) from the team's expected
    # offensive TDs for the game times the player's share of them.
    lam_league, lam_by_team = team_td_rates(stats, games_played)
    at_games = []
    for g in out_games:
        at_players = []
        for p in g["players"]:
            team = g["away"] if p["s"] == "away" else g["home"]
            at_players.append({
                "n": p["n"], "s": p["s"], "pos": p["pos"],
                "sh": p["sh"],
                "p": anytime_prob(lam_by_team.get(team, lam_league),
                                  p["sh"]),
            })
        at_games.append({
            "away": g["away"], "home": g["home"],
            "date": g["date"], "time": g["time"],
            "players": at_players,
            **({"awayRec": records[g["away"]]}
               if g["away"] in records else {}),
            **({"homeRec": records[g["home"]]}
               if g["home"] in records else {}),
        })
    block["anytime"] = {
        "week": week,
        "season": season,
        "as_of": today.isoformat(),
        "note": (f"Week {week} Anytime TD -- P = 1-exp(-lam), lam = team "
                 f"expected offensive TDs x player share of team TDs. "
                 f"Team rate shrunk 5 games toward league average "
                 f"(lam_league = {lam_league:.3f} off TDs/team-game). "
                 f"Same top-5 players and shares as First TD."),
        "games": at_games,
    }
    return block, {
        "games_played": dict(games_played),
        "first_off_td": dict(first_off),
        "poff_games": (n_first_off, n_first_td_games),
        "lam_league": round(lam_league, 4),
        "records": records,
        "warnings": warnings,
        "unresolved": unresolved,
    }


def merge_into_data_json(data_path, block):
    """Merge a freshly built slate block into data.json's ``nfl`` block.

    Only the slate fields (week, season, as_of, poff, note, games,
    anytime) are replaced. Everything else in the file -- the
    basketball keys and, crucially, ``nfl.track`` and ``nfl.atrack``
    -- passes through untouched. A block that carries no ``anytime``
    (e.g. one built before anytime existed) leaves the stored
    anytime block in place, exactly like ``track``. Refuses a block
    for an EARLIER week than the one already stored (rebuilding the
    same week is allowed).
    """
    with open(data_path) as f:
        data = json.load(f)
    old = data.get("nfl") or {}
    if old.get("week") is not None and block["week"] < old["week"]:
        raise ValueError(
            f"refusing to merge week {block['week']} over stored "
            f"week {old['week']}")
    merged = dict(old)
    merged.update(block)
    if "track" not in block:
        merged["track"] = old.get("track")
    if "anytime" not in block:
        merged["anytime"] = old.get("anytime")
    data["nfl"] = merged
    with open(data_path, "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    return merged


def refresh_slate(data, season, data_dir, today=None):
    """Daily ~11am injury/line refresh of the current week's slate.

    Updates the ``nfl`` block inside ``data`` IN PLACE and returns
    (changed, summary). Rules:
      - Only games that have NOT started yet are touched. A game is
        skipped entirely when games.csv shows a score OR the PBP
        already has plays for it (covers in-progress London games).
      - For a touched game, each side's top 5 is recomputed with the
        same rank_team_players() the build uses, against FRESH
        injuries (force-downloaded) and fresh ESPN lines. Out
        players drop out and the next man moves up; newly
        Questionable/Doubtful players get " (Q)"; cleared players
        lose it.
      - Shares are NEVER re-priced by a refresh: for a team whose
        Week N game has not started, every input to its shares is
        its own completed games, which have not changed since the
        build -- so a recompute is identical by construction. If a
        kept player's share nevertheless moved by more than 0.05
        (a stat correction, or a stale games.csv), that is printed
        as a loud WARNING; the recomputed list still stands, since
        it is the current ranking from the same formula.
      - A missing fresh line never blanks a line: the old line is
        kept and a warning is printed.
      - Date/kickoff (Nov 14): backfilled from the schedule when a
        game lacks them, and never dropped afterwards. The schedule
        is the source of truth, so a refresh sets them to the
        scheduled values (and records a change if they moved).
      - Never touches the basketball keys, ``nfl.track``, poff, or the
        team probabilities. The Anytime TD list mirrors the First TD
        list: when a side's top 5 changes (or its anytime list was
        left stale by an earlier refresh), that side's anytime
        players are rebuilt from the fresh list (same shares, p from
        the team's lam); the anytime block is otherwise untouched.
        ``nfl.as_of`` moves to today only when something actually
        changed.
    """
    today = today or date.today()
    nfl = data.get("nfl") or {}
    if not nfl.get("games"):
        raise ValueError("no nfl slate in data.json -- nothing to refresh")
    week = nfl["week"]

    games = load_games(data_dir, season)
    sched = {(g["away_team"], g["home_team"]): g for g in games
             if int(g["week"]) == week and g["game_type"] == "REG"
             and int(g["season"]) == season}
    pbp = load_pbp(data_dir, season)
    pbp_ids = {r["game_id"] for r in pbp}
    completed_ids = {g["game_id"] for g in games
                     if g.get("away_score") not in ("", None)}
    facts = first_td_facts(pbp, completed_ids)
    by_team, by_short = load_players(data_dir)
    stats = compute_player_stats(pbp, completed_ids, facts,
                                 positions_by_team(by_team))
    # Same opponent multipliers as the build, so a refresh recomputes
    # exactly the ranking the build would have produced from these
    # stats (shares still never re-price by construction -- the inputs
    # are the same completed games). Team probabilities are NOT
    # recomputed here: the line component of team_first_td_prob is
    # frozen at build time, and the displayed line may move without
    # the team prob moving.
    def_mults = def_position_multipliers(stats["def_td_by_pos"],
                                         stats["team_def_td"])
    out_status, q_status = load_injuries(data_dir, season, week, force=True)

    # lam for the anytime mirror (same inputs as the build).
    games_played = Counter()
    for g in games:
        if g["game_id"] in completed_ids:
            games_played[g["away_team"]] += 1
            games_played[g["home_team"]] += 1
    lam_league, lam_by_team = team_td_rates(stats, games_played)

    dates = set()
    for game in nfl["games"]:
        row = sched.get((game["away"], game["home"]))
        if row is not None and not row.get("away_score") \
                and row["game_id"] not in pbp_ids:
            dates.add(date.fromisoformat(row["gameday"]))
    try:
        lines = fetch_lines(dates)
    except Exception as exc:  # lines are best-effort; injuries still apply
        lines = {}
        fetch_warning = f"ESPN lines fetch failed ({exc}) -- keeping old lines"
    else:
        fetch_warning = None

    changes, warnings = [], []
    at_changed = False
    if fetch_warning:
        warnings.append(fetch_warning)
    for game in nfl["games"]:
        away, home = game["away"], game["home"]
        label = f"{away}@{home}"
        row = sched.get((away, home))
        if row is None:
            warnings.append(f"{label}: not in the Week {week} schedule "
                            f"-- left untouched")
            continue
        # Date/kickoff from the schedule (Nov 14): the schedule is the
        # source of truth. A slate built before date/time existed gets
        # them backfilled here; a refresh never drops them, and the
        # schedule never moves them. This runs before the started-game
        # skip so even final games get their date/time.
        sched_date = row["gameday"]
        sched_time = fmt_gametime(row.get("gametime"))
        if game.get("date") != sched_date or game.get("time") != sched_time:
            changes.append(
                f"{label}: date/time {game.get('date')} "
                f"{game.get('time')} -> {sched_date} {sched_time}")
            game["date"], game["time"] = sched_date, sched_time
        if row.get("away_score") or row["game_id"] in pbp_ids:
            continue  # final or in progress -- leave exactly as built
        for team, side in ((away, "away"), (home, "home")):
            stored = [p for p in game.get("players", [])
                      if p.get("s") == side]
            opp = home if side == "away" else away
            fresh, w, u = rank_team_players(
                team, side, stats, by_team, by_short,
                out_status, q_status, gameday=row["gameday"],
                def_mult=def_mults.get(opp))
            warnings.extend(w)
            for item in u:
                warnings.append(f"UNRESOLVED (skipped): {item}")
            stored_by_name = {strip_q(p["n"]): p for p in stored}
            for p in fresh:
                old = stored_by_name.get(strip_q(p["n"]))
                if old is not None and abs(p["sh"] - old["sh"]) > 0.05:
                    warnings.append(
                        f"{label} {team} {p['n']}: share moved "
                        f"{old['sh']} -> {p['sh']} in refresh "
                        f"(stat correction or stale schedule?)")
            if [strip_q(p["n"]) for p in fresh] != \
                    [strip_q(p["n"]) for p in stored] or \
                    [p["n"] for p in fresh] != [p["n"] for p in stored]:
                dropped = [strip_q(p["n"]) for p in stored
                           if strip_q(p["n"]) not in
                           {strip_q(q["n"]) for q in fresh}]
                added = [strip_q(p["n"]) for p in fresh
                         if strip_q(p["n"]) not in stored_by_name]
                changes.append(
                    f"{label} {team}: "
                    + (f"dropped {', '.join(dropped)}; " if dropped else "")
                    + (f"promoted {', '.join(added)}; " if added else "")
                    + "Q marks updated")
                game["players"] = [p for p in game.get("players", [])
                                   if p.get("s") != side] + fresh
                # keep away players before home players, as built
                game["players"].sort(key=lambda p: 0 if p["s"] == "away" else 1)
            # Anytime TD mirrors the First TD list: rebuild this side
            # whenever its anytime names differ from the fresh First TD
            # list. That covers a drop/promotion this run and an
            # anytime list left stale by an earlier refresh (which
            # never touched the block). Kept players keep their stored
            # p unless the side's membership or Q marks changed.
            at_game = next(
                (g for g in (nfl.get("anytime") or {}).get("games", [])
                 if g.get("away") == away and g.get("home") == home),
                None)
            if at_game is not None:
                at_stored = [p for p in at_game.get("players", [])
                             if p.get("s") == side]
                if ([strip_q(p["n"]) for p in at_stored]
                        != [strip_q(p["n"]) for p in fresh]
                        or [p["n"] for p in at_stored]
                        != [p["n"] for p in fresh]):
                    lam = lam_by_team.get(team, lam_league)
                    at_game["players"] = [
                        p for p in at_game.get("players", [])
                        if p.get("s") != side] + [
                        {"n": p["n"], "s": p["s"], "pos": p["pos"],
                         "sh": p["sh"],
                         "p": anytime_prob(lam, p["sh"])}
                        for p in fresh]
                    at_game["players"].sort(
                        key=lambda p: 0 if p["s"] == "away" else 1)
                    at_changed = True
                    changes.append(f"{label} {team} anytime: "
                                   f"synced to First TD list")
        new_line = lines.get((away, home))
        if new_line and new_line != game.get("line"):
            changes.append(f"{label}: line {game.get('line')} -> {new_line}")
            game["line"] = new_line
        elif not new_line and not game.get("line"):
            warnings.append(f"{label}: still no line available")
    if changes:
        nfl["as_of"] = today.isoformat()
    if at_changed and nfl.get("anytime"):
        nfl["anytime"]["as_of"] = today.isoformat()
    return bool(changes), {"week": week, "changes": changes,
                           "warnings": warnings}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, default=None,
                    help="required to build; in --refresh mode defaults "
                         "to the week in data.json")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--data-dir", default=os.path.expanduser(
        "~/workspace/first-basket-model/nfl/data"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--data-json", default="data.json",
                    help="data.json to refresh or merge into")
    ap.add_argument("--refresh", action="store_true",
                    help="daily injury/line refresh of the current slate "
                         "in --data-json; never rebuilds shares")
    ap.add_argument("--merge-into", default=None, metavar="DATA_JSON",
                    help="merge the built slate into this data.json "
                         "(basketball keys + nfl.track preserved)")
    args = ap.parse_args()

    if args.refresh:
        with open(args.data_json) as f:
            data = json.load(f)
        nfl = data.get("nfl") or {}
        if not nfl.get("games"):
            print("FATAL: no nfl slate in data.json -- nothing to refresh",
                  file=sys.stderr)
            return 2
        if args.week is not None and args.week != nfl.get("week"):
            print(f"FATAL: --week {args.week} does not match the slate "
                  f"in data.json (week {nfl.get('week')})", file=sys.stderr)
            return 2
        try:
            changed, summary = refresh_slate(data, args.season, args.data_dir)
        except ValueError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 2
        for w in summary["warnings"]:
            print("WARNING:", w)
        if not changed:
            print(f"Week {summary['week']}: no changes -- "
                  f"{args.data_json} untouched")
            return 0
        with open(args.data_json, "w") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        print(f"Week {summary['week']}: refreshed {args.data_json}")
        for c in summary["changes"]:
            print("  -", c)
        return 0

    if args.week is None:
        print("FATAL: --week is required to build a slate",
              file=sys.stderr)
        return 2
    block, meta = build(args.season, args.week, args.data_dir)
    out = args.out
    if args.merge_into and not out:
        import tempfile
        out = os.path.join(tempfile.gettempdir(),
                           f"week{args.week}_slate.json")
    if not out:
        out = os.path.join(
            os.path.dirname(args.data_dir.rstrip("/")),
            f"week{args.week}_slate.json")
    with open(out, "w") as f:
        json.dump(block, f, indent=1, ensure_ascii=False)
    print(f"wrote {out}: {len(block['games'])} games, "
          f"poff={block['poff']}, lam_league={meta['lam_league']} "
          f"(anytime block: {len(block['anytime']['games'])} games)")
    print(f"first-off-TD games: {meta['poff_games'][0]}/"
          f"{meta['poff_games'][1]}")
    for w in meta["warnings"]:
        print("WARNING:", w)
    for u in meta["unresolved"]:
        print("UNRESOLVED (skipped, no full name/position):", u)
    if args.merge_into:
        try:
            merge_into_data_json(args.merge_into, block)
        except ValueError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 2
        print(f"merged week {args.week} slate into {args.merge_into} "
              f"(basketball keys + nfl.track preserved)")
    return 0


if __name__ == "__main__":
    main()
