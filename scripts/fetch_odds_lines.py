#!/usr/bin/env python3
"""Fetch first-scorer odds lines from The Odds API into data/closing_odds.jsonl.

RESEARCH ONLY (item 10) — prepared, not landed. Nothing here runs until
the repo owner creates a free API key and adds it as the ODDS_API_KEY
GitHub secret; the workflow fails soft (exit 0, warning) without it, so
the slate builds never break on a missing key.

Why this feed: The Odds API's own markets list carries exactly the markets
the blending needs —
  * NFL: player_1st_td  ("1st Touchdown Scorer (Yes/No)")
  * NFL: player_anytime_td ("Anytime Touchdown Scorer (Yes/No)")
  * NBA: player_first_basket ("First Basket Scorer (Yes/No)")
https://the-odds-api.com/sports-odds-data/betting-markets.html
Free Starter tier: 500 credits/month, no card, "All betting markets".
Quota (official v4 docs, https://the-odds-api.com/liveapi/guides/v4/):
  * GET /sports and GET /events are FREE (events gives id + teams +
    commence_time; filter with commenceTimeFrom / commenceTimeTo).
  * GET /events/{id}/odds costs [unique markets returned] x [regions].
    One market (player_1st_td or player_first_basket) x regions=us = 1
    credit per event. Empty responses cost 0.
  * One call per event returns EVERY us bookmaker's market, so prefer
    FanDuel, fall back to DraftKings, then any book with the market —
    no extra calls, no extra credits.
Budget on the free tier: NFL ~16 games/week x 2 markets (~140/month) +
NBA ~10 games/night, once a day (~300/month) = ~440/month, inside 500
— but only because the script fetches each (date, game) ONCE per market:
rows already in the file are skipped, so re-runs and the nightly second
run cost 0 credits. Do NOT add a second daily pull without re-doing this
math; the $30/mo 20K-credit tier is the fallback if the budget breaks.

Verified live Nov 29 (one probe call, after the key existed): FanDuel
publishes player_1st_td AND player_anytime_td through the API. NOT
verified yet: whether FanDuel publishes player_first_basket — the first
live NBA pull is the test. The fallback chain above covers a missing
FanDuel market; if NO us book carries the market, the game is logged and
skipped — never invented, never a dropped slate game (a missing line only
means that game blends on model-only, exactly as today).

Mapping onto the repo's closing_odds.jsonl schema
{"date","game","player","odds","method":"shin"}:
  * date  = game date in America/New_York (commence_time -> ET date).
  * game  = "AWAY@HOME" abbreviations, e.g. ATL@MIN (same as the file).
  * player/odds = the "Yes" outcomes only (name "Yes", description is
    the player name per the API's outcome pattern); price in American
    format, written as "+500" / "-200". Players with no line simply get
    no row from the feed (null rows in the file come from the model
    side via devig.py, not from here).
  * method = "shin", matching the existing rows.
Merge is by (date, game): existing rows for a refreshed (date, game)
are replaced, all other rows untouched, so re-runs never duplicate.
First-TD lines land in data/closing_odds.jsonl; anytime lines land in
data/closing_odds_anytime.jsonl (same schema, separate file so the
first-TD ROI join never sees them). Also writes snapshot JSONs the
devig.py CLI accepts directly ({"GAME": {"Player": "+500", ...}}) so
the blend can run without a paste: data/odds_nfl_YYYY-MM-DD.json /
data/odds_nfl_anytime_YYYY-MM-DD.json / data/odds_nba_YYYY-MM-DD.json.

Blending rule (unchanged): market odds are de-vigged and BLENDED with
model probs via pipeline/scripts/devig.py. This script supplies odds
only; it never replaces model probabilities with market probabilities.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

BASE = "https://api.the-odds-api.com/v4"
ET = ZoneInfo("America/New_York")

SPORTS = {
    "nfl": {"key": "americanfootball_nfl", "market": "player_1st_td",
            "market2": "player_anytime_td"},
    "nba": {"key": "basketball_nba", "market": "player_first_basket"},
}

# Preferred bookmaker first; any us book with the market is acceptable.
BOOK_PREFERENCE = ("fanduel", "draftkings")

NFL_FULL_NAME_TO_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL",
    "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN",
    "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND",
    "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LAR", "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN", "New England Patriots": "NE",
    "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI",
    "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WSH",
}

# NBA full names come from pipeline/scripts/update_results.py
# (FULL_NAME_TO_ABBR) — duplicated here so this script stays standalone.
NBA_FULL_NAME_TO_ABBR = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET", "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM", "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP", "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS", "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA", "Washington Wizards": "WAS",
}


def format_american(price):
    """API price (int, American) -> repo string: +500 / -200."""
    p = int(price)
    return f"+{p}" if p > 0 else str(p)


def game_key(sport, home_team, away_team):
    """Full team names -> 'AWAY@HOME' abbreviation key, e.g. ATL@MIN."""
    table = NFL_FULL_NAME_TO_ABBR if sport == "nfl" else NBA_FULL_NAME_TO_ABBR
    try:
        return f"{table[away_team]}@{table[home_team]}"
    except KeyError as e:
        raise ValueError(f"unknown {sport} team name: {e.args[0]!r}")


def et_date(commence_time):
    """ISO commence_time -> YYYY-MM-DD date in America/New_York."""
    dt = datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
    return dt.astimezone(ET).date().isoformat()


def parse_outcomes(market_key, outcomes):
    """Yes/No player market outcomes -> {player: american-odds string}.

    Documented pattern (v4 docs event-odds example): the player name
    rides in `description`, the side in `name` ("Yes"/"No" for these
    markets). Handles the reverse layout defensively (name = player).
    Only "Yes" prices are lines; "No" is ignored.
    """
    lines = {}
    for o in outcomes or []:
        name = (o.get("name") or "").strip()
        desc = (o.get("description") or "").strip()
        if name.lower() == "yes" and desc:
            player, price = desc, o.get("price")
        elif desc.lower() == "yes" and name:
            player, price = name, o.get("price")
        else:
            continue
        if price is None:
            continue
        lines[player] = format_american(price)
    return lines


def pick_bookmaker(bookmakers, market_key):
    """Prefer FanDuel, then DraftKings, then any book with the market.

    Returns (book_key, {player: odds}) or (None, {}) if no us book
    carries the market for this event.
    """
    by_key = {}
    for b in bookmakers or []:
        for m in b.get("markets", []):
            if m.get("key") == market_key:
                by_key[b.get("key")] = parse_outcomes(
                    market_key, m.get("outcomes"))
    for pref in BOOK_PREFERENCE:
        if by_key.get(pref):
            return pref, by_key[pref]
    for key, lines in by_key.items():
        if lines:
            return key, lines
    return None, {}


def fetch_json(session, url, params):
    r = session.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json(), r.headers


def load_existing(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def merge_rows(existing, date, game, lines):
    """Replace rows for (date, game) with the fresh lines; keep the rest."""
    kept = [r for r in existing
            if not (r.get("date") == date and r.get("game") == game)]
    new = [{"date": date, "game": game, "player": p, "odds": o,
            "method": "shin"} for p, o in sorted(lines.items())]
    return kept + new


def fetch_sport(session, api_key, sport, date_from, date_to, out_path,
                already, dry_run=False, market_key=None):
    """Fetch one sport's lines for events commencing in [date_from, date_to).

    `already` is a set of (date, game) keys present in out_path — those
    events are skipped entirely (0 credits). `market_key` overrides the
    sport's default market (NFL's second market is player_anytime_td).
    Returns (rows_written, credits_spent, snapshot_dict).
    """
    cfg = SPORTS[sport]
    mkt = market_key or cfg["market"]
    params = {"apiKey": api_key,
              "commenceTimeFrom": date_from.astimezone(timezone.utc)
              .isoformat().replace("+00:00", "Z"),
              "commenceTimeTo": date_to.astimezone(timezone.utc)
              .isoformat().replace("+00:00", "Z")}
    events, _ = fetch_json(
        session, f"{BASE}/sports/{cfg['key']}/events", params)
    print(f"[{sport}] {len(events)} events in window "
          f"{date_from.date()}..{date_to.date()} (events endpoint: free)")
    rows = load_existing(out_path)
    snapshot, credits = {}, 0
    now = datetime.now(timezone.utc)
    for ev in events:
        commence = datetime.fromisoformat(
            ev["commence_time"].replace("Z", "+00:00"))
        if commence < now:
            print(f"  {ev.get('away_team')} @ {ev.get('home_team')}: "
                  f"already commenced, skipped (lines closed)")
            continue
        try:
            key = game_key(sport, ev["home_team"], ev["away_team"])
            date = et_date(ev["commence_time"])
        except ValueError as e:
            print(f"  event {ev.get('id')}: {e} — skipped")
            continue
        if (date, key) in already:
            print(f"  {key} {date}: already in "
                  f"{os.path.basename(out_path)}, skipped (0 credits)")
            continue
        if dry_run:
            print(f"  {key} {date}: would fetch event {ev['id']} [{mkt}] "
                  f"(dry run)")
            continue
        odds, headers = fetch_json(
            session,
            f"{BASE}/sports/{cfg['key']}/events/{ev['id']}/odds",
            {"apiKey": api_key, "regions": "us",
             "markets": mkt, "oddsFormat": "american"})
        spent = int(headers.get("x-requests-last", 0) or 0)
        credits += spent
        remaining = headers.get("x-requests-remaining")
        book, lines = pick_bookmaker(odds.get("bookmakers", []), mkt)
        if not lines:
            print(f"  {key} {date}: no us book carries {mkt} "
                  f"(cost {spent}, remaining {remaining}) — skipped, "
                  f"game stays on the slate model-only")
            continue
        print(f"  {key} {date}: {len(lines)} lines via {book} "
              f"(cost {spent}, remaining {remaining})")
        rows = merge_rows(rows, date, key, lines)
        snapshot[key] = lines
        if remaining is not None and int(remaining) < 20:
            print(f"  WARNING: only {remaining} credits left this month — "
                  f"stopping this run early")
            break
    if snapshot and not dry_run:
        with open(out_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return len(snapshot), credits, snapshot


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sport", choices=["nfl", "nba", "auto"],
                    default="auto",
                    help="auto: NBA for today (ET) every run, plus NFL "
                         "window on Tue/Fri runs")
    ap.add_argument("--days-ahead", type=int, default=6,
                    help="NFL window length in days (default 6)")
    ap.add_argument("--out", default="data/closing_odds.jsonl",
                    help="closing_odds.jsonl path (default: "
                         "data/closing_odds.jsonl)")
    ap.add_argument("--out2", default="data/closing_odds_anytime.jsonl",
                    help="anytime-TD lines path (default: "
                         "data/closing_odds_anytime.jsonl)")
    ap.add_argument("--snapshot-dir", default="data",
                    help="where to write the devig.py snapshot JSON")
    ap.add_argument("--probe", action="store_true",
                    help="one cheap check only: list markets FanDuel has "
                         "for the next NFL event (1 credit) and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="list the events that would be fetched; no "
                         "odds calls, no file writes")
    args = ap.parse_args()

    api_key = os.environ.get("ODDS_API_KEY")
    if not api_key:
        # Fail soft: the slate builds must never break on a missing key.
        print("ODDS_API_KEY not set — skipping odds fetch "
              "(slate build continues without lines).")
        return 0

    session = requests.Session()
    session.headers.update({"Accept-Encoding": "gzip"})
    now_et = datetime.now(ET)
    today_start = now_et.replace(hour=0, minute=0, second=0, microsecond=0)
    total_rows, total_credits = 0, 0

    if args.probe:
        cfg = SPORTS["nfl"]
        events, _ = fetch_json(
            session, f"{BASE}/sports/{cfg['key']}/events",
            {"apiKey": api_key,
             "commenceTimeFrom": datetime.now(timezone.utc)
             .isoformat(timespec="seconds").replace("+00:00", "Z")})
        if not events:
            print("probe: no upcoming NFL events listed")
            return 0
        ev = events[0]
        markets, h = fetch_json(
            session,
            f"{BASE}/sports/{cfg['key']}/events/{ev['id']}/markets",
            {"apiKey": api_key, "regions": "us"})
        print(f"probe: next NFL event {ev['away_team']} @ "
              f"{ev['home_team']} ({ev['commence_time']}), "
              f"cost {h.get('x-requests-last')} credit(s)")
        for b in markets.get("bookmakers", []):
            if b.get("key") == "fanduel":
                keys = [m["key"] for m in b.get("markets", [])]
                print(f"probe: fanduel markets: {keys}")
                print("probe: player_1st_td present: "
                      f"{'player_1st_td' in keys}")
                print("probe: player_anytime_td present: "
                      f"{'player_anytime_td' in keys}")
        return 0

    sports = []
    if args.sport in ("nba", "auto"):
        sports.append(("nba", today_start, today_start + timedelta(days=1)))
    if args.sport in ("nfl", "auto"):
        # NFL only on Tue/Fri runs in auto mode (books post Sunday
        # first-TD lines mid-week; Tue is best-effort, Fri is the real
        # pull). Explicit --sport nfl always runs.
        if args.sport == "nfl" or now_et.weekday() in (1, 4):
            sports.append(("nfl", today_start,
                           today_start + timedelta(days=args.days_ahead)))
        else:
            print(f"[nfl] auto mode, {now_et.strftime('%A')}: not a "
                  f"Tue/Fri run — NFL fetch skipped (0 credits)")

    for sport, d_from, d_to in sports:
        # One job per market: NFL fetches first-TD and anytime-TD into
        # separate files (each with its own skip set, so one market's
        # rows never block the other's).
        jobs = [(SPORTS[sport]["market"], args.out, "")]
        if sport == "nfl" and SPORTS["nfl"].get("market2"):
            jobs.append((SPORTS["nfl"]["market2"], args.out2, "_anytime"))
        for mkt, out_path, suffix in jobs:
            already = {(r.get("date"), r.get("game"))
                       for r in load_existing(out_path)}
            try:
                n_events, credits, snapshot = fetch_sport(
                    session, api_key, sport, d_from, d_to, out_path,
                    already, dry_run=args.dry_run, market_key=mkt)
            except requests.RequestException as e:
                # Fail soft: a feed outage must not break the slate build.
                print(f"[{sport}:{mkt}] fetch failed ({e}) — continuing "
                      f"without lines.")
                continue
            total_rows += n_events
            total_credits += credits
            if snapshot and not args.dry_run:
                snap_path = os.path.join(
                    args.snapshot_dir,
                    f"odds_{sport}{suffix}_"
                    f"{today_start.date().isoformat()}.json")
                with open(snap_path, "w") as f:
                    json.dump(snapshot, f, indent=1, sort_keys=True)
                print(f"[{sport}:{mkt}] snapshot for devig.py --odds: "
                      f"{snap_path}")

    print(f"done: {total_rows} game(s) refreshed, "
          f"~{total_credits} credit(s) spent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
