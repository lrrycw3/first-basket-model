#!/usr/bin/env python3
"""Nightly updater for the First Basket Model data.json.

Reads data.json + data/tip_priors.json from the repo, fetches tonight's inputs
from the user's actual sources, rebuilds the slate + track predictions, appends
yesterday's first-basket results to the history log, and writes data.json back.

Sources (the user's, verbatim):
  - Basketball-Reference per-game stats (this season + full 2025-26 for padding)
  - JediBets NBA First Baskets (per-date results + team Tip %)
  - Covers NBA odds board (spread + total; spread = Open, total = median book)
  - Basketball Monster lineups (starters + injury tags; also totals fallback)
  - StatPick first basket (per-center "won X of Y tips")
  - Fox Sports NBA schedule (cross-check only; Covers board is the game list)

Rules:
  - Never invent numbers. If a required input cannot be read, fail loudly
    (non-zero exit + debug artifacts), do not write partial data.
  - History blend uses PER-PLAYER games started (g_i), K=20:
        m_hat_i = (K*m_i + y_i) / (K + g_i)
    NO renormalization (dropped Nov 5 — it would fight the bench-share
    fit and change numbers without basis). g_i is the player's starts in
    the tracked window: a fblog.g entry if the pipeline has tracked his
    starts; 0 for a genuine first-time starter (no first-basket history
    and no post-All-Star / BRef record); otherwise the team-games
    fallback n_T (the established-player default). The initial data.json
    ships with NO g entries at all — do NOT seed g from the seed game
    count (tested: it inflated Bam 17.1% -> 20.0%, because the seed n is
    stale once the log grows the team total). The pipeline creates g
    entries from real Basketball Monster lineups: an established starter
    is initialized at the current team total n_T (the fallback
    approximation, not the stale seed count) and a first-timer at 0, then
    +1 per start. g entries are keyed by plain display name (no injury
    tag).
  - Double-double: pts via the normal approx; reb/ast via the page's
    exact Poisson poisGE (page edit Nov 5). Log-loss floor 0.02 -> 0.01
    and the 9.6% naive baseline are page track constants, not pipeline
    inputs. DD correlation (audit #6) is excluded — no game logs exist.
    The log5 tip formula was already correct (audit #1 was a misread).
  - Calibration logging (audit #3/#4): every night the run appends one
    record per game to data/calibration_log.jsonl (date, teams, awayTip,
    awayRate, homeRate, each starter's model share sh and adjusted share,
    team-first outcome + first-FG scorer, filled the next night). K (20),
    the bench share (4%) and the 45% rate anchor are NOT changed until a
    fit is computed from accumulated log data; the fitter is
    scripts/fit_calibration.py (on demand, not nightly).
  - Tip precedence: StatPick player record > user prior > team 2026-27
    tip wins/games (JediBets stats).
  - Tip formula: r = (wins+5)/(attempts+10);
    awayTip = 100*rA*(1-rH) / (rA*(1-rH) + rH*(1-rA)).
  - All model math mirrors the page's JS exactly (see SCHEMA.md).
"""
import argparse
import difflib
import json
import math
import os
import re
import statistics
import sys
import time
import unicodedata
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

try:  # shrinkage.py sits next to this file; absent in old checkouts.
    from shrinkage import platt_apply
except ImportError:
    # When this module is imported by path (tests, harnesses), its own
    # directory may not be on sys.path yet; retry with it added.
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from shrinkage import platt_apply
    except ImportError:  # pragma: no cover - old checkout without #2
        platt_apply = None

NY = ZoneInfo("America/New_York")
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
K_BLEND = 20
BENCH_SHARE = 96.0  # model shares of the 5 starters sum to ~96%; rest is bench
DD_TOP = 25  # double-double tab shows the top 25 starters by ddProb

# ---------------------------------------------------------------------------
# Team-code normalization. The page uses one set of abbreviations; every source
# has its own quirks. Everything is normalized to the page's codes on ingest.
# ---------------------------------------------------------------------------
PAGE_TEAMS = {
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
}
TEAM_ALIASES = {
    # Basketball-Reference
    "BRK": "BKN", "CHO": "CHA", "PHO": "PHX",
    # Basketball Monster
    "NOR": "NOP",
    # Covers
    "BK": "BKN", "GS": "GSW",
    # JediBets
    "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS",
}
FULL_NAME_TO_ABBR = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW", "Houston Rockets": "HOU",
    "Indiana Pacers": "IND", "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}


def norm_team(code):
    """Normalize any source's team abbreviation to the page's code."""
    code = (code or "").strip().upper()
    if code in PAGE_TEAMS:
        return code
    if code in TEAM_ALIASES:
        return TEAM_ALIASES[code]
    if code in FULL_NAME_TO_ABBR:
        return FULL_NAME_TO_ABBR[code]
    raise ValueError(f"unknown team code: {code!r}")


def nk(x):
    """Name key, mirroring the page's nk() exactly."""
    s = unicodedata.normalize("NFD", str(x))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower()
    s = re.sub(r"\s*\(q\)", "", s)
    s = s.replace(".", "").replace("'", "")
    s = re.sub(r" (jr|iii|ii)$", "", s)
    return s.strip()


# ---------------------------------------------------------------------------
# Player-name aliases. Basketball Monster shortens some first names
# ("Herb Jones"); postasb and Basketball-Reference use the full form
# ("Herbert Jones"). BM starter names are normalized through this map at
# ingest, so stats lookups, the slate display, and the g map all agree.
# Add entries here as new short forms surface — the run fails loudly on
# an unmapped name, which is how the next one gets found.
# ---------------------------------------------------------------------------
PLAYER_ALIASES = {
    "Herb Jones": "Herbert Jones",
    "Alexandre Sarr": "Alex Sarr",
    "Cam Johnson": "Cameron Johnson",
    # Nov 15 run #23: BM shortens Luguentz Dort to "Lu Dort". The fuzzy
    # matcher cannot catch a 2-letter first name (prefix rule needs >= 3
    # letters; difflib "lu dort" vs "luguentz dort" is 0.70 < 0.85).
    "Lu Dort": "Luguentz Dort",
}


# ---------------------------------------------------------------------------
# Fuzzy player-name resolution. Basketball Monster shortens first names
# ("Cam Johnson", "Herb Jones") or uses a fuller form than the stats
# sources ("Alexandre Sarr" vs "Alex Sarr"); an exact miss used to kill
# the run in blend_stats ("no stats anywhere"). PLAYER_ALIASES above wins
# over fuzzy matching. The resolver below is the safety net for the NEXT
# short form: exact nk match first, then a fuzzy match that requires the
# SAME last name and either a first-name prefix (BM's truncation pattern)
# or a difflib ratio >= 0.85 on the full normalized name. Ambiguous
# matches (two candidates tied at the top score) do NOT resolve — the run
# fails loudly on the name instead of blending the wrong player's stats.
#
# Calibration (Nov 7): a full-name difflib ratio of 0.85 alone does NOT
# catch the known cases — "cam johnson" vs "cameron johnson" is 0.846 and
# "alexandre sarr" vs "alex sarr" is 0.783 — which is why the first-name
# prefix rule exists. The prefix rule needs a first name of >= 3 letters
# so a bare initial ("J. Smith") can never match.
# ---------------------------------------------------------------------------
def resolve_player_name(name, universe):
    """Canonical display name for a starter name. universe: {nk: display}.
    Returns (resolved_name, kind) where kind is 'alias', 'exact',
    'fuzzy', or 'none'. Fuzzy matches print a WARNING with both names."""
    if name in PLAYER_ALIASES:
        return PLAYER_ALIASES[name], "alias"
    key = nk(name)
    if key in universe:
        return universe[key], "exact"
    parts = key.split()
    if len(parts) < 2:
        return name, "none"
    first, last = parts[0], parts[-1]
    best, best_score, tied = None, 0.0, False
    for cand_key, disp in universe.items():
        cparts = cand_key.split()
        if len(cparts) < 2 or cparts[-1] != last:
            continue  # never fuzzy-match across different last names
        cfirst = cparts[0]
        if len(first) >= 3 and (cfirst.startswith(first)
                                or first.startswith(cfirst)):
            score = 0.9
        else:
            score = difflib.SequenceMatcher(None, key, cand_key).ratio()
        if score > best_score:
            best, best_score, tied = disp, score, False
        elif score == best_score and score > 0:
            tied = True
    if best is not None and best_score >= 0.85 and not tied:
        print(f"WARNING: fuzzy player-name match: {name!r} -> {best!r} "
              f"(score {best_score:.2f})", file=sys.stderr)
        return best, "fuzzy"
    return name, "none"


def build_player_universe(postasb_players, bref_cur, bref_full, fblog):
    """{nk: display} over every known player name: post-All-Star export,
    both BRef tables, fblog seed + log, and alias targets."""
    universe = {}
    for name in postasb_players:
        universe.setdefault(nk(name), name)
    for tbl in (bref_cur, bref_full):
        for rec in tbl.values():
            universe.setdefault(nk(rec["name"]), rec["name"])
    for v in (fblog.get("seed") or {}).values():
        for name in v.get("p", {}):
            universe.setdefault(nk(name), name)
    for e in fblog.get("log") or []:
        universe.setdefault(nk(e["fg"]), e["fg"])
    for target in PLAYER_ALIASES.values():
        universe.setdefault(nk(target), target)
    return universe


def canonicalize_lineups(bm, universe):
    """Rewrite BM starter names to canonical display names (alias, exact
    nk, or fuzzy). Returns the number of fuzzy resolutions (each already
    logged as a WARNING by resolve_player_name)."""
    fuzzy_n = 0
    for sides in bm.values():
        for side in ("away", "home"):
            for s in sides[side]:
                resolved, kind = resolve_player_name(s["name"], universe)
                if kind == "fuzzy":
                    fuzzy_n += 1
                s["name"] = resolved
    return fuzzy_n


def check_starter_team(name, side_team, bref_cur):
    """Roster check (Nov 15 run #23): a BM starter listed under the wrong
    team must fail loudly instead of blending into the wrong slate.
    bref_cur is the current-season BRef table ({nk: rec with "team"}).
    Returns (ok, actual_team): ok is False only when the current-season
    table affirmatively says the player plays for another team. A player
    missing from the table, or with no team on his record (mid-season
    trade, TOT row), is unverifiable and passes — the check never fails
    on what it cannot know. Last season's postasb team is deliberately
    NOT consulted: an offseason trade would make it stale and a correct
    listing would trip a false alarm."""
    rec = bref_cur.get(nk(name))
    actual = rec.get("team") if rec else None
    if actual is None:
        return True, None
    return actual == side_team, actual


# ---------------------------------------------------------------------------
# HTTP helpers (plain requests first; Playwright only where JS is required)
# ---------------------------------------------------------------------------
class FetchError(Exception):
    pass


def debug_dump(root, name, content, ext="html"):
    path = os.path.join(root, f"debug-{name}.{ext}")
    mode = "wb" if isinstance(content, bytes) else "w"
    with open(path, mode) as f:
        f.write(content)
    return path


def _decode_html(content):
    """Decode a response body as UTF-8. requests guesses ISO-8859-1 when
    the server omits a charset (BRef sends bare 'Content-Type: text/html'),
    which mojibakes non-ASCII names ('Jokić' -> 'JokiÄ\\x87') and silently
    breaks every nk() lookup for diacritic players (Jokić, Dončić,
    Porziņģis, ...). All of this pipeline's sources serve UTF-8."""
    return content.decode("utf-8", errors="replace")


def http_get(url, root, debug_name, timeout=30, retries=2):
    """GET with a browser UA. Raises FetchError (after saving a debug copy
    when a response body exists)."""
    last_exc = None
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 1000:
                return _decode_html(r.content)
            last_exc = FetchError(
                f"{url} -> HTTP {r.status_code} ({len(r.content)} bytes)")
            if r.content:
                debug_dump(root, debug_name, r.content)
        except requests.RequestException as e:
            last_exc = FetchError(f"{url} -> {e}")
        if attempt < retries:
            time.sleep(5)
    raise last_exc


def playwright_fetch(url, root, debug_name, wait_for=None, timeout_ms=60000):
    """Fetch a JS-rendered page with Playwright. Returns (html, screenshot_path).
    Raises FetchError on failure (saves screenshot + HTML first).

    Waits for domcontentloaded, NOT networkidle: ad-heavy pages like Covers
    never go idle (trackers keep the network busy) and goto times out at
    60s — that killed nightly run #2 before Basketball Monster was even
    reached. The wait_for selector gates on the rendered content, with a
    60s budget of its own. It waits for the selector to be ATTACHED, not
    visible: nightly run #3 showed Covers' odds tables present in the DOM
    (5, then 9 matches) but never visible within 60s, so a visibility wait
    times out on a page whose content is already there. A second wait then
    requires the matched elements to actually carry text, so slow JS fill
    is caught before page.content() is read."""
    from playwright.sync_api import sync_playwright
    shot = os.path.join(root, f"debug-{debug_name}.png")
    html_path = os.path.join(root, f"debug-{debug_name}.html")
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(user_agent=UA)
            page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
            if wait_for:
                page.wait_for_selector(wait_for, timeout=60000,
                                       state="attached")
                page.wait_for_function(
                    "() => [...document.querySelectorAll('"
                    + wait_for.replace("'", "\\'")
                    + "')].some(el => (el.textContent || '').trim().length > 100)",
                    timeout=60000)
            page.wait_for_timeout(1500)
            html = page.content()
            page.screenshot(path=shot)
            browser.close()
            return html
    except Exception as e:
        # Best-effort debug capture even on failure.
        try:
            with open(html_path, "w") as f:
                f.write(f"<!-- playwright fetch failed: {e} -->\n")
        except OSError:
            pass
        raise FetchError(f"playwright {url} -> {e} (see {shot} / {html_path})")


# ---------------------------------------------------------------------------
# Source fetchers
# ---------------------------------------------------------------------------
def fetch_jedibets_day(root, day):
    """JediBets tracker for one date. Returns (per_team_rows, games).
    per_team_rows: [{matchup, team, scorer, clock_sec}]
    games: {matchup: [rows]}. Plain HTTP: date is a GET param."""
    url = f"https://jedibets.com/nba-first-baskets?date={day.isoformat()}"
    html = http_get(url, root, f"jedibets-{day.isoformat()}")
    return _parse_jedibets_html(html, day, root=root)


def _parse_jedibets_html(html, day, root=None):
    """Parse a JediBets tracker page (already fetched)."""
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")
    if len(tables) < 2:
        if root:
            debug_dump(root, f"jedibets-{day.isoformat()}", html)
        raise FetchError(f"JediBets {day}: expected 2 tables, found {len(tables)}")
    per_team = tables[1]
    hdrs = [th.get_text(strip=True) for th in per_team.find_all("th")]
    if "First FG" not in hdrs:
        if root:
            debug_dump(root, f"jedibets-{day.isoformat()}", html)
        raise FetchError(f"JediBets {day}: Per-Team table headers unexpected: {hdrs}")
    rows, games, cur_game = [], {}, None
    for tr in per_team.find_all("tr")[1:]:
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) == 5:
            _, matchup, team, _fp, fg = cells
            cur_game = matchup
        elif len(cells) == 3:
            team, _fp, fg = cells
            matchup = cur_game
        else:
            continue
        m = re.match(
            r"(.+?)\s+(?:3pt Shot|Layup|Dunk|Jumper|Hook|Floater|FT[^@]*|Shot)\s*@\s*(\d+):(\d+)",
            fg)
        if not m:
            raise FetchError(f"JediBets {day}: cannot parse first-FG cell: {fg!r}")
        scorer = m.group(1).strip()
        clock = int(m.group(2)) * 60 + int(m.group(3))
        row = {"matchup": matchup, "team": norm_team(team),
               "scorer": scorer, "clock": clock}
        rows.append(row)
        games.setdefault(matchup, []).append(row)
    if not rows:
        raise FetchError(f"JediBets {day}: no per-team rows parsed")
    return rows, games


def fetch_jedibets_team_tips(root):
    """JediBets stats page: team tip wins/games (fallback tip source)."""
    url = "https://jedibets.com/nba-first-basket-stats"
    html = http_get(url, root, "jedibets-stats")
    out = {}
    for m in re.finditer(r'\{[^{}]*"tip_wins"[^{}]*\}', html):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        out[norm_team(d["team_abbr"])] = (int(d["tip_wins"]),
                                           int(d["total_games"]))
    if len(out) < 25:
        debug_dump(root, "jedibets-stats", html)
        raise FetchError(f"JediBets stats: only {len(out)} team tip records")
    return out


def fetch_statpick_tips(root):
    """StatPick first-basket board: per-center 'Won X of Y tips'.
    Returns {nk(name): (wins, attempts)}."""
    url = "https://www.statpick.ai/nba/first-basket"
    html = http_get(url, root, "statpick")
    return _parse_statpick_html(html, root=root)


def _parse_statpick_html(html, root=None):
    """Parse a StatPick board page (already fetched). The tip records read
    like '<TEAM> Tip-off <Name> Won W of N tips' — the team code and the
    'Tip-off' label must be stripped from the captured name, or the nk()
    lookup misses (e.g. 'ORL Tip-off Wendell Carter Jr.' is not Carter)."""
    text = BeautifulSoup(html, "html.parser").get_text(" ")
    text = re.sub(r"\s+", " ", text)
    out, conflicts = {}, []
    for m in re.finditer(
            r"([A-Z][A-Za-z'\.\-]+(?: [A-Z][A-Za-z'\.\-]+){0,3})\s+Won (\d+) of (\d+) tips?",
            text):
        name = m.group(1).strip()
        # Strip a leading team code and/or the 'Tip-off' label.
        name = re.sub(r"^(?:[A-Z]{2,4}\s+)?Tip-off\s+", "", name)
        name = re.sub(r"^[A-Z]{2,4}\s+", "", name)
        w, n = int(m.group(2)), int(m.group(3))
        key = nk(name)
        if key in out and out[key] != (w, n):
            conflicts.append((name, out[key], (w, n)))
        out.setdefault(key, (w, n))
    if conflicts:
        raise FetchError(f"StatPick: conflicting tip records: {conflicts[:3]}")
    if not out:
        if root:
            debug_dump(root, "statpick", html)
        raise FetchError("StatPick: no tip records parsed")
    return out


def fetch_covers_board(root, target_day):
    """Covers NBA odds board. Returns {game_key: {away, home, time,
    spread_open, total_open, totals(list), spreads(list)}} for games on
    target_day. time is the tip-off time from the board (ET, e.g. "7:00
    PM"). spread_open: the Open-column spread from the HOME team's
    perspective (negative = home favored). total_open: Open total.
    totals: per-book totals. Plain HTTP first; Playwright fallback if
    the tables are missing."""
    url = "https://www.covers.com/sport/basketball/nba/odds"
    try:
        html = http_get(url, root, "covers")
        games = _parse_covers_html(html, target_day)
        if games:
            return games
        print("Covers plain HTTP returned no games for today; "
              "trying Playwright", file=sys.stderr)
        debug_dump(root, "covers", html)
    except FetchError as e:
        print(f"Covers plain HTTP failed ({e}); trying Playwright",
              file=sys.stderr)
    html = playwright_fetch(url, root, "covers", wait_for="table")
    games = _parse_covers_html(html, target_day)
    if not games:
        debug_dump(root, "covers", html)
        raise FetchError("Covers: no games parsed from board (plain + Playwright)")
    return games


def _parse_covers_html(html, target_day):
    """Content-based parse of the Covers odds tables. The board renders one
    table per odds type; rows carry the game in the first cell and per-book
    prices in the rest. We merge across tables by (away, home)."""
    soup = BeautifulSoup(html, "html.parser")
    games = {}
    skipped_codes = set()  # Covers codes norm_team() doesn't know — a game
    # dropped here never reaches the slate, so surface it loudly instead
    # of silently skipping the row (BKN@ATL vanished this way: Covers
    # abbreviates Brooklyn as BK, which was missing from TEAM_ALIASES).
    month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                   7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    for table in soup.find_all("table"):
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True)
                     for c in tr.find_all(["td", "th"])]
            if not cells or not cells[0]:
                continue
            first = cells[0]
            m = re.match(
                r"(Today|Nov \d+|Dec \d+|Jan \d+|Feb \d+|Mar \d+|Apr \d+|May \d+|"
                r"Jun \d+|Jul \d+|Aug \d+|Sep \d+|Oct \d+)?,?\s*"
                r"(\d{1,2}:\d{2}(?:\s*[AP]M)?)\s+([A-Z]{2,4})\s+([A-Z]{2,4})\b",
                first)
            if not m:
                continue
            datelabel, _time, away_raw, home_raw = m.groups()
            if datelabel == "Today":
                gday = target_day
            elif datelabel:
                mon = [k for k, v in month_names.items()
                       if v == datelabel[:3]][0]
                gday = date(target_day.year, mon, int(datelabel[4:]))
                if gday < target_day - timedelta(days=1):
                    gday = date(target_day.year + 1, mon, int(datelabel[4:]))
            else:
                continue
            if gday != target_day:
                continue
            try:
                away, home = norm_team(away_raw), norm_team(home_raw)
            except ValueError:
                skipped_codes.add(away_raw if away_raw not in PAGE_TEAMS
                                  and away_raw not in TEAM_ALIASES
                                  else home_raw)
                continue
            key = f"{away}@{home}"
            g = games.setdefault(key, {"away": away, "home": home,
                                       "time": None,
                                       "spread_open": None, "total_open": None,
                                       "totals": [], "spreads": []})
            # Tip-off time, e.g. "7:00 PM" (ET, per the Covers board).
            # First table wins; every table lists the same time.
            if g.get("time") is None:
                g["time"] = " ".join(_time.split())
            # Open total: "o 224.0" in the first cell.
            mo = re.search(r"\bo\s+(\d{2,3}\.\d)\b", first)
            if mo and g["total_open"] is None:
                g["total_open"] = float(mo.group(1))
            # Open spread: bare signed numbers in the first cell (e.g. the
            # Spread table's first cell reads 'ORL PHO +2.5 +2.5 +2.5
            # -2.5 -2.5 -2.5'). The lines are listed in team order — the
            # AWAY team's spread(s) first, then the HOME team's — so the
            # home spread is the second distinct value (or the only value
            # when the cell lists just the home line, as the 9:00 PM table
            # does). Taking the first match would give the away spread
            # (+2.5) with the wrong sign.
            rest = re.sub(r"[ou]\s*\d{2,3}\.\d", " ", first)
            ms = [float(s) for s in re.findall(
                r"(?<!\d)([+-]\d+(?:\.\d)?)(?!\d)", rest)
                if -30 < float(s) < 30]
            if ms and g["spread_open"] is None:
                distinct = []
                for v in ms:
                    if v not in distinct:
                        distinct.append(v)
                if len(distinct) == 2:
                    g["spread_open"] = distinct[1]  # away, then home
                elif len(distinct) == 1:
                    g["spread_open"] = distinct[0]
                else:
                    g["spread_open"] = ms[len(ms) // 2]
            # Per-book cells: totals ("o 222.5") and spreads (bare signed).
            for cell in cells[1:]:
                for mt in re.finditer(r"\bo\s+(\d{2,3}\.\d)\b", cell):
                    g["totals"].append(float(mt.group(1)))
                cleaned = re.sub(r"[ou]\s*\d{2,3}\.\d", " ", cell)
                for s in re.findall(r"(?<!\d)([+-]\d+(?:\.\d)?)(?!\d)", cleaned):
                    try:
                        v = float(s)
                    except ValueError:
                        continue
                    if -30 < v < 30:
                        g["spreads"].append(v)
    if skipped_codes:
        print("WARNING: Covers rows skipped — unknown team code(s) "
              f"{sorted(skipped_codes)}; add them to TEAM_ALIASES or "
              "those games are dropped from the slate",
              file=sys.stderr)
    # Keep only games with an Open spread and at least one total.
    return {k: v for k, v in games.items()
            if v["spread_open"] is not None and (v["totals"] or v["total_open"] is not None)}


def fetch_bm_lineups(root):
    """Basketball Monster lineups (JS-rendered; Playwright).
    Returns {game_key: {'away': [starter dicts], 'home': [starter dicts]}}.
    Each starter: {name, pos, tag} where tag is an injury tag like 'Q', 'GTD',
    'O', or ''.

    Real markup (from the Nov 5, 2026 runner debug dump, debug-bm-lineups.html):
    one <table class="datatable"> per game; row 0 is the header 'AAA @ BBB
    9:00 PM ET ...'; row 1 is the team cells; then one row per position
    [PG, away starter, home starter]. A name cell may carry a status note
    after the name ('S' confirmed starter, 'IN', 'Off Inj'). BM uses PHO
    for Phoenix; keys are normalized to the page's codes (PHO -> PHX)."""
    url = "https://basketballmonster.com/nbalineups.aspx"
    html = playwright_fetch(url, root, "bm-lineups", wait_for="table")
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text("\n")
    # Strategy 1: datatables with the layout above.
    games = {}
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True)
                     for c in tr.find_all(["td", "th"])]
            rows.append(cells)
        _bm_absorb_table(rows, games)
    if games:
        return games
    # Strategy 2: whole-page text scan for lineup blocks.
    _bm_absorb_text(text, games)
    if games:
        return games
    debug_dump(root, "bm-lineups", html)
    raise FetchError("Basketball Monster: no lineups parsed (see debug-bm-lineups.*)")


def _bm_split_name(cell):
    """Split a BM name cell into (name, injury tag). The cell may carry a
    status note after the name: 'S' (confirmed starter), 'IN', 'Off Inj',
    'NOTE' (a Basketball Monster note badge — Nov 13: 'Jeremiah Fears
    NOTE' and 'Domantas Sabonis NOTE' killed the nightly run because the
    suffixed name matched no stats table) — none of those is an injury
    tag, so they are dropped. Only a Q/GTD/O/D/P note becomes a tag."""
    text = " ".join((cell or "").split())  # collapse all whitespace/newlines
    if not text:
        return "", ""
    m = re.match(r"^(.*?)\s*\((Q|GTD|O|D|P)\)\s*$", text)
    if m:
        name = m.group(1).strip()
        if name.endswith(" NOTE"):
            name = name[:-len(" NOTE")].strip()
        return name, m.group(2)
    for suffix, tag in ((" Off Inj", ""), (" IN", ""), (" S", ""),
                        (" NOTE", ""),
                        (" Out", "O"), (" Q", "Q"), (" GTD", "GTD"),
                        (" D", "D"), (" P", "P")):
        if text.endswith(suffix):
            return text[:-len(suffix)].strip(), tag
    return text, ""


def _bm_absorb_table(rows, games):
    """Read one BM datatable as a game: header row 'AAA @ BBB', then one row
    per position with the away starter in cell 1 and the home starter in
    cell 2. Only accepts a table that yields exactly 5 starters per side."""
    teams = None
    for cells in rows:
        for c in cells:
            m = re.search(r"\b([A-Z]{2,3})\s*@\s*([A-Z]{2,3})\b", c or "")
            if m:
                try:
                    a, h = norm_team(m.group(1)), norm_team(m.group(2))
                except ValueError:
                    print(f"BM: unknown team code in header: {m.group(0)!r}",
                          file=sys.stderr)
                    continue
                if a in PAGE_TEAMS and h in PAGE_TEAMS:
                    teams = (a, h)
                    break
        if teams:
            break
    if not teams:
        return games
    away, home = [], []
    for cells in rows:
        if len(cells) < 3:
            continue
        pos = (cells[0] or "").strip()
        if pos not in ("PG", "SG", "SF", "PF", "C"):
            continue
        for side_list, cell in ((away, cells[1]), (home, cells[2])):
            name, tag = _bm_split_name(cell)
            name = PLAYER_ALIASES.get(name, name)
            if name:
                side_list.append({"pos": pos, "name": name, "tag": tag})
    if len(away) == 5 and len(home) == 5:
        games[f"{teams[0]}@{teams[1]}"] = {"away": away, "home": home}
    return games


def _bm_absorb_text(text, games):
    """Fallback: scan the page text for 'TEAM at TEAM' headers + starter lines."""
    return games


def fetch_bref_per_game(root, season, label):
    """Basketball-Reference per-game table for a season (2027 = 2026-27).
    Returns {nk(name): {name, team, g, fgm, pts, reb, ast}}.
    Prefers the TOT row for multi-team players. Plain HTTP first,
    Playwright fallback, then the NBA stats API."""
    url = f"https://www.basketball-reference.com/leagues/NBA_{season}_per_game.html"
    html = None
    try:
        html = http_get(url, root, f"bref-{season}")
        out = _parse_bref_html(html)
        if out:
            return out
    except FetchError:
        pass
    if html:
        debug_dump(root, f"bref-{season}", html)
    try:
        html = playwright_fetch(url, root, f"bref-{season}", wait_for="table")
        out = _parse_bref_html(html)
        if out:
            return out
    except FetchError:
        pass
    # Last resort: NBA stats API.
    return fetch_nba_stats_per_game(root, season, label)


def _parse_bref_html(html):
    """Parse a BRef per-game table. Current BRef markup uses data-stat names
    name_display / team_name_abbr / games / fg_per_g / pts_per_g /
    fg3_per_g / trb_per_g / ast_per_g (the classic player/fg/pts names
    are gone). fg3 is the per-game 3-pointers-made mean (props fallback
    when a player's game log cannot be fetched)."""
    soup = BeautifulSoup(html, "html.parser")
    tbl = soup.find("table", id="per_game_stats")
    if tbl is None:
        return {}
    # Collect every row per player (a traded player has a TOT row plus one
    # row per team). Prefer the TOT row's stats with the most recent team's
    # abbreviation; otherwise use the single/last row.
    per_player = {}
    for tr in tbl.find("tbody").find_all("tr"):
        cells = {}
        for c in tr.find_all(["th", "td"]):
            cells[c.get("data-stat")] = c.get_text(strip=True)
            if c.get("data-stat") == "name_display":
                a = c.find("a")
                if a and a.get("href"):
                    cells["_url"] = a["href"]
        name = cells.get("name_display")
        if not name:
            continue
        team_raw = cells.get("team_name_abbr", "")
        try:
            rec = {"name": name,
                   "team": norm_team(team_raw) if team_raw != "TOT" else None,
                   "g": int(cells.get("games") or 0),
                   "fgm": float(cells.get("fg_per_g") or 0),
                   "pts": float(cells.get("pts_per_g") or 0),
                   "fg3": float(cells.get("fg3_per_g") or 0),
                   "reb": float(cells.get("trb_per_g") or 0),
                   "ast": float(cells.get("ast_per_g") or 0),
                   "url": cells.get("_url"),
                   "_tot": team_raw == "TOT"}
        except (TypeError, ValueError):
            continue
        per_player.setdefault(nk(name), []).append(rec)
    rows = {}
    for key, recs in per_player.items():
        tot = [r for r in recs if r["_tot"]]
        non_tot = [r for r in recs if not r["_tot"]]
        if tot and non_tot:
            best = dict(tot[0])
            best["team"] = non_tot[-1]["team"]  # most recent team
            best.pop("_tot", None)
            rows[key] = best
        else:
            best = dict(recs[-1])
            best.pop("_tot", None)
            rows[key] = best
    return rows


def _parse_bref_standings_html(html):
    """Parse BRef standings tables (confs_standings_E/W) -> {page abbr:
    'W-L'}. Team cells carry a seed suffix ('Philadelphia 76ers(1)')
    and may carry a '*' playoff marker; both are stripped before the
    full-name lookup. A name the pipeline's map does not know is
    skipped, never fatal. Returns {} when the tables are absent."""
    soup = BeautifulSoup(html, "html.parser")
    out = {}
    for tid in ("confs_standings_E", "confs_standings_W"):
        tbl = soup.find("table", id=tid)
        if tbl is None or tbl.find("tbody") is None:
            continue
        for tr in tbl.find("tbody").find_all("tr"):
            cells = {c.get("data-stat"): c.get_text(strip=True)
                     for c in tr.find_all(["th", "td"])}
            name = re.sub(r"(\(\d+\)|\*)+$", "",
                          cells.get("team_name", "")).strip()
            abbr = FULL_NAME_TO_ABBR.get(name) or \
                STANDINGS_NAME_FIXES.get(name)
            if not abbr:
                continue
            try:
                w, l = int(cells["wins"]), int(cells["losses"])
            except (KeyError, TypeError, ValueError):
                continue
            out[abbr] = f"{w}-{l}"
    return out


# BRef standings names the pipeline's FULL_NAME_TO_ABBR does not carry
# (other sources use the short form). Checked Nov 19: this is the only
# one of the 30.
STANDINGS_NAME_FIXES = {"Los Angeles Clippers": "LAC"}


def fetch_bref_standings(root, season=2027):
    """Basketball-Reference standings for the current season
    (season 2027 = 2026-27) -> {page abbr: 'W-L'}. Plain HTTP first,
    Playwright fallback, same pattern as fetch_bref_per_game. Raises
    FetchError when both fail; an empty parse is {} (the caller treats
    it as 'no records', never fatal). One request per attempt, so the
    ~1.5s BRef spacing rule is satisfied trivially."""
    url = (f"https://www.basketball-reference.com/leagues/"
           f"NBA_{season}_standings.html")
    html = None
    try:
        html = http_get(url, root, f"bref-standings-{season}")
        out = _parse_bref_standings_html(html)
        if out:
            return out
    except FetchError:
        pass
    if html:
        debug_dump(root, f"bref-standings-{season}", html)
    html = playwright_fetch(url, root, f"bref-standings-{season}",
                            wait_for="table")
    return _parse_bref_standings_html(html)


def fetch_nba_stats_per_game(root, season, label):
    """Fallback: NBA stats API leaguedashplayerstats (PerGame)."""
    nba_season = f"{season - 1}-{str(season)[-2:]}"  # e.g. 2026-27
    url = ("https://stats.nba.com/stats/leaguedashplayerstats"
           f"?Season={nba_season}&SeasonType=Regular%20Season&PerMode=PerGame"
           "&MeasureType=Base&PlusMinus=N&PaceAdjust=N&Rank=N&Outcome=&"
           "Location=&Month=0&SeasonSegment=&DateFrom=&DateTo=&OpponentTeamID=0"
           "&VsConference=&VsDivision=&GameSegment=&Period=0&ShotClockRange=&"
           "LastNGames=0&GameScope=&PlayerExperience=&PlayerPosition=&StarterBench=")
    headers = {"User-Agent": UA, "Referer": "https://www.nba.com/",
               "Accept": "application/json, text/plain, */*",
               "Accept-Language": "en-US,en;q=0.9",
               "Host": "stats.nba.com", "Connection": "keep-alive"}
    try:
        r = requests.get(url, headers=headers, timeout=30)
        data = r.json()
    except Exception as e:
        raise FetchError(f"NBA stats API {nba_season} -> {e}")
    try:
        headers_row = data["resultSets"][0]["headers"]
        rows = data["resultSets"][0]["rowSet"]
    except (KeyError, IndexError):
        raise FetchError(f"NBA stats API {nba_season}: unexpected payload")
    idx = {h: i for i, h in enumerate(headers_row)}
    out = {}
    for row in rows:
        name = row[idx["PLAYER_NAME"]]
        team = norm_team(row[idx["TEAM_ABBREVIATION"]])
        out[nk(name)] = {"name": name, "team": team,
                         "g": int(row[idx["GP"]]),
                         "fgm": float(row[idx["FGM"]]),
                         "pts": float(row[idx["PTS"]]),
                         "reb": float(row[idx["REB"]]),
                         "ast": float(row[idx["AST"]])}
    if len(out) < 100:
        raise FetchError(f"NBA stats API {nba_season}: only {len(out)} players")
    return out


# ---------------------------------------------------------------------------
# Putback check (forward-only, Nov 7). A first basket that was a putback
# off an offensive rebound was not a designed play for the scorer, so it
# counts 0.5 in the history count c instead of 1. JediBets records WHO
# scored first, not HOW — the how comes from Basketball-Reference
# play-by-play pages, which return HTTP 200 from this VM and the runner
# (stats.nba.com is blocked from both). The check is best-effort: an
# unreachable or unparsable PBP page is a WARNING and the entry is logged
# at full weight — a missed putback check never kills the run. Existing
# fblog seed/log history is NOT backfilled (that would need a PBP fetch
# for every past game); only results scored after this lands carry "w".
# ---------------------------------------------------------------------------
BREF_TEAM_CODES = {"BKN": "BRK", "CHA": "CHO", "PHX": "PHO"}


def bref_team_code(page_code):
    """Page team code -> Basketball-Reference code (BRef uses BRK/CHO/PHO)."""
    return BREF_TEAM_CODES.get(page_code, page_code)


def bref_pbp_url(day, home_team):
    """BRef play-by-play URL: boxscores/pbp/<YYYYMMDD>0<HOME>.html."""
    return ("https://www.basketball-reference.com/boxscores/pbp/"
            f"{day.strftime('%Y%m%d')}0{bref_team_code(home_team)}.html")


_MADE_FG = re.compile(r"\bmakes\s+(?:\d+-pt|dunk|layup|hook|floater)")


def _pbp_events(html):
    """Parse a BRef PBP page into [(side, text)] in game order. side is
    'away'/'home' (which column carried the play). Quarter headers, the
    column header row and the jump-ball row have no play text and are
    skipped. Real markup (verified Nov 7, POR@LAL): 6 columns
    [time, away play, '', score, '', home play]; play text sits in
    column 1 (away) or column 5 (home)."""
    soup = BeautifulSoup(html, "html.parser")
    tbl = soup.find("table", id="pbp")
    if tbl is None:
        raise FetchError("BRef PBP: no pbp table")
    events = []
    for tr in tbl.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 6:
            continue
        away = tds[1].get_text(" ", strip=True)
        home = tds[5].get_text(" ", strip=True)
        if away:
            events.append(("away", away))
        elif home:
            events.append(("home", home))
    return events


def _pbp_first_fg_putbacks(events):
    """First field goal per side -> True if it was a putback. A putback is
    a made basket by the team that missed a shot and grabbed the
    offensive rebound in the same possession: no made basket, defensive
    rebound, turnover or made free throw in between resets the state.
    Free throws never count as a first FG (a missed FT can still set up
    a putback). Returns {side: bool}; a side is absent if no first FG
    was found for it."""
    first = {}
    miss_team = oreb_team = None
    for side, text in events:
        if "free throw" in text:
            if "makes" in text:
                miss_team = oreb_team = None
            elif "misses" in text:
                miss_team, oreb_team = side, None
            continue
        if _MADE_FG.search(text):
            if side not in first:
                first[side] = (miss_team == side and oreb_team == side)
            miss_team = oreb_team = None
            if len(first) == 2:
                break
            continue
        if "misses" in text:
            miss_team, oreb_team = side, None
            continue
        if text.startswith("Offensive rebound"):
            oreb_team = side
            continue
        if (text.startswith("Defensive rebound") or "Turnover" in text
                or text.startswith("Offensive foul")
                or "violation" in text.lower()):
            miss_team = oreb_team = None
    return first


def fetch_bref_pbp_putbacks(root, day, away, home):
    """BRef PBP for one game -> {"putbacks": {side: bool},
    "first_fga": {side: short_name}, "very_first": {"side", "short"},
    "jumpball": {...}} for each side's first FG / first FG attempt,
    plus the game's very first FG attempt and the opening jump ball.
    Best-effort: any failure returns {} with a WARNING (the caller logs
    the entry at full weight and skips the first-shot record for that
    game). The first-FGA record feeds the first-shot table
    (improvement #1); the very-first record feeds the very-first table
    (item 6, Nov 2026); the jump-ball record feeds the jump-ball table
    (improvement #3) and the tap-to table (item 7, Nov 2026); all are
    short names ("L. Doncic") resolved later against the player
    universe."""
    url = bref_pbp_url(day, home)
    try:
        html = http_get(url, root, f"bref-pbp-{day.isoformat()}-{away}-{home}",
                        timeout=20, retries=0)
    except FetchError as e:
        print(f"WARNING: putback check skipped for {away}@{home} {day}: {e}",
              file=sys.stderr)
        return {}
    try:
        events = _pbp_events(html)
        return {"putbacks": _pbp_first_fg_putbacks(events),
                "first_fga": _pbp_first_fga(events),
                "very_first": _pbp_very_first_fga(events),
                "jumpball": _pbp_jumpball(html)}
    except Exception as e:
        print(f"WARNING: putback check unparsable for {away}@{home} {day}: {e}",
              file=sys.stderr)
        return {}


# ---------------------------------------------------------------------------
# First-shot tendency (improvement #1, Nov 2026). Who takes his team's
# first field-goal attempt is the missing middle link of the first-basket
# chain (tip -> first possession -> first shot -> make): season scoring
# cannot see a 30% first-shot player vs a 15% league-average starter
# (HeatCheck guide; StatsBench live model). The table is built from the
# same BRef play-by-play pages the putback check already fetches (one
# per game): the first FG attempt per side. PBP names are short forms
# ("L. Doncic"), resolved against the player universe after it is built
# (last-name + first-initial, exactly one candidate or skipped — never
# guessed). Forward-only from landing, plus the one-off backfill
# (scripts/backfill_firstshot.py) for the logged window. Stored in
# data/firstshot.json (committed by the nightly workflow alongside
# data.json): {"games": {team: games_tracked},
#              "c": {team: {nk_name: first_fga_count}},
#              "seen": ["2026-11-18:UTA@LAL", ...]} — "seen" makes a
# re-run idempotent: a game counted once is never counted again.
# ---------------------------------------------------------------------------
FS_K = 10   # shrinkage games for the first-shot rate (prior = model share)
FS_W = 0.5  # weight on the (shrunk) first-shot rate vs the model share
FS_HALF_LIFE_DAYS = 14  # recency half-life for the first-shot rate
# (item 8, Nov 2026): a first-FGA from this many days ago counts half.
# See apply_first_shot for the backtest note — 14 days is a prior,
# not a fitted value.
# Defaults to fit later from the accumulated table (harness #6): FS_K /
# FS_W are neutral starting values, not fitted constants.

_FGA_RE = re.compile(r"^(.+?)\s+(?:makes|misses)\b")


def _pbp_first_fga(events):
    """First field-goal attempt per side -> short scorer name. events is
    the (side, text) list from _pbp_events, in game order. Free throws
    never count (a team can score first from the line; its first FGA
    still comes later). Returns {side: short_name}; a side is absent
    if no FG attempt was found for it."""
    first = {}
    for side, text in events:
        if side in first:
            continue
        if "free throw" in text:
            continue
        m = _FGA_RE.match(text)
        if m:
            first[side] = m.group(1).strip()
        if len(first) == 2:
            break
    return first


def _pbp_very_first_fga(events):
    """The VERY FIRST field-goal attempt of the game -> {"side": side,
    "short": short_name}, or None when the page records no FG attempt.
    Same free-throw exclusion as _pbp_first_fga. Note this is the
    game's first shot, not necessarily the tip-winner's scripted play:
    when the tip-winner's opening possession dies without a shot
    (turnover, or a shooting foul that sends him to the line first —
    measured 25 of 140 games, Nov 2026), the very-first FGA belongs to
    the other team, and for that team it is also its per-side first
    FGA. So the very-first table is a subset of the first-shot table
    (one side per game), not an independent count."""
    for side, text in events:
        if "free throw" in text:
            continue
        m = _FGA_RE.match(text)
        if m:
            return {"side": side, "short": m.group(1).strip()}
    return None


def resolve_short_name(short, universe):
    """PBP short name ("L. Doncic") -> display name from the universe
    ({nk: display}). Matches on last name + first initial; returns None
    unless exactly one candidate matches (ambiguous or unknown names
    are skipped, never guessed)."""
    key = nk(short)
    parts = key.split()
    if len(parts) < 2:
        return None
    initial, last = parts[0][:1], parts[-1]
    cands = []
    for cand_key, disp in universe.items():
        cparts = cand_key.split()
        if len(cparts) < 2 or cparts[-1] != last:
            continue
        if cparts[0][:1] == initial:
            cands.append(disp)
    if len(cands) == 1:
        return cands[0]
    return None


def load_firstshot(root):
    """Read data/firstshot.json (missing file -> empty table). Tables
    written before Nov 2026 carry no "events" key; they load with an
    empty events list and apply_first_shot falls back to the aggregate
    counts (recency needs dated events)."""
    path = os.path.join(root, "data", "firstshot.json")
    table = {"games": {}, "c": {}, "seen": [], "events": []}
    if os.path.exists(path):
        with open(path) as f:
            table = json.load(f)
        table.setdefault("games", {})
        table.setdefault("c", {})
        table.setdefault("seen", [])
        table.setdefault("events", [])
    return table, path


def save_firstshot(path, table):
    """Atomic write of the first-shot table."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(table, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def fs_game_has_events(table, day_iso, team):
    """True when the table's dated events already cover (day_iso, team)
    — the check the backfill uses to decide whether a game still needs
    its event records (a team plays at most once per day, so
    (date, team) identifies the game)."""
    return any(e.get("d") == day_iso and e.get("t") == team
               for e in (table.get("events") or []))


def _fill_missing_fs_events(table, day_iso, away, home, first_fga,
                            universe):
    """One-time migration (item 8): a game counted before dated events
    existed gets its event records filled in from the same first-FGA
    parse. No-ops once the game is covered; unresolvable names are
    skipped, never guessed."""
    for side, short in (first_fga or {}).items():
        team = away if side == "away" else home
        if fs_game_has_events(table, day_iso, team):
            continue
        disp = resolve_short_name(short, universe)
        if disp is None:
            continue
        table.setdefault("events", []).append(
            {"d": day_iso, "t": team, "p": nk(disp)})


def accumulate_firstshot(table, day_iso, away, home, first_fga, universe):
    """Add one game's first-FGA records to the table. first_fga is
    {side: short_name} from _pbp_first_fga. Returns (added, skipped):
    added = sides successfully attributed, skipped = sides whose short
    name could not be resolved (WARNING printed). A game already in
    table["seen"] adds nothing to the counts (idempotent re-runs), but
    still gets any missing dated event records filled in (item 8
    migration). Each attributed side also appends one dated event
    {"d", "t", "p"} used by the recency weighting in
    apply_first_shot."""
    key = f"{day_iso}:{away}@{home}"
    if key in table["seen"]:
        _fill_missing_fs_events(table, day_iso, away, home, first_fga,
                                universe)
        return 0, 0
    table["seen"].append(key)
    added, skipped = 0, 0
    for side, short in (first_fga or {}).items():
        team = away if side == "away" else home
        disp = resolve_short_name(short, universe)
        if disp is None:
            print(f"WARNING: first-shot: cannot resolve {short!r} "
                  f"({team}, {day_iso}); game counted for the other side "
                  f"only", file=sys.stderr)
            skipped += 1
            continue
        table["games"][team] = table["games"].get(team, 0) + 1
        c = table["c"].setdefault(team, {})
        c[nk(disp)] = c.get(nk(disp), 0) + 1
        table.setdefault("events", []).append(
            {"d": day_iso, "t": team, "p": nk(disp)})
        added += 1
    return added, skipped


def apply_first_shot(shares, fs_table, team, as_of=None):
    """Blend one team's model shares with the (shrunk) first-shot rate.
    shares: {name: share_percent} for the 5 starters. The first-shot
    rate for a player is (att + FS_K * model_share) / (games + FS_K) —
    shrunk toward his model share, so with no first-shot data the input
    passes through unchanged. The blend is (1 - FS_W) * model + FS_W *
    shrunk rate, renormalized to the original share sum: first-shot
    reallocates share among starters and never moves the bench share.
    Returns {name: share_percent rounded to 1 decimal}.

    Recency (item 8, Nov 2026): when as_of (an ISO date) is given and
    the table carries dated events, att/games are exponential-decay
    weighted counts with half-life FS_HALF_LIFE_DAYS instead of the
    season-long aggregates — a game from half_life days ago counts
    half, so a role change (new starter, star returning) moves the
    rate within ~a week instead of being diluted by a month of old
    games. As the season grows the effective sample caps at about
    half_life / ln 2 (~20 games at 14 days). Without as_of or without
    events the season-long aggregates are used, exactly as before.
    Backtest (44 calibration games, Nov 6-13): half-lives 7-30d all
    land within noise of the aggregate (dLL -0.0003 to -0.0043/game,
    every 95% CI straddles 0), so 14 days is a prior, not a fit — the
    window is too short to identify a half-life, and the grid's drift
    toward shorter half-lives is mostly the FS blend itself getting
    weaker (FS_W=0 scores -0.021/game vs FS_W=0.5 on the same 41
    games), not a recency signal. 14 days is the middle of the grid:
    neutral on the backtest, fast enough to catch a role change."""
    games = (fs_table.get("games") or {}).get(team, 0)
    c = (fs_table.get("c") or {}).get(team, {})
    decayed = _fs_decayed_counts(fs_table, team, as_of) \
        if as_of is not None else None
    total_m = sum(shares.values()) / 100.0
    if total_m <= 0:
        return dict(shares)
    out = {}
    for name, sh in shares.items():
        m = sh / 100.0
        if decayed is not None:
            att_map, games_eff = decayed
            att = att_map.get(nk(name), 0.0)
            f_hat = (att + FS_K * m) / (games_eff + FS_K)
        else:
            att = c.get(nk(name), 0)
            f_hat = (att + FS_K * m) / (games + FS_K)
        out[name] = (1 - FS_W) * m + FS_W * f_hat
    s = sum(out.values())
    if s > 0:
        scale = total_m / s
        out = {n: v * scale for n, v in out.items()}
    return {n: round(v * 100, 1) for n, v in out.items()}


def _fs_decayed_counts(fs_table, team, as_of):
    """(att, games) for one team with exponential-decay weights as of
    an ISO date, from the table's dated events. att is {nk_name:
    weighted takes}; games is the total weight (effective games).
    Returns None when the table carries no dated events (the caller
    then uses the season-long aggregates). Events dated after as_of
    are excluded — the count is walk-forward by construction."""
    events = fs_table.get("events") or []
    if not events:
        return None
    try:
        ref = date.fromisoformat(as_of)
    except (ValueError, TypeError):
        return None
    att, games = {}, 0.0
    for e in events:
        if e.get("t") != team:
            continue
        try:
            age = (ref - date.fromisoformat(e["d"])).days
        except (ValueError, KeyError, TypeError):
            continue
        if age < 0:
            continue
        w = 0.5 ** (age / FS_HALF_LIFE_DAYS)
        att[e["p"]] = att.get(e["p"], 0.0) + w
        games += w
    return att, games


# ---------------------------------------------------------------------------
# Very-first-FGA table (item 6, Nov 2026). The existing first-shot table
# tracks who takes his team's first shot; this second, sharper table
# tracks who took the VERY FIRST field-goal attempt of the game — the
# scripted opening play — built from the same BRef PBP pages. It is a
# subset of the first-shot table (one side per game: the team that shot
# first), so it is blended in as a second stage on top of the
# first-shot-blended shares, shrunk toward those shares. Stored in
# data/veryfirst.json, same shape as data/firstshot.json ({"games":
# {team: games where that team took the very first FGA}, "c": {team:
# {nk_name: takes}}, "seen": [...], "events": [{"d", "t", "p"}]}).
# The opening play IS more concentrated than the per-side first shot
# (top player takes 47% of his team's very-first FGAs vs 37% of its
# per-side first FGAs, 175 games Oct 26-Nov 18 2026), but the backtest
# on the 44-game calibration log says blending it in does not help
# predict the SCORER — the opener misses 57% of the time and someone
# else scores first — so the weight is small: VF_W=0.10 is neutral
# (dLL +0.0003/game, 95% CI [-0.007, +0.007], 18 better / 23 worse
# over 41 scored games) and larger weights drift worse (VF_W=0.25:
# +0.0016; VF_W=0.5: +0.007). The table stays live and accumulating so
# the weight can be re-fit when the log is bigger.
# ---------------------------------------------------------------------------
VF_K = 10    # shrinkage games for the very-first rate (prior = FS share)
VF_W = 0.10  # weight on the (shrunk) very-first rate vs the FS share


def load_veryfirst(root):
    """Read data/veryfirst.json (missing file -> empty table)."""
    path = os.path.join(root, "data", "veryfirst.json")
    table = {"games": {}, "c": {}, "seen": [], "events": []}
    if os.path.exists(path):
        with open(path) as f:
            table = json.load(f)
        table.setdefault("games", {})
        table.setdefault("c", {})
        table.setdefault("seen", [])
        table.setdefault("events", [])
    return table, path


def save_veryfirst(path, table):
    """Atomic write of the very-first-FGA table."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(table, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def accumulate_veryfirst(table, day_iso, away, home, very_first, universe):
    """Add one game's very-first-FGA record to the table. very_first is
    {"side": side, "short": short_name} from _pbp_very_first_fga (or
    None when the page recorded no FG attempt). Returns (added,
    skipped): added is 1 when the take was attributed, skipped is 1
    when the short name could not be resolved (WARNING printed) or
    there was no very-first attempt. A game already in table["seen"]
    adds nothing (idempotent re-runs). Only the team that took the
    game's first shot gets a game counted."""
    key = f"{day_iso}:{away}@{home}"
    if key in table["seen"]:
        return 0, 0
    table["seen"].append(key)
    if not very_first:
        return 0, 1
    team = away if very_first["side"] == "away" else home
    disp = resolve_short_name(very_first["short"], universe)
    if disp is None:
        print(f"WARNING: very-first: cannot resolve "
              f"{very_first['short']!r} ({team}, {day_iso}); game skipped",
              file=sys.stderr)
        return 0, 1
    table["games"][team] = table["games"].get(team, 0) + 1
    c = table["c"].setdefault(team, {})
    c[nk(disp)] = c.get(nk(disp), 0) + 1
    table.setdefault("events", []).append(
        {"d": day_iso, "t": team, "p": nk(disp)})
    return 1, 0


def apply_very_first(shares, vf_table, team):
    """Blend one team's (already first-shot-blended) shares with the
    (shrunk) very-first-FGA rate. The very-first rate for a player is
    (takes + VF_K * input_share) / (games + VF_K) — shrunk toward his
    input share, so with no very-first data the input passes through
    unchanged. The blend is (1 - VF_W) * input + VF_W * shrunk rate,
    renormalized to the original share sum: very-first reallocates
    share among starters and never moves the bench share. Returns
    {name: share_percent rounded to 1 decimal}."""
    games = (vf_table.get("games") or {}).get(team, 0)
    c = (vf_table.get("c") or {}).get(team, {})
    total_m = sum(shares.values()) / 100.0
    if total_m <= 0:
        return dict(shares)
    out = {}
    for name, sh in shares.items():
        m = sh / 100.0
        att = c.get(nk(name), 0)
        f_hat = (att + VF_K * m) / (games + VF_K)
        out[name] = (1 - VF_W) * m + VF_W * f_hat
    s = sum(out.values())
    if s > 0:
        scale = total_m / s
        out = {n: v * scale for n, v in out.items()}
    return {n: round(v * 100, 1) for n, v in out.items()}


# ---------------------------------------------------------------------------
# Jump-ball table (improvement #3, Nov 2026). Jumper-level tip records
# from the same BRef play-by-play pages the putback/first-shot checks
# already fetch (one per game): the opening jump ball names both jumpers
# ("M. Bamba vs. W. Kessler") and who gains possession ("L. Doncic
# gains possession"). The possession-gainer is NOT necessarily a jumper
# (a tip can be tipped to a teammate), so the winning TEAM is resolved
# from the gainer's name against the two teams' rosters, and the win is
# credited to that team's jumper. The table is the pipeline's own
# jumper-level tip source: it backs up StatPick (which 403s sometimes)
# and covers jumpers StatPick never lists. Stored in data/jumptip.json
# (committed by the nightly workflow): {"games": {team: n},
# "jumps": {team: {nk_jumper: attempts}},
# "wins": {team: {nk_jumper: wins}}, "seen": [...]} — "seen" makes
# re-runs idempotent, like the first-shot table.
# ---------------------------------------------------------------------------
_JB_RE = re.compile(r"Jump ball:\s*(.+?)\s+vs\.\s+(.+?)\s*\(\s*(.+?)\s+"
                    r"gains possession\)")


def _pbp_jumpball(html):
    """Opening jump ball from a BRef PBP page -> {"jumpers": (a, b),
    "winner": w} (short names), or None. The jump-ball row is a single
    colspan cell, so it is scanned separately from _pbp_events (which
    only reads the two play columns). Verified on the real Nov 18
    UTA@LAL page: \"Jump ball: M. Bamba vs. W. Kessler
    ( L. Doncic gains possession)\"."""
    soup = BeautifulSoup(html, "html.parser")
    tbl = soup.find("table", id="pbp")
    if tbl is None:
        return None
    for cell in tbl.find_all(["td", "th"]):
        text = cell.get_text(" ", strip=True)
        m = _JB_RE.search(text)
        if m:
            return {"jumpers": (m.group(1).strip(), m.group(2).strip()),
                    "winner": m.group(3).strip()}
    return None


def load_jumptip(root):
    """Read data/jumptip.json (missing file -> empty table)."""
    path = os.path.join(root, "data", "jumptip.json")
    table = {"games": {}, "jumps": {}, "wins": {}, "seen": []}
    if os.path.exists(path):
        with open(path) as f:
            table = json.load(f)
        for k in ("games", "jumps", "wins"):
            table.setdefault(k, {})
        table.setdefault("seen", [])
    return table, path


def save_jumptip(path, table):
    """Atomic write of the jump-ball table."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(table, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def _resolve_nk_team(short, team_of):
    """PBP short name -> (nk_key, team) via a {nk: team} roster map.
    Same last-name + first-initial rule as resolve_short_name; None
    unless exactly one candidate matches."""
    key = nk(short)
    parts = key.split()
    if len(parts) < 2:
        return None
    initial, last = parts[0][:1], parts[-1]
    cands = []
    for cand_key, team in team_of.items():
        cparts = cand_key.split()
        if len(cparts) < 2 or cparts[-1] != last:
            continue
        if cparts[0][:1] == initial:
            cands.append((cand_key, team))
    if len(cands) == 1:
        return cands[0]
    return None


def accumulate_jumptip(table, day_iso, away, home, jumpball, team_of):
    """Add one game's jump ball to the table. jumpball is the dict from
    _pbp_jumpball; team_of is {nk: team} covering both teams' players
    (bref_cur + postasb in the nightly run). Each jumper's team gets
    +1 attempt for its jumper; the winner's team gets +1 win for ITS
    jumper. A game already in table["seen"] adds nothing. If any of the
    three names cannot be resolved to exactly one player, the whole
    game is skipped (a WARNING is printed) — a half-record would
    corrupt the rates. Returns (added, skipped)."""
    key = f"{day_iso}:{away}@{home}"
    if key in table["seen"]:
        return 0, 0
    table["seen"].append(key)
    if not jumpball:
        return 0, 1
    resolved = []
    for short in list(jumpball["jumpers"]) + [jumpball["winner"]]:
        r = _resolve_nk_team(short, team_of)
        if r is None:
            print(f"WARNING: jump-ball: cannot resolve {short!r} "
                  f"({away}@{home}, {day_iso}); game skipped",
                  file=sys.stderr)
            return 0, 1
        resolved.append(r)
    (j1_key, j1_team), (j2_key, j2_team), (_w_key, w_team) = resolved
    if j1_team == j2_team or w_team not in (j1_team, j2_team):
        print(f"WARNING: jump-ball: inconsistent teams for "
              f"{away}@{home} on {day_iso}; game skipped", file=sys.stderr)
        return 0, 1
    for jkey, jteam in ((j1_key, j1_team), (j2_key, j2_team)):
        table["games"][jteam] = table["games"].get(jteam, 0) + 1
        j = table["jumps"].setdefault(jteam, {})
        j[jkey] = j.get(jkey, 0) + 1
    w_key = j1_key if w_team == j1_team else j2_key
    w = table["wins"].setdefault(w_team, {})
    w[w_key] = w.get(w_key, 0) + 1
    return 1, 0


def jumptip_record(table, name, team):
    """(wins, attempts) for one jumper from the table, or None when the
    jumper has no recorded jumps. The K=16 padding in tip_pct handles
    small samples, so a single recorded jump is usable."""
    jumps = (table.get("jumps") or {}).get(team, {})
    att = jumps.get(nk(name), 0)
    if att <= 0:
        return None
    wins = (table.get("wins") or {}).get(team, {}).get(nk(name), 0)
    return wins, att


# ---------------------------------------------------------------------------
# Tip tap-to table (item 7, Nov 2026). The jump-ball row DOES record
# where the won tip goes: "(X gains possession)" names the player who
# first controls the ball — the tap recipient. This table records that
# gainer per tip-win, keyed by the gainer's team (resolved through the
# roster map, like the jump-ball table). Stored in data/tiptap.json,
# same shape as data/jumptip.json ({"games": {team: tip wins},
# "c": {team: {nk_name: gains}}, "seen": [...], "events": [...]}).
# The table is live and accumulating, but the weight is ZERO: the
# backtest rejects the factor. The recipient is usually a guard (he is
# one of the two jumpers in only 7% of 147 parsed jump balls), he
# takes the first shot himself only 19% of the time, and he scores the
# first FG at BELOW his model share (8.1% vs a 19.9% mean share over
# 37 calibration-log games; 14.4% over all 175 games). Tilting the
# tip-winner's first-shot shares toward the tap distribution hurts
# log-loss at every tested setting (TAP_K=2/5/10 x TAP_W=0.5/1.0:
# dLL +0.002 to +0.045/game, 15 better / 26 worse in every row) and
# tilting AWAY hurts too (TAP_W=-0.5: +0.023). So TAP_W=0.0: the
# tilt is a no-op and the shares pass through unchanged. The machinery
# stays in place (table + tilt function + nightly wiring) so the
# weight can be re-fit from the accumulating table when the log is
# bigger — a one-constant change.
# ---------------------------------------------------------------------------
TAP_K = 10   # shrinkage pseudo-games for the tap rate (prior = share)
TAP_W = 0.0  # weight on the tap-to distribution (0.0 = rejected, see above)


def load_tiptap(root):
    """Read data/tiptap.json (missing file -> empty table)."""
    path = os.path.join(root, "data", "tiptap.json")
    table = {"games": {}, "c": {}, "seen": [], "events": []}
    if os.path.exists(path):
        with open(path) as f:
            table = json.load(f)
        table.setdefault("games", {})
        table.setdefault("c", {})
        table.setdefault("seen", [])
        table.setdefault("events", [])
    return table, path


def save_tiptap(path, table):
    """Atomic write of the tip tap-to table."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(table, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def accumulate_tiptap(table, day_iso, away, home, jumpball, team_of):
    """Add one game's tap-to record to the table. jumpball is the dict
    from _pbp_jumpball; team_of is {nk: team} covering both teams'
    players. The gainer's team is the tip-winning team, so that team
    gets +1 tip win and the gainer gets +1 gain. Returns (added,
    skipped): added is 1 on a recorded gain, skipped is 1 when the
    jump ball is missing, the gainer cannot be resolved to exactly
    one player, or the gainer's team is neither side (WARNING
    printed). A game already in table["seen"] adds nothing
    (idempotent re-runs). Unlike accumulate_jumptip, only the winner
    needs to resolve — an ambiguous jumper does not block the tap
    record."""
    key = f"{day_iso}:{away}@{home}"
    if key in table["seen"]:
        return 0, 0
    table["seen"].append(key)
    if not jumpball:
        return 0, 1
    r = _resolve_nk_team(jumpball["winner"], team_of)
    if r is None:
        print(f"WARNING: tap-to: cannot resolve "
              f"{jumpball['winner']!r} ({away}@{home}, {day_iso}); "
              f"game skipped", file=sys.stderr)
        return 0, 1
    w_key, w_team = r
    if w_team not in (away, home):
        print(f"WARNING: tap-to: gainer's team {w_team} is neither side "
              f"for {away}@{home} on {day_iso}; game skipped",
              file=sys.stderr)
        return 0, 1
    table["games"][w_team] = table["games"].get(w_team, 0) + 1
    c = table["c"].setdefault(w_team, {})
    c[w_key] = c.get(w_key, 0) + 1
    table.setdefault("events", []).append(
        {"d": day_iso, "t": w_team, "p": w_key})
    return 1, 0


def tap_distribution(tap_table, shares, team):
    """Shrunk tap-to rates {name: fraction} for one team: (gains +
    TAP_K * model_share) / (tip_wins + TAP_K), shrunk toward the
    player's (already FS/VF-blended) share. Returns None when the team
    has no recorded tip wins yet (the caller then leaves the shares
    unchanged)."""
    games = (tap_table.get("games") or {}).get(team, 0)
    if not games:
        return None
    c = (tap_table.get("c") or {}).get(team, {})
    out = {}
    for name, sh in shares.items():
        m = sh / 100.0
        out[name] = (c.get(nk(name), 0) + TAP_K * m) / (games + TAP_K)
    return out


def apply_tiptap(shares, tap_table, team, tip_win_prob):
    """Tilt one team's shares toward who gains the tip. The tap only
    matters on the tip-win path, so the tilt is scaled by the team's
    tip-win probability: blended = share + tip_win_prob * TAP_W *
    (tap_rate - share), renormalized to the original share sum (the
    tilt reallocates share among starters and never moves the bench
    share). tip_win_prob is the team's tip-win probability as a
    fraction (awayTip/100 for the away team). A floor of 0.1 share
    points keeps a large negative tilt from ever producing a negative
    or zero probability. Returns {name: share_percent rounded to 1
    decimal}. With TAP_W=0.0 this returns the input unchanged."""
    if TAP_W == 0.0:
        return dict(shares)
    tap = tap_distribution(tap_table, shares, team)
    if tap is None:
        return dict(shares)
    total_m = sum(shares.values()) / 100.0
    if total_m <= 0:
        return dict(shares)
    out = {}
    for name, sh in shares.items():
        m = sh / 100.0
        out[name] = max(m + tip_win_prob * TAP_W * (tap[name] - m),
                        0.001)
    s = sum(out.values())
    if s > 0:
        scale = total_m / s
        out = {n: v * scale for n, v in out.items()}
    return {n: round(v * 100, 1) for n, v in out.items()}


# ---------------------------------------------------------------------------
# Jumper heights (improvement #3). Darko's tip work: height +4in =
# 63.2% tip win, i.e. a logit shift of ln(0.632/0.368)/4 = 0.135 per
# inch of height difference. data/jumper_heights.json ({nk: inches})
# is built by scripts/build_jumper_heights.py from the ESPN roster API
# (reachable from this VM and from Actions) and committed as a static
# file — heights do not change mid-season. A missing file or a missing
# jumper means no height shift (the tip falls back to the padded
# record alone); the run never fails on heights.
# ---------------------------------------------------------------------------
HEIGHT_LOGIT_PER_IN = 0.135


def load_jumper_heights(root):
    """{nk: inches} from data/jumper_heights.json (missing -> {})."""
    path = os.path.join(root, "data", "jumper_heights.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            raw = json.load(f)
        return {nk(k): float(v) for k, v in raw.items()
                if isinstance(v, (int, float)) and 60 <= v <= 96}
    except Exception as e:
        print(f"WARNING: jumper_heights.json unreadable ({e}); no height "
              f"shift", file=sys.stderr)
        return {}


def height_logit_shift(h_away, h_home):
    """Logit shift for the AWAY jumper's tip probability from the height
    difference, or 0.0 when either height is unknown."""
    if h_away is None or h_home is None:
        return 0.0
    return HEIGHT_LOGIT_PER_IN * (h_away - h_home)


def apply_logit_shift(pct, shift):
    """Apply a logit shift to a percentage (0-100) -> percentage."""
    if shift == 0.0:
        return pct
    p = min(max(pct / 100.0, 1e-6), 1 - 1e-6)
    logit = math.log(p / (1 - p)) + shift
    return 100 / (1 + math.exp(-logit))


def bref_boxscore_url(day, home_team):
    """BRef box-score URL: boxscores/<YYYYMMDD>0<HOME>.html."""
    return ("https://www.basketball-reference.com/boxscores/"
            f"{day.strftime('%Y%m%d')}0{bref_team_code(home_team)}.html")


def _parse_boxscore_html(html, want_fg3=False):
    """Parse a BRef box-score page into {nk_name: (pts, reb, ast)} — or,
    with want_fg3, (pts, reb, ast, fg3) for the props track fill.

    Reads both teams' "Basic Box Score" tables (id box-<TEAM>-game-basic).
    DNP rows have no stat cells and Team Totals rows are not players;
    both are skipped. A player who did not record a stat still gets a
    row with 0s, so a missing name means "not in the box score at all".
    """
    soup = BeautifulSoup(html, "html.parser")
    out = {}
    for table in soup.find_all("table", id=re.compile(r"^box-.*-game-basic$")):
        for row in table.find_all("tr"):
            name_cell = row.find("th", {"data-stat": "player"})
            if name_cell is None:
                continue
            name = name_cell.get_text(strip=True)
            if not name or name in ("Team Totals", "Player"):
                continue
            cells = {td.get("data-stat"): td.get_text(strip=True)
                     for td in row.find_all("td")}
            if "pts" not in cells:
                continue  # DNP / inactive row

            def _num(key):
                try:
                    return int(float(cells.get(key) or 0))
                except ValueError:
                    return 0

            if want_fg3:
                out[nk(name)] = (_num("pts"), _num("trb"), _num("ast"),
                                 _num("fg3"))
            else:
                out[nk(name)] = (_num("pts"), _num("trb"), _num("ast"))
    return out


def fetch_bref_boxscore(root, day, away, home, want_fg3=False):
    """BRef box score for one game -> {nk_name: (pts, reb, ast)} — or
    (pts, reb, ast, fg3) with want_fg3=True.

    Best-effort: any failure returns {} with a WARNING (the caller
    leaves those DD entries unscored for that night).
    """
    url = bref_boxscore_url(day, home)
    try:
        html = http_get(url, root, f"bref-box-{day.isoformat()}-{away}-{home}",
                        timeout=20, retries=0)
    except FetchError as e:
        print(f"WARNING: box-score fetch skipped for {away}@{home} {day}: {e}",
              file=sys.stderr)
        return {}
    try:
        return _parse_boxscore_html(html, want_fg3=want_fg3)
    except Exception as e:
        print(f"WARNING: box score unparsable for {away}@{home} {day}: {e}",
              file=sys.stderr)
        return {}


def is_double_double(pts, reb, ast):
    """True when at least two of pts/reb/ast reach 10."""
    return sum(1 for v in (pts, reb, ast) if v >= 10) >= 2


def build_track_dd(dd_ranked):
    """Frozen DD predictions for tonight's track night.

    Takes dd_ranked (top DD_TOP, with _p probabilities) and returns the
    list stored on the night: name without injury tag, team, model
    probability (4 dp), the means the probability was computed from,
    and act=None until tomorrow night's run fills it from box scores.
    """
    return [{"n": re.sub(r"\s*\([A-Z]+\)$", "", d["n"]), "t": d["t"],
             "p": round(d["_p"], 4),
             "p_cop": (round(d["_p_cop"], 4)
                       if d.get("_p_cop") is not None else None),
             "pts": d["pts"], "reb": d["reb"], "ast": d["ast"],
             "act": None} for d in dd_ranked[:DD_TOP]]


def fill_dd_actuals(night, yesterday, matchups, fetch_box):
    """Fill 'act' on a track night's DD entries from box scores.

    ``matchups`` maps "Full Away at Full Home" -> (away_code, home_code)
    (the same map the putback check builds). ``fetch_box(away, home)``
    returns {nk_name: (pts, reb, ast)} for that game ({} on failure).
    Returns (filled, warnings). Never raises for a missing page or a
    missing player line: those entries simply stay unscored.
    """
    filled, warnings = 0, []
    entries = night.get("dd") or []
    if not entries:
        return 0, []
    for m, (aw, hm) in sorted(matchups.items()):
        pending = [e for e in entries
                   if e.get("act") is None and e.get("t") in (aw, hm)]
        if not pending:
            continue
        box = fetch_box(aw, hm)
        if not box:
            continue
        for e in pending:
            key = nk(re.sub(r"\s*\([A-Z]+\)$", "", e["n"]))
            got = box.get(key)
            if got is None:
                warnings.append(f"no box-score line for {e['n']} "
                                f"({e['t']}) on {yesterday}")
                continue
            pts, reb, ast = got[:3]  # 4-tuples (with fg3) also accepted
            e["act"] = {"pts": pts, "reb": reb, "ast": ast,
                        "hit": is_double_double(pts, reb, ast)}
            filled += 1
    return filled, warnings


# ---------------------------------------------------------------------------
# Matchup-adjusted double-double means (Nov 7). A DD-list player's
# season-average rebounds/assists are shrunk toward how he has played
# against TONIGHT'S opponent:
#     adjusted = (n*matchup_mean + 5*season_mean) / (n + 5)
# with n = matchup games found — this season first, then last season if
# fewer than 3, most recent meetings, up to 8 total. 5 meetings = 50/50,
# 1 meeting barely moves it, 0 meetings = season means unchanged. The
# exact-Poisson DD calc then runs on the ADJUSTED means; nothing else in
# the DD math changes. Source: BRef player game logs
# (/players/<initial>/<slug>/gamelog/<season>/, table
# player_game_log_reg). Only the top-25 DD players' logs are fetched,
# ~1s apart; any failure is a WARNING + season-means fallback, never
# fatal. The player page URL comes from the BRef per-game table's name
# link (captured in _parse_bref_html as rec["url"]).
# ---------------------------------------------------------------------------
MATCHUP_K = 5
MATCHUP_MAX_GAMES = 8
MATCHUP_MIN_CURRENT = 3


def gamelog_url(player_url, season):
    """Player page URL (/players/x/xxxxxx01.html) -> game-log URL for a
    BRef season (2027 = 2026-27, 2026 = 2025-26)."""
    base = (player_url[:-len(".html")] if player_url.endswith(".html")
            else player_url)
    return f"https://www.basketball-reference.com{base}/gamelog/{season}/"


def _parse_mp(text):
    """BRef game-log minutes ("32:15") -> float minutes; None when
    missing or unparseable (DNP rows carry no minutes)."""
    if not text:
        return None
    try:
        parts = text.strip().split(":")
        if len(parts) == 2:
            return float(parts[0]) + float(parts[1]) / 60.0
        return float(parts[0])
    except (ValueError, TypeError):
        return None


def _parse_gamelog_html(html):
    """Parse a BRef player game-log page into
    [{date, opp, trb, ast, pts, fg3, mp}] in chronological order. Rows
    without a parseable date or trb/ast (DNP, inactive, header/footer)
    are skipped. opp is normalized to the page's team codes (BRef uses
    BRK/CHO/PHO). pts/fg3 default to 0.0 when a game row lacks them, so
    a real game is never dropped for a missing shooting column. mp is
    minutes played (None when the row carries none)."""
    soup = BeautifulSoup(html, "html.parser")
    tbl = soup.find("table", id="player_game_log_reg")
    if tbl is None:
        raise FetchError("BRef game log: no player_game_log_reg table")
    games = []
    for tr in tbl.find_all("tr"):
        cells = {}
        for c in tr.find_all(["th", "td"]):
            cells[c.get("data-stat")] = c.get_text(strip=True)
        d = cells.get("date") or ""
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", d):
            continue
        try:
            opp = norm_team(cells.get("opp_name_abbr") or "")
            trb = float(cells.get("trb"))
            ast = float(cells.get("ast"))
        except (ValueError, TypeError):
            continue

        def _f(key):
            try:
                return float(cells.get(key))
            except (ValueError, TypeError):
                return 0.0

        games.append({"date": d, "opp": opp, "trb": trb, "ast": ast,
                      "pts": _f("pts"), "fg3": _f("fg3"),
                      "mp": _parse_mp(cells.get("mp"))})
    return games


def fetch_bref_gamelog(root, player_url, season):
    """One season of a player's game log. Raises FetchError on failure."""
    url = gamelog_url(player_url, season)
    html = http_get(url, root, f"bref-gamelog-{season}", timeout=20,
                    retries=0)
    return _parse_gamelog_html(html)


def _matchup_means(games, opponent, max_n=MATCHUP_MAX_GAMES):
    """Most recent games vs opponent (up to max_n): (n, mean_trb,
    mean_ast). games are chronological; the most recent are at the end."""
    vs = [g for g in games if g["opp"] == opponent][-max_n:]
    if not vs:
        return 0, None, None
    return (len(vs),
            sum(g["trb"] for g in vs) / len(vs),
            sum(g["ast"] for g in vs) / len(vs))


def blend_matchup(season_mean, matchup_mean, n, k=MATCHUP_K):
    """Shrinkage blend: (n*matchup + k*season) / (n + k). n=0 -> season."""
    return (n * matchup_mean + k * season_mean) / (n + k) if n else season_mean


def adjust_dd_for_matchup(name, opponent, season_reb, season_ast,
                          url_map, root, fetch=fetch_bref_gamelog):
    """Adjusted (reb, ast, n, matchup_reb, matchup_ast) for one DD-list
    player. url_map: {nk: player page URL} from the BRef tables. Any
    resolution/fetch failure is a WARNING + season means (n=0)."""
    key = nk(re.sub(r"\s*\([A-Z]+\)$", "", name))
    url = url_map.get(key)
    if not url:
        print(f"WARNING: matchup adjustment skipped for {name}: "
              f"no BRef player page resolved", file=sys.stderr)
        return season_reb, season_ast, 0, None, None
    try:
        cur = fetch(root, url, 2027)
    except Exception as e:
        print(f"WARNING: matchup adjustment skipped for {name}: "
              f"2026-27 game log unreadable: {e}", file=sys.stderr)
        return season_reb, season_ast, 0, None, None
    n, m_reb, m_ast = _matchup_means(cur, opponent)
    if n < MATCHUP_MIN_CURRENT:
        time.sleep(1.0)  # polite delay between BRef game-log pages
        try:
            prev = fetch(root, url, 2026)
        except Exception as e:
            print(f"WARNING: matchup adjustment for {name}: last-season "
                  f"game log unreadable ({e}); using {n} current-season "
                  f"meeting(s)", file=sys.stderr)
            prev = []
        pn, pm_reb, pm_ast = _matchup_means(
            prev, opponent, MATCHUP_MAX_GAMES - n)
        if pn:
            if n:
                m_reb = (n * m_reb + pn * pm_reb) / (n + pn)
                m_ast = (n * m_ast + pn * pm_ast) / (n + pn)
            else:
                m_reb, m_ast = pm_reb, pm_ast
            n += pn
    if not n:
        return season_reb, season_ast, 0, None, None
    return (blend_matchup(season_reb, m_reb, n),
            blend_matchup(season_ast, m_ast, n),
            n, m_reb, m_ast)


# ---------------------------------------------------------------------------
# Model math (mirrors the page's JS exactly; see SCHEMA.md)
# ---------------------------------------------------------------------------
def first_poss(a, b):
    return a / (a + b - a * b)


def game_calc(away_tip, away_rate, home_rate):
    t, a, h = away_tip / 100.0, away_rate / 100.0, home_rate / 100.0
    away_first = t * first_poss(a, h) + (1 - t) * (1 - first_poss(h, a))
    return away_first, 1 - away_first


def fair_odds(p):
    if p <= 0:
        return "—"
    if p >= 1:
        return "-inf"
    if p >= 0.5:
        return "-" + str(round(100 * p / (1 - p)))
    return "+" + str(round(100 * (1 - p) / p))


def _norm_ge(mean, sd, k):
    # P(X >= k) for a normal, with the page's continuity correction (k - 0.5).
    z = (k - 0.5 - mean) / sd
    return 0.5 * (1 - math.erf(z / math.sqrt(2)))


def _pois_ge(mean, k):
    # P(X >= k) for Poisson(mean) — the page's poisGE, used for rebounds
    # and assists since the Nov 5 page edit (pts still uses the normal).
    c, t = 0.0, math.exp(-mean)
    for i in range(k):
        c += t
        t *= mean / (i + 1)
    return 1 - c


def dd_prob(pts, reb, ast):
    pp = _norm_ge(pts, max(3.0, 0.28 * pts + 2), 10)
    pr = _pois_ge(reb or 0, 10)
    pa = _pois_ge(ast or 0, 10)
    return pp * pr + pp * pa + pr * pa - 2 * pp * pr * pa


# ---------------------------------------------------------------------------
# Gaussian-copula double-double (improvement #7, parallel field only).
# The live DD probability stays dd_prob (independent marginals) — the
# page recomputes it from the means, and the copula must not move the
# live number until its correlation matrix is FIT from real game logs
# and validated out of sample (research §7: compare joint NLL vs the
# independent model; keep the simpler model if the copula does not
# improve it). The machinery lives in dd-fit/fit_dd.py (validated on
# synthetic data; Monte Carlo, seed 42): Normal pts marginal,
# negative-binomial reb/ast marginals, pooled correlation matrix R.
# data/dd_copula.json is written by `fit_dd.py --write-params` once the
# BRef fetch (dd-fit/fetch_logs.py) has produced real logs — the fetch
# runs from this VM, no Mac run needed. Until that file exists, p_cop is
# None everywhere and the run is unaffected.
# Landing the file ALSO needs numpy on the nightly runner (pip install
# numpy in workflows/nightly.yml) — without it the import below fails
# softly (WARNING, p_cop None) and the run continues.
# ---------------------------------------------------------------------------
def load_dd_copula(root):
    """{"R": 3x3, "phi_reb": float, "phi_ast": float} from
    data/dd_copula.json, or None. Invalid files warn and return None."""
    path = os.path.join(root, "data", "dd_copula.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            raw = json.load(f)
        R = raw["R"]
        phi_reb, phi_ast = float(raw["phi_reb"]), float(raw["phi_ast"])
        if (len(R) != 3 or any(len(row) != 3 for row in R)
                or any(abs(R[i][i] - 1.0) > 1e-9 for i in range(3))
                or any(abs(R[i][j]) >= 1.0
                       for i in range(3) for j in range(3) if i != j)
                or not (phi_reb > 0 and phi_ast > 0)):
            raise ValueError("malformed R / phi")
        return {"R": [[float(v) for v in row] for row in R],
                "phi_reb": phi_reb, "phi_ast": phi_ast}
    except Exception as e:
        print(f"WARNING: dd_copula.json unreadable ({e}); p_cop disabled",
              file=sys.stderr)
        return None


def dd_prob_copula(pts, reb, ast, params, root, n_mc=100000):
    """(p_cop, se) via the Gaussian copula in dd-fit/fit_dd.py, or
    (None, None) when params is None, numpy is unavailable, or the
    import fails. Deterministic (seed 42 in fit_dd)."""
    if params is None:
        return None, None
    try:
        dd_fit_dir = os.path.join(root, "dd-fit")
        if dd_fit_dir not in sys.path:
            sys.path.insert(0, dd_fit_dir)
        import fit_dd  # noqa: E402
    except ImportError as e:
        print(f"WARNING: copula unavailable ({e}); p_cop disabled",
              file=sys.stderr)
        return None, None
    d = {"pts": pts, "reb": reb, "ast": ast}
    return fit_dd.dd_copula(d, params["R"], params["phi_reb"],
                            params["phi_ast"], n_mc=n_mc)


# ---------------------------------------------------------------------------
# Player props: points + threes (Nov 13). Manual-entry lines on the page:
# the pipeline supplies each player's scoring distribution (points mean +
# SD from season game logs; threes mean from the same logs) and a
# reference line (nearest .5 to the mean — the model's median line, NOT a
# book line). The page computes P(over) live from the distribution when
# the user types a line, using the same normGE/poisGE math as the DD tab.
# The track record freezes the reference-line call each night and scores
# it against the box score the next night, like the DD track.
# ---------------------------------------------------------------------------
PROPS_TOP = 40  # props table covers the top 40 starters by points mean


def ref_line(mean):
    """Nearest .5 line to a mean. The .5 lines sit exactly at the
    midpoint of each unit interval, so the nearest one is always
    floor(mean) + 0.5 — and it is always a half-point line (no pushes).
    (A round-to-nearest-half would be wrong here: for mean 24.8 it
    rounds to 25.0 and bumps to 25.5, but 24.5 is closer.)"""
    return math.floor(mean) + 0.5


def _mean_sd(values):
    """(mean, sample SD, n) for a list of numbers; SD needs n >= 2."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0, n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var), n


def props_stats_from_log(games):
    """(pts_mean, pts_sd, fg3_mean, n) from parsed game-log games."""
    pm, psd, n = _mean_sd([g["pts"] for g in games])
    fm, _, _ = _mean_sd([g["fg3"] for g in games])
    return pm, psd, fm, n


def props_minutes_from_log(games):
    """Minutes-first inputs (improvement #7, Fourth & Value recipe):
    (mp_mean, mp_recent, ppm). mp_mean is mean minutes over the log;
    mp_recent is mean minutes over the last 5 logged games (the role
    the player is actually playing now); ppm is points per minute over
    the whole log. Returns (None, None, None) when the log carries no
    minutes (old fixtures, or a source without an MP column) — the
    caller then falls back to the plain per-game mean. The log is in
    chronological order, so the last 5 entries are the most recent."""
    with_mp = [g for g in games if g.get("mp") is not None]
    if not with_mp:
        return None, None, None
    total_mp = sum(g["mp"] for g in with_mp)
    if total_mp <= 0:
        return None, None, None
    total_pts = sum(g["pts"] for g in with_mp)
    mp_mean = total_mp / len(with_mp)
    recent = with_mp[-5:]
    mp_recent = sum(g["mp"] for g in recent) / len(recent)
    return mp_mean, mp_recent, total_pts / total_mp


def props_minutes_from_log(games):
    """Minutes-first inputs (improvement #7, Fourth & Value recipe):
    (mp_mean, mp_recent, ppm). mp_mean is mean minutes over the log;
    mp_recent is mean minutes over the last 5 logged games (the role
    the player is actually playing now); ppm is points per minute over
    the whole log. Returns (None, None, None) when the log carries no
    minutes (old fixtures, or a source without an MP column) — the
    caller then falls back to the plain per-game mean. The log is in
    chronological order, so the last 5 entries are the most recent."""
    with_mp = [g for g in games if g.get("mp") is not None]
    if not with_mp:
        return None, None, None
    total_mp = sum(g["mp"] for g in with_mp)
    if total_mp <= 0:
        return None, None, None
    total_pts = sum(g["pts"] for g in with_mp)
    mp_mean = total_mp / len(with_mp)
    recent = with_mp[-5:]
    mp_recent = sum(g["mp"] for g in recent) / len(recent)
    return mp_mean, mp_recent, total_pts / total_mp


def assumed_pts_sd(pts_mean):
    """Fallback SD when no game log could be fetched — the same assumed
    spread the DD points model uses (0.28*mean + 2, min 3.0)."""
    return max(3.0, 0.28 * pts_mean + 2)


def build_props(all_starters, url_map, bref_cur, root,
                fetch=fetch_bref_gamelog):
    """Tonight's props players: top PROPS_TOP starters by blended points
    mean, each with a season game log (best-effort, 1s polite delay).
    Returns (players, warnings). A failed log fetch falls back to the
    blended season mean + assumed SD for points, and the BRef per-game
    3PM mean for threes when available; a player with no threes source
    gets fg3=None (points-only row on the page)."""
    ranked = sorted(all_starters, key=lambda s: -s[2][1])[:PROPS_TOP]
    players, warnings = [], []
    first = True
    for name, team, vals in ranked:
        _fgm, pts_mean, _reb, _ast = vals
        pname = re.sub(r"\s*\([A-Z]+\)$", "", name)
        key = nk(pname)
        pts, sd, fg3, g, fg3g = pts_mean, assumed_pts_sd(pts_mean), None, 0, 0
        mp_out, ppm_out = None, None  # minutes-first fields (improvement #7)
        url = url_map.get(key)
        log = None
        if url:
            if not first:
                time.sleep(1.0)  # polite delay between BRef game-log pages
            first = False
            try:
                log = fetch(root, url, 2027)
            except Exception as e:
                warnings.append(f"props log unreadable for {name}: {e}")
        if log:
            pm, psd, fm, n = props_stats_from_log(log)
            if n:
                pts, fg3, g, fg3g = pm, fm, n, n
                sd = psd if psd > 0 else assumed_pts_sd(pm)
                # Minutes-first (improvement #7): project points as
                # (points per minute) x (recent mean minutes) instead of
                # the season per-game mean, so a role/minutes change
                # moves the projection immediately. Falls back to the
                # per-game mean when the log carries no minutes.
                _mp_mean, mp_recent, ppm = props_minutes_from_log(log)
                if mp_recent is not None and ppm is not None:
                    pts = ppm * mp_recent
                    mp_out, ppm_out = round(mp_recent, 1), round(ppm, 2)
                else:
                    mp_out, ppm_out = None, None
        if fg3 is None:
            rec = bref_cur.get(key) or {}
            if rec.get("fg3") is not None:
                fg3 = round(rec["fg3"], 2)
                fg3g = rec.get("g") or 0
        if fg3 is not None and fg3 <= 0:
            # A player who made no threes in the sample has no threes
            # market: P(over 0.5) would be exactly 0, a degenerate
            # probability the validation gate rightly rejects (run #20:
            # Isaiah Hartenstein). Points-only row instead.
            fg3, fg3g = None, 0
        line_pts = ref_line(pts)
        entry = {"n": pname, "t": team, "pts": round(pts, 1),
                 "sd": round(sd, 1), "g": g,
                 "mp": mp_out, "ppm": ppm_out,
                 "fg3": (round(fg3, 2) if fg3 is not None else None),
                 "fg3g": fg3g,
                 "line_pts": line_pts,
                 "p_pts": round(_norm_ge(pts, sd, int(line_pts + 0.5)), 4),
                 "line_fg3": None, "p_fg3": None}
        if fg3 is not None:
            line_fg3 = ref_line(fg3)
            entry["line_fg3"] = line_fg3
            entry["p_fg3"] = round(_pois_ge(fg3, int(line_fg3 + 0.5)), 4)
        players.append(entry)
    return players, warnings


def build_track_props(players):
    """Frozen props calls for tonight's track night: one entry per player
    per market (points + threes where available) at the reference line,
    with the model P(over). act=None until tomorrow night's run fills it
    from box scores."""
    out = []
    for p in players:
        out.append({"n": p["n"], "t": p["t"], "mkt": "pts",
                    "line": p["line_pts"], "p": p["p_pts"], "act": None})
        if p.get("fg3") is not None:
            out.append({"n": p["n"], "t": p["t"], "mkt": "fg3",
                        "line": p["line_fg3"], "p": p["p_fg3"],
                        "act": None})
    return out


def fill_props_actuals(night, yesterday, matchups, fetch_box):
    """Fill 'act' on a track night's props entries from box scores.
    fetch_box(away, home) returns {nk_name: (pts, reb, ast, fg3)}.
    Returns (filled, warnings). Never raises: missing pages/players stay
    unscored, mirroring fill_dd_actuals."""
    filled, warnings = 0, []
    entries = night.get("props") or []
    if not entries:
        return 0, []
    for m, (aw, hm) in sorted(matchups.items()):
        pending = [e for e in entries
                   if e.get("act") is None and e.get("t") in (aw, hm)]
        if not pending:
            continue
        box = fetch_box(aw, hm)
        if not box:
            continue
        for e in pending:
            key = nk(re.sub(r"\s*\([A-Z]+\)$", "", e["n"]))
            got = box.get(key)
            if got is None:
                warnings.append(f"no box-score line for {e['n']} "
                                f"({e['t']}) on {yesterday}")
                continue
            pts, _reb, _ast, fg3 = got
            val = pts if e["mkt"] == "pts" else fg3
            e["act"] = {"val": val, "hit": val > e["line"]}
            filled += 1
    return filled, warnings


def tip_pct(wins_a, att_a, wins_h, att_h):
    """Log5 tip probability from shrunk rates. Returns away win %.
    Padding is +8/+16 (K=16 pseudo-attempts at 50%): the tip rate
    needs only ~16 jumps of padding (Darko tip work; research Nov 2026)
    — the old +5/+10 over-shrunk established jumpers. Pinned values
    recomputed on the change: tip_pct(27,38,2,8)=72.1 (was 75.9),
    tip_pct(40,55,8,30)=79.6 (was 82.4), tip_pct(61,84,5,7)=63.1
    (was 62.3)."""
    ra = (wins_a + 8) / (att_a + 16)
    rh = (wins_h + 8) / (att_h + 16)
    return 100 * ra * (1 - rh) / (ra * (1 - rh) + rh * (1 - ra))


def build_history(fblog):
    """Fold seed + log into {team: {'n': games, 'c': {nk_name: firsts}}}."""
    hist = {}
    for team, v in (fblog.get("seed") or {}).items():
        hist[team] = {"n": int(v["n"]), "c": {nk(p): int(c)
                                              for p, c in v["p"].items()}}
    for e in fblog.get("log") or []:
        h = hist.setdefault(e["t"], {"n": 0, "c": {}})
        h["n"] += 1
        key = nk(e["fg"])
        # Log entries carry a weight ("w", default 1): a first basket that
        # was a putback off an offensive rebound counts 0.5 (see the
        # putback check). The page's blend accepts fractional c, but the
        # page's own log accumulation must sum (e.w || 1) for the display
        # to match — see PROBE_NOTES.md (page one-liner, Nov 7).
        h["c"][key] = h["c"].get(key, 0) + float(e.get("w", 1))
    return hist


def blend_stats(name, postasb_nk, bref_cur, bref_full):
    """Blend one player's per-game stats: post-All-Star 2025-26 (padded with
    full-season 2025-26 when < 15 post-break games) + current season.
    Weight w = g/(g+15), or g/(g+8) on a new team.
    postasb_nk is keyed by nk(name); bref tables are keyed by nk(name).
    Returns (fgm, pts, reb, ast) or raises FetchError when no stats exist."""
    post = postasb_nk.get(nk(name))
    cur = bref_cur.get(nk(name))
    full = bref_full.get(nk(name))
    cur_team = cur["team"] if cur else None
    cur_g = cur["g"] if cur else 0
    # Base (last season).
    base, base_team = None, None
    if post:
        base_team = post[0]
        post_n = (float(post[2]), float(post[3]), float(post[4]), float(post[5]))
        if post[1] >= 15:
            base = post_n
        elif full:
            full_n = (full["fgm"], full["pts"], full["reb"], full["ast"])
            gp = post[1]
            base = tuple((gp * post_n[i] + (15 - gp) * full_n[i]) / 15
                         for i in range(4))
        else:
            base = post_n
    elif full:
        base = (full["fgm"], full["pts"], full["reb"], full["ast"])
        base_team = full["team"]
    cur_n = None
    if cur:
        cur_n = (cur["fgm"], cur["pts"], cur["reb"], cur["ast"])
    if base is None and cur_n is None:
        raise FetchError(f"no stats anywhere for {name}")
    if cur_n is None or cur_g == 0:
        return base
    if base is None:
        return cur_n
    new_team = (base_team is None) or (cur_team != base_team)
    w = cur_g / (cur_g + 8) if new_team else cur_g / (cur_g + 15)
    return tuple((1 - w) * base[i] + w * cur_n[i] for i in range(4))


def compute_shares(blended_fgm):
    """shares = 96 * FGM^0.75 / sum(FGM^0.75) over the 5 starters.
    blended_fgm: {name: fgm}. Returns {name: share rounded to 1 decimal}."""
    raw = {n: (max(f, 0.01) ** 0.75) for n, f in blended_fgm.items()}
    total = sum(raw.values())
    return {n: round(BENCH_SHARE * v / total, 1) for n, v in raw.items()}


def score_rates(spread_home, total):
    """Score rates from the line. spread_home: spread from the HOME team's
    perspective (negative = home favored). Returns (away_rate, home_rate)
    rounded to 1 decimal. rate = 90 * implied team total / game total."""
    s = abs(spread_home)
    if spread_home < 0:  # home favored
        home_imp, away_imp = (total + s) / 2, (total - s) / 2
    else:  # away favored (or pick'em)
        away_imp, home_imp = (total + s) / 2, (total - s) / 2
    return (round(90 * away_imp / total, 1),
            round(90 * home_imp / total, 1))


def resolve_tip_record(name, team, statpick, priors, team_tips,
                       jumptip=None):
    """Tip record for one jumper. Precedence: StatPick > user prior >
    own jump-ball table (improvement #3) > team. The jump-ball table is
    the pipeline's own accumulating log, so it sits below the deliberate
    sources (StatPick, user priors) and above the team record — it only
    fires when neither deliberate source lists the jumper.
    Returns ((wins, attempts), source)."""
    key = nk(name)
    if key in statpick:
        return statpick[key], "statpick"
    for pname, rec in priors.items():
        if nk(pname) == key:
            return (rec["wins"], rec["attempts"]), "prior"
    if jumptip is not None:
        rec = jumptip_record(jumptip, name, team)
        if rec is not None:
            return rec, "jumptip"
    if team in team_tips:
        return team_tips[team], "team"
    raise FetchError(f"no tip record for {name} ({team}): "
                     "no StatPick, no prior, no jump-ball table, "
                     "no team tip record")


def _g_for_blend(key, y_i, team_g_nk, n_t, established_nk):
    """Games-started denominator for the blend. gmap entry if the pipeline
    has tracked the player's starts; 0 for a genuine first-time starter
    (no first-basket history and no record in the post-All-Star / BRef
    tables — a debut or a return from obscurity); otherwise the team-games
    fallback n_T, the established-player default for a player whose starts
    are not yet tracked. The fallback is what keeps an established player
    from being shrunk as if he went 0-for-n_T — and what keeps a tracked
    player's small early g from inflating him (see the g-increment step,
    which initializes an established player's entry at n_T, not at 0)."""
    if key in team_g_nk:
        return team_g_nk[key]
    if y_i == 0 and key not in established_nk:
        return 0
    return n_t


def adjusted_shares(game, hist, gmap, established_nk, k=K_BLEND):
    """Per-player adjusted shares with the corrected blend:
        m_hat_i = (k*m_i + y_i) / (k + g_i)
    NO renormalization (dropped per the Nov 5 correction — renormalizing
    starter shares to the model-share sum would fight the bench-share fit
    and change numbers without basis). With g_i = n_T for every starter
    the frozen Nov 5 slate reproduces exactly (Bam 0.1707, Booker 0.1638);
    a synthetic g=0 player keeps his full model share.
    k defaults to K_BLEND (20); the nightly run passes the fitted K from
    data/calibration_params.json when that file exists (improvement #2:
    MoM K=88, time-split K=50 on 44 games, Nov 2026 — the pipeline
    writes the effective K into fblog["K"], which the page reads as
    FB.K, so the page follows the switch with no page change).
    Returns ({name: adj_share_fraction}, {name: {"y": y_i, "g": g_i}}) —
    the y/g detail is logged to the calibration record so the on-demand
    fitter can recompute the blend under a different K."""
    out, detail = {}, {}
    for side in ("away", "home"):
        team = game[side]
        starters = [p for p in game["players"] if p["s"] == side]
        h = hist.get(team, {"n": 0, "c": {}})
        n_t = h["n"]
        team_g_nk = {nk(k): v for k, v in (gmap.get(team) or {}).items()}
        for p in starters:
            key = nk(p["n"])
            y_i = h["c"].get(key, 0)
            g_i = _g_for_blend(key, y_i, team_g_nk, n_t, established_nk)
            out[p["n"]] = (k * (p["sh"] / 100.0) + y_i) / (k + g_i)
            detail[p["n"]] = {"y": y_i, "g": g_i}
    return out, detail


# ---------------------------------------------------------------------------
# Calibration log (audit items #3/#4: fitting K / bench share / rate anchor)
# ---------------------------------------------------------------------------
def load_calibration(root):
    """Read data/calibration_log.jsonl (one record per game). Returns
    (records, path). Missing file -> empty list (first run)."""
    path = os.path.join(root, "data", "calibration_log.jsonl")
    recs = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    return recs, path


def save_calibration(path, recs):
    """Atomic rewrite. The log is append-only in spirit: records are never
    removed; yesterday's records just get their outcome fields filled in."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Fitted calibration parameters (improvement #2). Written by
# scripts/fit_calibration.py --write-params (data/calibration_params.json)
# only when the time-split held-out log-loss improves; otherwise the
# file holds the defaults (K=20, no Platt). The nightly run applies
# them: K drives the history blend (and is written into fblog["K"],
# which the page reads as FB.K), and the Platt map reshapes the frozen
# track probabilities (renormalized per game, so the total mass and
# the validation gate are untouched). A missing or invalid file means
# "defaults" — the run never fails on calibration parameters.
# ---------------------------------------------------------------------------
def load_calibration_params(root):
    """(params, source_note). params: {"K": int, "platt": [a, b] | None}."""
    defaults = {"K": K_BLEND, "platt": None}
    path = os.path.join(root, "data", "calibration_params.json")
    if not os.path.exists(path):
        return defaults, None
    try:
        with open(path) as f:
            raw = json.load(f)
        k = raw.get("K", K_BLEND)
        k = int(k)
        if not (1 <= k <= 500):
            raise ValueError(f"K={k} out of range 1..500")
        platt = raw.get("platt")
        if platt is not None:
            a, b = float(platt[0]), float(platt[1])
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError("non-finite Platt coefficients")
            platt = [a, b]
        note = (f"calibration params: K={k}"
                + (f", Platt a={platt[0]:.3f} b={platt[1]:.3f}"
                   if platt else ", no Platt map")
                + f" (fitted on {raw.get('fitted_on_games', '?')} games, "
                f"{raw.get('fitted_at', '?')})")
        return {"K": k, "platt": platt}, note
    except Exception as e:
        print(f"WARNING: calibration_params.json unreadable ({e}); "
              f"using defaults K={K_BLEND}, no Platt", file=sys.stderr)
        return defaults, None


def apply_platt_to_track(plist, params):
    """Reshape frozen track probabilities with the fitted Platt map
    (improvement #2). plist is [[name, team, prob]]; returns a new list
    with the same total mass (renormalized per game) so the validation
    gate and the page's track sums are unaffected. params None -> the
    input list, unchanged."""
    if params is None or platt_apply is None:
        return plist
    total = sum(p[2] for p in plist)
    if total <= 0:
        return plist
    cal = [[n, t, platt_apply(p, params)] for n, t, p in plist]
    ctot = sum(p[2] for p in cal)
    if ctot <= 0:
        return plist
    scale = total / ctot
    return [[n, t, round(p * scale, 4)] for n, t, p in cal]


def fill_calibration_yesterday(recs, day, games_by_matchup):
    """Fill team_first / first_fg for `day`'s records from the JediBets
    per-date results (winner = larger 1st-quarter clock). Returns the
    number of records filled. Records whose game is not in the results
    (postponed?) stay null and are reported by the caller."""
    filled = 0
    for r in recs:
        if r["date"] != day.isoformat() or r.get("team_first") is not None:
            continue
        matchup = None
        for m in games_by_matchup:
            parts = re.match(r"(.+?) at (.+)", m)
            if not parts:
                continue
            if (FULL_NAME_TO_ABBR.get(parts.group(1)) == r["away"]
                    and FULL_NAME_TO_ABBR.get(parts.group(2)) == r["home"]):
                matchup = m
                break
        if matchup is None:
            continue
        first = max(games_by_matchup[matchup], key=lambda x: x["clock"])
        r["team_first"] = first["team"]
        r["first_fg"] = {"team": first["team"], "player": first["scorer"]}
        filled += 1
    return filled


# ---------------------------------------------------------------------------
# Validation gate (pre-commit). validate_slate() returns a list of problem
# strings (empty = pass). main() calls it after the slate/track are built
# and before ANY write, so a failed gate leaves the previous data.json
# (and calibration log) untouched on disk. The shares band is 94-98 per
# side: compute_shares() targets BENCH_SHARE=96.0 with each share rounded
# to 0.1, so a good slate sums to ~96.0, never ~100 — a 96-104 band would
# be wrong for this code.
# ---------------------------------------------------------------------------
def validate_slate(games_out, track_games, dd_out, all_starters, line_for_cal,
                   props_out=None):
    """Pre-commit checks on the built slate. Returns [problems] (empty =
    pass). Checks: >= 1 game; exactly 5 starters per side per game;
    shares sum 94-98 per side; 0 < awayTip < 100; rates 25-60; every game
    has a line and a total in range; dd list non-empty and the expected
    length; track prob sums 0.80-1.05 with all probs in (0,1). When
    props_out is given: props list non-empty and the expected length
    (top PROPS_TOP starters), every points mean/SD and reference-line
    probability in range, threes means in range where present."""
    problems = []
    if len(games_out) < 1:
        problems.append("slate has no games")
    for g in games_out:
        key = f"{g['away']}@{g['home']}"
        for side in ("away", "home"):
            n = sum(1 for p in g["players"] if p["s"] == side)
            if n != 5:
                problems.append(f"{key} {side} has {n} starters (need 5)")
            sh = sum(p["sh"] for p in g["players"] if p["s"] == side)
            if not (94.0 <= sh <= 98.0):
                problems.append(f"{key} {side} shares sum {sh}")
        if not (0 < g["awayTip"] < 100):
            problems.append(f"{key} awayTip {g['awayTip']}")
        if not (25 <= g["awayRate"] <= 60 and 25 <= g["homeRate"] <= 60):
            problems.append(f"{key} rates {g['awayRate']}/{g['homeRate']}")
        line = g.get("line") or ""
        if not line or "total" not in line:
            problems.append(f"{key} missing line/total")
        cal = line_for_cal.get(key)
        if cal is None:
            problems.append(f"{key} missing calibration line")
        elif not (150 <= float(cal[1]) <= 300):
            problems.append(f"{key} total {cal[1]} out of range")
    for tg in track_games:
        s = sum(p[2] for p in tg["p"])
        # Floor loosened 0.85 -> 0.80 at the user's call (Nov 15): the Nov 14
        # CHI@MIN sum 0.8499 tripped on real cold-streak data, not a broken
        # source, so the floor was catching signal, not error.
        if not (0.80 <= s <= 1.05):
            problems.append(f"track {tg['g']} prob sum {s:.4f}")
        if not all(0 < p[2] < 1 for p in tg["p"]):
            problems.append(f"track {tg['g']} has out-of-range prob")
    if len(dd_out) < 1:
        problems.append("dd list is empty")
    if len(dd_out) != min(DD_TOP, len(all_starters)):
        problems.append(f"dd list has {len(dd_out)} entries "
                        f"(need {min(DD_TOP, len(all_starters))})")
    if props_out is not None:
        if len(props_out) < 1:
            problems.append("props list is empty")
        if len(props_out) != min(PROPS_TOP, len(all_starters)):
            problems.append(f"props list has {len(props_out)} entries "
                            f"(need {min(PROPS_TOP, len(all_starters))})")
        for p in props_out:
            if not (0 <= p["pts"] < 60 and 0 < p["sd"] <= 20):
                problems.append(f"props {p['n']} pts/sd out of range")
            if not (0 < p["p_pts"] < 1):
                problems.append(f"props {p['n']} p_pts out of range")
            if p.get("fg3") is not None and not (0 <= p["fg3"] <= 10):
                problems.append(f"props {p['n']} fg3 out of range")
            if p.get("p_fg3") is not None and not (0 < p["p_fg3"] < 1):
                problems.append(f"props {p['n']} p_fg3 out of range")
    return problems


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".",
                    help="repo root (holds data.json, data/tip_priors.json)")
    ap.add_argument("--date", default=None,
                    help="run date YYYY-MM-DD (default: today, America/New_York)")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute everything but do not write data.json")
    args = ap.parse_args()
    root = args.root
    data_path = os.path.join(root, "data.json")
    priors_path = os.path.join(root, "data", "tip_priors.json")
    with open(data_path) as f:
        data = json.load(f)
    with open(priors_path) as f:
        priors = json.load(f)["priors"]
    today = (date.fromisoformat(args.date) if args.date
             else datetime.now(NY).date())
    yesterday = today - timedelta(days=1)
    notes, warnings = [], []
    fblog = data["fblog"]
    track = data["track"]
    postasb_players = data["postasb"]["players"]
    cal_recs, cal_path = load_calibration(root)
    fs_table, fs_path = load_firstshot(root)
    jb_table, jb_path = load_jumptip(root)
    vf_table, vf_path = load_veryfirst(root)
    tap_table, tap_path = load_tiptap(root)
    heights = load_jumper_heights(root)
    dd_cop = load_dd_copula(root)
    if dd_cop is not None:
        notes.append("dd copula params loaded (p_cop computed in parallel)")
    cal_params, cal_params_note = load_calibration_params(root)
    k_blend = cal_params["K"]
    if cal_params_note:
        notes.append(cal_params_note)

    # ---- 1. Yesterday's results: JediBets -> fblog log + track act -------
    try:
        rows, games_by_matchup = fetch_jedibets_day(root, yesterday)
    except FetchError as e:
        print(f"FATAL: yesterday's results unreadable: {e}", file=sys.stderr)
        return 2
    filled_cal = fill_calibration_yesterday(cal_recs, yesterday,
                                            games_by_matchup)
    if filled_cal:
        notes.append(f"calibration: filled outcome for {filled_cal} "
                     f"games on {yesterday}")
    # Putback check (forward-only): one BRef PBP page per game; a first
    # basket that was a putback counts 0.5 in the history count. Best
    # effort — a skipped page only costs the discount for that game.
    putbacks = {}  # (team, scorer) -> True
    matchups = {}
    for m in games_by_matchup:
        parts = re.match(r"(.+?) at (.+)", m)
        if not parts:
            continue
        aw = FULL_NAME_TO_ABBR.get(parts.group(1))
        hm = FULL_NAME_TO_ABBR.get(parts.group(2))
        if aw and hm:
            matchups[m] = (aw, hm)
    first_page = True
    fs_raw = []  # (day_iso, away, home, side, short_name) first-FGA records
    vf_raw = []  # (day_iso, away, home, very-first dict) very-first records
    jb_raw = []  # (day_iso, away, home, jumpball-dict) jump-ball records
    for m, (aw, hm) in sorted(matchups.items()):
        if not first_page:
            time.sleep(1.0)  # polite delay between BRef PBP pages
        first_page = False
        pb = fetch_bref_pbp_putbacks(root, yesterday, aw, hm)
        if not pb:
            continue  # fetch/parse already warned; log at full weight
        flags = pb.get("putbacks", {})
        for side, short in (pb.get("first_fga") or {}).items():
            fs_raw.append((yesterday.isoformat(), aw, hm, side, short))
        if pb.get("very_first"):
            vf_raw.append((yesterday.isoformat(), aw, hm,
                           pb["very_first"]))
        if pb.get("jumpball"):
            jb_raw.append((yesterday.isoformat(), aw, hm,
                           pb["jumpball"]))
        for r in games_by_matchup[m]:
            side = "away" if r["team"] == aw else "home"
            if side not in flags:
                print(f"WARNING: putback check found no first FG for "
                      f"{r['team']} in {aw}@{hm} on {yesterday}",
                      file=sys.stderr)
            elif flags[side]:
                putbacks[(r["team"], r["scorer"])] = True
    if putbacks:
        notes.append(f"putback: {len(putbacks)} of yesterday's first "
                     f"baskets were putbacks (counted 0.5)")
    existing_log = {(e["d"], e["t"], e["fg"]) for e in fblog.get("log") or []}
    added_log = 0
    for r in rows:
        key = (yesterday.isoformat(), r["team"], r["scorer"])
        if key not in existing_log:
            entry = {"d": yesterday.isoformat(), "t": r["team"],
                     "fg": r["scorer"]}
            if putbacks.get((r["team"], r["scorer"])):
                entry["w"] = 0.5  # putback: half weight in the history count
            fblog.setdefault("log", []).append(entry)
            existing_log.add(key)
            added_log += 1
    notes.append(f"fblog: +{added_log} log entries for {yesterday}")
    # Fill track act for yesterday's night (winner = larger 1st-Q clock).
    night = next((n for n in track["nights"] if n["d"] == yesterday.isoformat()),
                 None)
    filled_act = 0
    if night is None:
        warnings.append(f"no track night for {yesterday} (nothing to score)")
    else:
        for g in night["games"]:
            if g.get("act"):
                continue
            away, home = g["g"].split("@")
            matchup = None
            for m in games_by_matchup:
                parts = re.match(r"(.+?) at (.+)", m)
                if not parts:
                    continue
                if (FULL_NAME_TO_ABBR.get(parts.group(1)) == away
                        and FULL_NAME_TO_ABBR.get(parts.group(2)) == home):
                    matchup = m
                    break
            if matchup is None:
                warnings.append(f"no JediBets game for {g['g']} on {yesterday}")
                continue
            rs = games_by_matchup[matchup]
            first = max(rs, key=lambda r: r["clock"])
            g["act"] = {"t": first["team"], "fg": first["scorer"]}
            filled_act += 1
        notes.append(f"track: filled act for {filled_act} games on {yesterday}")

    # Fill DD actuals for yesterday's night from BRef box scores.
    # Best-effort like the putback check: a missed page only leaves
    # those entries unscored for that night (they are not retried on
    # later nights, mirroring the track-act fill). The box fetch is
    # shared with the props fill (same pages, cached per game) and
    # returns fg3 as well, so one fetch serves both fills.
    _box_cache = {}
    _box_first = [True]

    def _fetch_box(aw, hm, _first=_box_first):
        if (aw, hm) in _box_cache:
            return _box_cache[(aw, hm)]
        if not _first[0]:
            time.sleep(1.0)  # polite delay between BRef box pages
        _first[0] = False
        box = fetch_bref_boxscore(root, yesterday, aw, hm, want_fg3=True)
        _box_cache[(aw, hm)] = box
        return box

    if night is not None and night.get("dd"):
        dd_filled, dd_warnings = fill_dd_actuals(
            night, yesterday, matchups, _fetch_box)
        warnings.extend(dd_warnings)
        notes.append(f"track: filled DD actuals for {dd_filled} players "
                     f"on {yesterday}")

    # Fill props actuals for yesterday's night (same box scores).
    if night is not None and night.get("props"):
        props_filled, props_warnings = fill_props_actuals(
            night, yesterday, matchups, _fetch_box)
        warnings.extend(props_warnings)
        notes.append(f"track: filled props actuals for {props_filled} "
                     f"entries on {yesterday}")

    # ---- 2. Tonight's inputs ---------------------------------------------
    covers = fetch_covers_board(root, today)
    if not covers:
        print(f"FATAL: no Covers games for {today}", file=sys.stderr)
        return 2
    notes.append(f"covers: {len(covers)} games with lines for {today}")
    try:
        bm = fetch_bm_lineups(root)
    except FetchError as e:
        print(f"FATAL: {e}", file=sys.stderr)
        return 2
    notes.append(f"basketball-monster: lineups for {len(bm)} games")
    # A BM game with no Covers entry is skipped from the slate by the
    # loop below — never silently. If this fires, check the game on a
    # second source (FanDuel / BetMGM / Action Network) before trusting
    # the drop: it may be a missing TEAM_ALIASES entry (BKN@ATL, Nov 7:
    # Covers calls Brooklyn "BK"), not a genuinely unlined game.
    bm_only = sorted(set(bm) - set(covers))
    if bm_only:
        warnings.append(
            f"BM games with NO Covers lines (skipped from slate): "
            f"{', '.join(bm_only)} — verify on a second source before "
            f"trusting the drop")
    try:
        bref_cur = fetch_bref_per_game(root, 2027, "2026-27")
        bref_full = fetch_bref_per_game(root, 2026, "2025-26")
    except FetchError as e:
        print(f"FATAL: {e}", file=sys.stderr)
        return 2
    notes.append(f"bref: {len(bref_cur)} current / {len(bref_full)} full-25-26 players")
    try:
        statpick = fetch_statpick_tips(root)
        team_tips = fetch_jedibets_team_tips(root)
    except FetchError as e:
        print(f"FATAL: {e}", file=sys.stderr)
        return 2
    notes.append(f"statpick: {len(statpick)} tip records; "
                 f"jedibets team tips: {len(team_tips)} teams")

    # Canonicalize BM starter names against the known player universe
    # (alias > exact > fuzzy). A new BM short form resolves here instead
    # of killing the run in blend_stats.
    universe = build_player_universe(postasb_players, bref_cur, bref_full,
                                     fblog)
    fuzzy_n = canonicalize_lineups(bm, universe)
    if fuzzy_n:
        notes.append(f"names: {fuzzy_n} fuzzy BM name resolution(s) "
                     f"(see WARNINGs)")
    # First-shot accumulation (improvement #1): yesterday's first-FGA
    # records, resolved now that the universe exists. Idempotent via
    # the table's "seen" game keys.
    fs_added = fs_skipped = 0
    fs_by_game = {}
    for day_iso, aw, hm, side, short in fs_raw:
        fs_by_game.setdefault((day_iso, aw, hm), {})[side] = short
    for (day_iso, aw, hm), first_fga in sorted(fs_by_game.items()):
        a, s = accumulate_firstshot(fs_table, day_iso, aw, hm, first_fga,
                                    universe)
        fs_added += a
        fs_skipped += s
    if fs_added or fs_skipped:
        notes.append(f"first-shot: +{fs_added} first-FGA records for "
                     f"{yesterday} ({fs_skipped} unresolvable)")
    # Jump-ball accumulation (improvement #3): yesterday's jump balls,
    # resolved now that the universe exists. team_of covers both teams'
    # players (current-season BRef + post-All-Star tables); the winner
    # is resolved to a team through it. Idempotent via "seen".
    jb_added = jb_skipped = 0
    team_of = {}
    for k, v in (bref_cur or {}).items():
        team_of[k] = v["team"] if isinstance(v, dict) else v[0]
    for k, v in (postasb_players or {}).items():
        team_of.setdefault(nk(k), v[0])
    for day_iso, aw, hm, jumpball in sorted(jb_raw):
        a, s = accumulate_jumptip(jb_table, day_iso, aw, hm, jumpball,
                                  team_of)
        jb_added += a
        jb_skipped += s
    if jb_added or jb_skipped:
        notes.append(f"jump-ball: +{jb_added} jump-ball records for "
                     f"{yesterday} ({jb_skipped} unresolvable)")
    # Very-first-FGA accumulation (item 6): yesterday's very-first
    # attempts, resolved now that the universe exists. Idempotent via
    # "seen", like the first-shot table.
    vf_added = vf_skipped = 0
    for day_iso, aw, hm, very_first in sorted(vf_raw):
        a, s = accumulate_veryfirst(vf_table, day_iso, aw, hm, very_first,
                                    universe)
        vf_added += a
        vf_skipped += s
    if vf_added or vf_skipped:
        notes.append(f"very-first: +{vf_added} very-first-FGA records "
                     f"for {yesterday} ({vf_skipped} unresolvable)")
    # Tip tap-to accumulation (item 7): yesterday's jump balls again,
    # this time recording only the possession-gainer. Uses the same
    # team_of map as the jump-ball accumulation. Idempotent via "seen".
    tap_added = tap_skipped = 0
    for day_iso, aw, hm, jumpball in sorted(jb_raw):
        a, s = accumulate_tiptap(tap_table, day_iso, aw, hm, jumpball,
                                 team_of)
        tap_added += a
        tap_skipped += s
    if tap_added or tap_skipped:
        notes.append(f"tap-to: +{tap_added} tap-to records for "
                     f"{yesterday} ({tap_skipped} unresolvable)")

    hist = build_history(fblog)
    gmap = fblog.get("g") or {}
    postasb_nk = {nk(k): v for k, v in postasb_players.items()}
    # Team records (Nov 19): BRef standings for the current season,
    # wired onto each slate game as awayRec/homeRec ("W-L"). Best
    # effort only: a failed fetch or a thin parse warns and the slate
    # builds without records; it never fails the run.
    try:
        records = fetch_bref_standings(root, 2027)
    except FetchError as e:
        records = {}
        warnings.append(f"bref standings fetch failed ({e}) -- "
                        f"slate built without team records")
    if records:
        if len(records) < 30:
            warnings.append(
                f"bref standings: only {len(records)}/30 teams parsed "
                f"-- records may be missing for some games")
        else:
            notes.append(f"bref standings: {len(records)} team records")
    else:
        warnings.append("bref standings: no teams parsed -- slate built "
                        "without team records")
    games_out, all_starters = [], []
    line_for_cal = {}  # game key -> (spread_home, total), for calibration
    for key in sorted(covers):
        cov = covers[key]
        away, home = cov["away"], cov["home"]
        if key not in bm:
            print(f"FATAL: no Basketball Monster lineup for {key} "
                  f"({today}); cannot build its slate", file=sys.stderr)
            return 2
        lineups = bm[key]
        starters = {"away": lineups["away"], "home": lineups["home"]}
        for side in ("away", "home"):
            if len(starters[side]) != 5:
                print(f"FATAL: {key} {side} has "
                      f"{len(starters[side])} starters (need 5)",
                      file=sys.stderr)
                return 2
        # Blended stats + shares per team.
        players_out = []
        blended = {}
        for side in ("away", "home"):
            fgm_map = {}
            for s in starters[side]:
                side_team = away if side == "away" else home
                ok, actual = check_starter_team(s["name"], side_team,
                                                bref_cur)
                if not ok:
                    print(f"FATAL: {key} {side} {s['name']}: listed under "
                          f"{side_team} but plays for {actual} "
                          f"(roster check)", file=sys.stderr)
                    return 2
                try:
                    vals = blend_stats(s["name"], postasb_nk,
                                       bref_cur, bref_full)
                except Exception as e:
                    # Was an uncaught traceback (exit 1) in run #8; now a
                    # FATAL naming the game/side/player (exit 2).
                    print(f"FATAL: {key} {side} {s['name']}: "
                          f"blend failed: {e}", file=sys.stderr)
                    return 2
                blended[s["name"]] = vals
                fgm_map[s["name"]] = vals[0]
            shares = compute_shares(fgm_map)
            # First-shot tendency (improvement #1): reallocate the model
            # shares toward who actually takes his team's first shot.
            # With no first-shot data the shares pass through unchanged.
            # as_of=today makes the rate recency-weighted (item 8).
            shares = apply_first_shot(
                shares, fs_table, away if side == "away" else home,
                as_of=today.isoformat())
            # Very-first FGA (item 6): a second, smaller reallocation
            # toward who takes the game's very first shot. With no
            # very-first data the shares pass through unchanged.
            shares = apply_very_first(
                shares, vf_table, away if side == "away" else home)
            for s in starters[side]:
                tag = f" ({s['tag']})" if s.get("tag") else ""
                players_out.append({"n": s["name"] + tag, "s": side,
                                    "sh": shares[s["name"]]})
                # dd entries carry the display name (with tag), like the page.
                all_starters.append((s["name"] + tag,
                                     away if side == "away" else home,
                                     blended[s["name"]]))
        # Lines: spread = Open (home perspective), total = median book total.
        spread_home = cov["spread_open"]
        total = (statistics.median(cov["totals"]) if cov["totals"]
                 else cov["total_open"])
        total = round(float(total), 1)
        line_for_cal[key] = (spread_home, total)
        away_rate, home_rate = score_rates(spread_home, total)
        fav = home if spread_home < 0 else away
        line = f"{fav} -{abs(spread_home):.1f}, total {total:.1f}"
        # Tip: jumpers are the starting Cs.
        jumpers = {}
        for side in ("away", "home"):
            cands = [s for s in starters[side] if s.get("pos") == "C"]
            if not cands:
                cands = starters[side]
            # Prefer the candidate with a StatPick/prior/jump-ball record.
            cands.sort(key=lambda s: (nk(s["name"]) in statpick,
                                      any(nk(p) == nk(s["name"])
                                          for p in priors),
                                      jumptip_record(jb_table, s["name"],
                                                     away if side == "away"
                                                     else home)
                                      is not None), reverse=True)
            jumpers[side] = cands[0]["name"]
        tip_src = {}
        recs = {}
        for side in ("away", "home"):
            team = away if side == "away" else home
            try:
                recs[side], tip_src[side] = resolve_tip_record(
                    jumpers[side], team, statpick, priors, team_tips,
                    jb_table)
            except Exception as e:
                print(f"FATAL: {key} {side} jumper {jumpers[side]} "
                      f"({team}): tip record failed: {e}", file=sys.stderr)
                return 2
        away_tip = round(tip_pct(recs["away"][0], recs["away"][1],
                                 recs["home"][0], recs["home"][1]), 1)
        # Height prior (improvement #3): +4in of jumper height = 63.2%
        # tip win (0.135 logit per inch). Applied only when both
        # jumpers' heights are known; noted on the slate line.
        h_shift = height_logit_shift(
            heights.get(nk(jumpers["away"])),
            heights.get(nk(jumpers["home"])))
        height_note = ""
        if h_shift:
            away_tip = round(apply_logit_shift(away_tip, h_shift), 1)
            height_note = (f"; height {jumpers['away']} "
                           f"{heights[nk(jumpers['away'])]:.0f}in vs "
                           f"{jumpers['home']} "
                           f"{heights[nk(jumpers['home'])]:.0f}in "
                           f"(logit {h_shift:+.2f})")
        notes.append(
            f"{key}: line {line} (open spread {spread_home}, "
            f"median total {total} from {len(cov['totals'])} books); "
            f"tip {jumpers['away']} {recs['away']} ({tip_src['away']}) vs "
            f"{jumpers['home']} {recs['home']} ({tip_src['home']}) -> "
            f"awayTip {away_tip}{height_note}")
        # Tip tap-to (item 7): tilt each side's shares toward who gains
        # the tip, scaled by that side's tip-win probability. TAP_W is
        # 0.0 (backtest-rejected), so this is a no-op today — the tilt
        # function returns the shares unchanged — but the pass stays
        # wired so a future re-fit is a one-constant change. Names in
        # players_out carry injury tags; the tilt works on plain names.
        for side in ("away", "home"):
            team = away if side == "away" else home
            tip_p = (away_tip / 100.0 if side == "away"
                     else 1 - away_tip / 100.0)
            side_shares = {
                re.sub(r"\s*\([A-Z]+\)$", "", p["n"]): p["sh"]
                for p in players_out if p["s"] == side}
            tilted = apply_tiptap(side_shares, tap_table, team, tip_p)
            for p in players_out:
                if p["s"] == side:
                    p["sh"] = tilted[
                        re.sub(r"\s*\([A-Z]+\)$", "", p["n"])]
        game = {
            "away": away, "home": home, "awayTip": away_tip,
            "awayRate": away_rate, "homeRate": home_rate,
            "tipNote": f"{jumpers['away']} vs {jumpers['home']}",
            "line": line, "time": cov.get("time"), "players": players_out}
        if away in records:
            game["awayRec"] = records[away]
        if home in records:
            game["homeRec"] = records[home]
        games_out.append(game)
    # Double-double list: top DD_TOP by ddProb among tonight's starters.
    # (On a light night there may be fewer starters than DD_TOP; the list
    # is then every starter, and validation expects min(DD_TOP, starters).)
    dd_ranked = []
    for name, team, vals in all_starters:
        _fgm, pts, reb, ast = vals
        dd_ranked.append({"n": name, "t": team,
                          "pts": round(pts, 1), "reb": round(reb, 1),
                          "ast": round(ast, 1),
                          "_reb": reb, "_ast": ast,
                          "matchup_n": 0, "matchup_reb": None,
                          "matchup_ast": None,
                          "_p": dd_prob(pts, reb, ast)})
    dd_ranked.sort(key=lambda d: -d["_p"])
    # Matchup adjustment (Nov 7): for the top-25 DD players only, shrink
    # reb/ast means toward their games vs tonight's opponent. The blend
    # runs on full-precision season means; the stored (and page-displayed)
    # values are the rounded adjusted means, and _p is recomputed from
    # those so the notes match what the page will show.
    team_to_opp = {}
    for g in games_out:
        team_to_opp[g["away"]] = g["home"]
        team_to_opp[g["home"]] = g["away"]
    url_map = {}
    for tbl in (bref_cur, bref_full):
        for k, rec in tbl.items():
            if rec.get("url"):
                url_map.setdefault(k, rec["url"])
    # Memoized game-log fetch, shared by the DD matchup adjustment and
    # the props build below so a player in both lists is fetched once.
    _log_cache = {}

    def _fetch_log(root_, url_, season_):
        key = (url_, season_)
        if key not in _log_cache:
            _log_cache[key] = fetch_bref_gamelog(root_, url_, season_)
        return _log_cache[key]

    first_log = True
    for d in dd_ranked[:DD_TOP]:
        opp = team_to_opp.get(d["t"])
        if opp is None:
            continue
        if not first_log:
            time.sleep(1.0)  # polite delay between BRef game-log pages
        first_log = False
        adj_reb, adj_ast, n, m_reb, m_ast = adjust_dd_for_matchup(
            d["n"], opp, d["_reb"], d["_ast"], url_map, root,
            fetch=_fetch_log)
        d["reb"], d["ast"] = round(adj_reb, 1), round(adj_ast, 1)
        d["matchup_n"] = n
        d["matchup_reb"] = round(m_reb, 1) if n else None
        d["matchup_ast"] = round(m_ast, 1) if n else None
        d["_p"] = dd_prob(d["pts"], d["reb"], d["ast"])
        # Parallel copula probability (improvement #7): computed from
        # the same adjusted means when fitted params exist; None
        # otherwise. The live _p above is untouched.
        d["_p_cop"] = None
        d["_p_cop_se"] = None
        if dd_cop is not None:
            p_cop, se = dd_prob_copula(d["pts"], d["reb"], d["ast"],
                                       dd_cop, root)
            if p_cop is not None:
                d["_p_cop"] = round(p_cop, 4)
                d["_p_cop_se"] = round(se, 4)
    dd_out = [{k: d[k] for k in ("n", "t", "pts", "reb", "ast",
                                 "matchup_n", "matchup_reb", "matchup_ast")}
              | {"p_cop": d.get("_p_cop")}
              for d in dd_ranked[:DD_TOP]]
    notes.append("dd top25: " + ", ".join(
        f"{d['n']} {d['_p']*100:.1f}%" for d in dd_ranked[:DD_TOP]))

    # Player props (Nov 13): top PROPS_TOP starters by points mean, with
    # season game-log distributions. Best-effort: a failed log falls back
    # to season means (see build_props); props never fail the run.
    props_out, props_warnings = build_props(
        all_starters, url_map, bref_cur, root, fetch=_fetch_log)
    warnings.extend(props_warnings)
    notes.append(f"props: {len(props_out)} players "
                 f"({sum(1 for p in props_out if p.get('fg3') is not None)} "
                 f"with threes)")

    # ---- 3. Tonight's slate + frozen track predictions --------------------
    slate = {"date": today.isoformat(),
             "note": (f"{len(games_out)} games · post-All-Star '25-26 + "
                      "'26-27 blend, first-basket history, first-shot "
                      "tendency, Covers lines, tip records"),
             "games": games_out, "dd": dd_out}
    # Track predictions use the UPDATED history (incl. yesterday) and the
    # corrected blend (per-player g, no renormalization).
    hist = build_history(fblog)
    # Established players (for the first-timer g=0 rule): anyone with a
    # post-All-Star record, a current-season BRef record, or a full-season
    # 2025-26 BRef record. A starter in none of those tables and with no
    # first-basket history is a genuine first-time starter.
    established_nk = (set(postasb_nk)
                      | set(bref_cur) | set(bref_full))
    track_games = []
    cal_tonight = []
    for g in games_out:
        g_key = f"{g['away']}@{g['home']}"
        af, hf = game_calc(g["awayTip"], g["awayRate"], g["homeRate"])
        adj, detail = adjusted_shares(g, hist, gmap, established_nk,
                                      k=k_blend)
        plist = []
        starters_cal = []
        for p in g["players"]:
            team_first = af if p["s"] == "away" else hf
            prob = team_first * adj[p["n"]]
            team = g["away"] if p["s"] == "away" else g["home"]
            # Track entries use the name WITHOUT the injury tag,
            # matching the frozen track format.
            pname = re.sub(r"\s*\([A-Z]+\)$", "", p["n"])
            plist.append([pname, team, round(prob, 4)])
            fs_c = (fs_table.get("c") or {}).get(team, {})
            fs_g = (fs_table.get("games") or {}).get(team, 0)
            vf_c = (vf_table.get("c") or {}).get(team, {})
            vf_g = (vf_table.get("games") or {}).get(team, 0)
            tap_c = (tap_table.get("c") or {}).get(team, {})
            tap_g = (tap_table.get("games") or {}).get(team, 0)
            starters_cal.append({"n": pname, "team": team,
                                 "sh": round(p["sh"] / 100.0, 4),
                                 "adj": round(adj[p["n"]], 4),
                                 "y": detail[p["n"]]["y"],
                                 "g": detail[p["n"]]["g"],
                                 "fs_att": fs_c.get(nk(pname), 0),
                                 "fs_g": fs_g,
                                 "vf_att": vf_c.get(nk(pname), 0),
                                 "vf_g": vf_g,
                                 "tap_gains": tap_c.get(nk(pname), 0),
                                 "tap_g": tap_g})
        plist.sort(key=lambda x: -x[2])
        # Platt calibration (improvement #2): reshape the frozen track
        # probabilities with the fitted map, if one is configured. The
        # total mass is preserved, so the validation gate is unaffected.
        plist = apply_platt_to_track(plist, cal_params["platt"])
        track_games.append({"g": f"{g['away']}@{g['home']}",
                            "pa": round(af, 4), "p": plist, "act": None})
        cal_tonight.append({"date": today.isoformat(),
                            "away": g["away"], "home": g["home"],
                            "awayTip": g["awayTip"],
                            "awayRate": g["awayRate"],
                            "homeRate": g["homeRate"],
                            # Raw line, so the fitter can recompute the
                            # rates under a different anchor.
                            "spread_home": line_for_cal[g_key][0],
                            "total": line_for_cal[g_key][1],
                            "starters": starters_cal,
                            "team_first": None, "first_fg": None})
    track_dd = build_track_dd(dd_ranked)
    track_props = build_track_props(props_out)
    # Replace tonight's night on re-runs (idempotent); else append.
    track["nights"] = [n for n in track["nights"]
                       if n["d"] != today.isoformat()]
    track["nights"].append({"d": today.isoformat(), "games": track_games,
                            "dd": track_dd, "props": track_props})

    # ---- 4. Increment g for tonight's starters (once per date) ------------
    # g entries are created here, from real Basketball Monster lineups —
    # never seeded from the seed game count. An established starter with no
    # entry yet is initialized at the CURRENT team total n_T (the fallback
    # approximation, which keeps his next-night blend at the right
    # magnitude); a genuine first-timer is initialized at 0. Then +1 for
    # tonight's start. Keys are plain display names (injury tags stripped)
    # so the blend's nk() lookup matches.
    meta = data.setdefault("_meta", {})
    if meta.get("g_increment_date") != today.isoformat():
        for g in games_out:
            for p in g["players"]:
                team = g["away"] if p["s"] == "away" else g["home"]
                n_t = hist.get(team, {"n": 0})["n"]
                pname = re.sub(r"\s*\([A-Z]+\)$", "", p["n"])
                key = nk(pname)
                team_g = gmap.setdefault(team, {})
                existing = next((k for k in team_g if nk(k) == key), None)
                if existing is None:
                    y_i = hist.get(team, {"c": {}})["c"].get(key, 0)
                    init = (0 if (y_i == 0 and key not in established_nk)
                            else n_t)
                    team_g[pname] = init + 1
                else:
                    team_g[existing] += 1
        meta["g_increment_date"] = today.isoformat()
        notes.append(f"g: incremented games-started for "
                     f"{sum(len(g['players']) for g in games_out)} starters")
    else:
        notes.append("g: already incremented today (re-run); skipped")
    fblog["g"] = gmap

    # Calibration: append tonight's records (outcomes filled tomorrow).
    cal_recs = [r for r in cal_recs if r["date"] != today.isoformat()]
    cal_recs.extend(cal_tonight)
    notes.append(f"calibration: +{len(cal_tonight)} records for {today}")

    # ---- 5. Validation ------------------------------------------------------
    # Pre-commit gate (validate_slate): a failed gate returns 2 BEFORE
    # any write, so the previous data.json stays live on disk.
    problems = validate_slate(games_out, track_games, dd_out, all_starters,
                              line_for_cal, props_out)
    if problems:
        print("FATAL: validation failed:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2

    # ---- 6. Write -----------------------------------------------------------
    data["slate"] = slate
    # The effective blend K is written into fblog["K"]: the page reads it
    # as FB.K, so the page's own blend follows the fitted K with no page
    # change. (The frozen Nov 5 local data.json keeps K=20; the live
    # file's K moves only when a params file is landed.)
    fblog["K"] = k_blend
    data["props"] = {
        "as_of": today.isoformat(),
        "note": ("Points: Normal(mean, sd) from season game logs. Threes: "
                 "Poisson(mean 3PM). Reference line = nearest .5 to the "
                 "mean (the model's median line, NOT a book line). Book "
                 "lines are entered by hand on the page; the pipeline "
                 "never copies a book line."),
        "players": props_out}
    meta["updated"] = (datetime.now(NY).isoformat(timespec="seconds"))
    meta["as_of"] = today.isoformat()
    meta["version"] = int(meta.get("version") or 1)
    if args.dry_run:
        print("[dry-run] would write data.json")
    else:
        tmp = data_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
        os.replace(tmp, data_path)
        print(f"wrote {data_path}")
        save_calibration(cal_path, cal_recs)
        print(f"wrote {cal_path} ({len(cal_recs)} records)")
        save_firstshot(fs_path, fs_table)
        print(f"wrote {fs_path} "
              f"({sum(fs_table.get('games', {}).values())} team-games)")
        save_jumptip(jb_path, jb_table)
        print(f"wrote {jb_path} "
              f"({sum(jb_table.get('games', {}).values())} team-games)")
        save_veryfirst(vf_path, vf_table)
        print(f"wrote {vf_path} "
              f"({sum(vf_table.get('games', {}).values())} team-games)")
        save_tiptap(tap_path, tap_table)
        print(f"wrote {tap_path} "
              f"({sum(tap_table.get('games', {}).values())} tip wins)")
    print(f"run {today.isoformat()}: {len(games_out)} games, "
          f"{len(track_games)} track games")
    for n in notes:
        print(f"  - {n}")
    for w in warnings:
        print(f"  ! {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
