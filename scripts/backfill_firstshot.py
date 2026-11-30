#!/usr/bin/env python3
"""One-off backfill for the first-shot, very-first, jump-ball and
tap-to tables (improvements #1 and #3, plus items 6-8, Nov 2026).

Builds data/firstshot.json (including its dated "events" list, item 8),
data/veryfirst.json (item 6), data/jumptip.json and data/tiptap.json
(item 7) from Basketball-Reference play-by-play for every game in the
fblog log window (Oct 26 2026 -> today): who took each team's first
field-goal attempt, who took the game's very first attempt, each
game's opening jump ball (both jumpers + who gained possession), and
who gained the tip. The nightly run accumulates forward from here;
this script seeds the history so the features are live on day one
instead of after two weeks of nightly runs.

Sources: JediBets per-date results (game list) + BRef PBP pages (the
same pages the putback check fetches). Names resolve against the
player universe from postasb + fblog + tip priors; an unresolvable
short name is skipped with a warning, never guessed.

Resumable: each table is written after every date, and games already
in a table's "seen" are skipped, so a 429-interrupted run can be
rerun to fill the gaps. The first-shot events list is filled the same
way: a game already counted but missing its event records gets them
from the same parse. Polite delay between BRef pages (default 2s).

Usage (from the repo root):
  python scripts/backfill_firstshot.py [--root .] [--delay 2.0]
      [--dates 2026-11-01,2026-11-02] [--data-json PATH-OR-URL]
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
from datetime import date

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import update_results as U  # noqa: E402

LIVE_DATA = ("https://raw.githubusercontent.com/lrrycw3/first-basket-model/"
             "main/data.json")


def load_data_json(src):
    if src.startswith("http"):
        r = requests.get(src, headers={"User-Agent": U.UA}, timeout=30)
        r.raise_for_status()
        return r.json()
    with open(src) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".",
                    help="repo root (holds data/firstshot.json)")
    ap.add_argument("--delay", type=float, default=2.0,
                    help="seconds between BRef PBP pages")
    ap.add_argument("--dates", default=None,
                    help="comma-separated YYYY-MM-DD dates to process "
                         "(default: every date in the fblog log)")
    ap.add_argument("--data-json", default=LIVE_DATA,
                    help="data.json path or URL (default: live raw file)")
    args = ap.parse_args()

    data = load_data_json(args.data_json)
    fblog = data["fblog"]
    priors = {}
    priors_path = os.path.join(args.root, "data", "tip_priors.json")
    if os.path.exists(priors_path):
        with open(priors_path) as f:
            priors = json.load(f).get("priors", {})
    universe = {}
    team_of = {}
    # Current-season sources first (fblog log/seed carry the team the
    # player actually played for); postasb is last season and only a
    # fallback — a player who changed teams must resolve to the new
    # one, or the jump-ball winner's team comes out inconsistent.
    for team, v in (fblog.get("seed") or {}).items():
        for name in v.get("p", {}):
            universe.setdefault(U.nk(name), name)
            team_of.setdefault(U.nk(name), team)
    for e in fblog.get("log") or []:
        universe.setdefault(U.nk(e["fg"]), e["fg"])
        team_of.setdefault(U.nk(e["fg"]), e["t"])
    for name, row in data["postasb"]["players"].items():
        universe.setdefault(U.nk(name), name)
        team_of.setdefault(U.nk(name), row[0])
    for name in priors:
        universe.setdefault(U.nk(name), name)
    print(f"universe: {len(universe)} names")

    table, path = U.load_firstshot(args.root)
    print(f"first-shot table: {sum(table['games'].values())} team-games, "
          f"{len(table['seen'])} games seen, "
          f"{len(table.get('events') or [])} dated events")
    jb_table, jb_path = U.load_jumptip(args.root)
    print(f"jump-ball table: {sum(jb_table['games'].values())} team-games, "
          f"{len(jb_table['seen'])} games seen")
    vf_table, vf_path = U.load_veryfirst(args.root)
    print(f"very-first table: {sum(vf_table['games'].values())} team-games, "
          f"{len(vf_table['seen'])} games seen")
    tap_table, tap_path = U.load_tiptap(args.root)
    print(f"tap-to table: {sum(tap_table['games'].values())} tip wins, "
          f"{len(tap_table['seen'])} games seen")
    tmpdir = tempfile.mkdtemp(prefix="fs-backfill-")

    dates = sorted({e["d"] for e in fblog.get("log") or []})
    if args.dates:
        want = set(args.dates.split(","))
        dates = [d for d in dates if d in want]
    total_added = total_skipped = total_games = 0
    jb_added = jb_skipped = jb_games = 0
    vf_added = vf_skipped = vf_games = 0
    tap_added = tap_skipped = tap_games = 0
    for dstr in dates:
        day = date.fromisoformat(dstr)
        try:
            _rows, games_by_matchup = U.fetch_jedibets_day(tmpdir, day)
        except U.FetchError as e:
            print(f"{dstr}: JediBets unreadable ({e}); skipping date")
            continue
        matchups = {}
        for m in games_by_matchup:
            parts = re.match(r"(.+?) at (.+)", m)
            if not parts:
                continue
            aw = U.FULL_NAME_TO_ABBR.get(parts.group(1))
            hm = U.FULL_NAME_TO_ABBR.get(parts.group(2))
            if aw and hm:
                matchups[m] = (aw, hm)
        added = skipped = games = 0
        jb_a = jb_s = jb_g = 0
        vf_a = vf_s = vf_g = 0
        tap_a = tap_s = tap_g = 0
        first = True
        for m, (aw, hm) in sorted(matchups.items()):
            key = f"{dstr}:{aw}@{hm}"
            fs_done = key in table["seen"]
            jb_done = key in jb_table["seen"]
            vf_done = key in vf_table["seen"]
            tap_done = key in tap_table["seen"]
            ev_done = (U.fs_game_has_events(table, dstr, aw)
                       and U.fs_game_has_events(table, dstr, hm))
            if fs_done and jb_done and vf_done and tap_done and ev_done:
                continue
            if not first:
                time.sleep(args.delay)
            first = False
            try:
                html = U.http_get(U.bref_pbp_url(day, hm), tmpdir,
                                  f"bref-pbp-{dstr}-{aw}-{hm}",
                                  timeout=20, retries=0)
                events = U._pbp_events(html)
                first_fga = ({} if (fs_done and ev_done) else
                             U._pbp_first_fga(events))
                jumpball = (None if (jb_done and tap_done) else
                            U._pbp_jumpball(html))
                very_first = (None if vf_done else
                              U._pbp_very_first_fga(events))
            except Exception as e:
                print(f"  {key}: PBP unreadable ({e}); will retry later")
                continue
            a, s = U.accumulate_firstshot(table, dstr, aw, hm, first_fga,
                                          universe)
            added += a
            skipped += s
            if not fs_done:
                games += 1
            ja, js = U.accumulate_jumptip(jb_table, dstr, aw, hm, jumpball,
                                          team_of)
            jb_a += ja
            jb_s += js
            if not jb_done:
                jb_g += 1
            va, vs = U.accumulate_veryfirst(vf_table, dstr, aw, hm,
                                            very_first, universe)
            vf_a += va
            vf_s += vs
            if not vf_done:
                vf_g += 1
            ta, ts = U.accumulate_tiptap(tap_table, dstr, aw, hm, jumpball,
                                         team_of)
            tap_a += ta
            tap_s += ts
            if not tap_done:
                tap_g += 1
        total_added += added
        total_skipped += skipped
        total_games += games
        jb_added += jb_a
        jb_skipped += jb_s
        jb_games += jb_g
        vf_added += vf_a
        vf_skipped += vf_s
        vf_games += vf_g
        tap_added += tap_a
        tap_skipped += tap_s
        tap_games += tap_g
        U.save_firstshot(path, table)
        U.save_jumptip(jb_path, jb_table)
        U.save_veryfirst(vf_path, vf_table)
        U.save_tiptap(tap_path, tap_table)
        print(f"{dstr}: {games} games, +{added} first-FGA records, "
              f"{skipped} unresolvable; +{jb_a} jump-ball records, "
              f"{jb_s} unresolvable; +{vf_a} very-first records, "
              f"{vf_s} unresolvable; +{tap_a} tap-to records, "
              f"{tap_s} unresolvable")
    print(f"\ndone: {total_games} games, +{total_added} first-shot records, "
          f"{total_skipped} unresolvable; table now "
          f"{sum(table['games'].values())} team-games, "
          f"{len(table.get('events') or [])} dated events")
    print(f"jump-ball: {jb_games} games, +{jb_added} records, "
          f"{jb_skipped} unresolvable; table now "
          f"{sum(jb_table['games'].values())} team-games")
    print(f"very-first: {vf_games} games, +{vf_added} records, "
          f"{vf_skipped} unresolvable; table now "
          f"{sum(vf_table['games'].values())} team-games")
    print(f"tap-to: {tap_games} games, +{tap_added} records, "
          f"{tap_skipped} unresolvable; table now "
          f"{sum(tap_table['games'].values())} tip wins")
    print(f"wrote {path}, {jb_path}, {vf_path} and {tap_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
