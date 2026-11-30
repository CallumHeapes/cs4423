"""elite_compare.py — how your team compares with the top managers, gameweek by gameweek.

Used by review_history.py. Compares your points with the top managers' points,
how much of your squad and captaincy they share, and which players they owned
that you didn't (and the reverse). Uses only data the FPL API publishes.

Caveat: the top-manager list is today's, so it reflects managers who have done
well overall, not who was top in each past gameweek.
"""

from __future__ import annotations

import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import fetch_data

TOP_N = 50
CONSENSUS = 0.5    # owned by at least half the top managers = consensus pick
DIFFERENTIAL = 0.1  # owned by at most a tenth of them = your differential


def _manager_points(mid: int) -> dict[int, int]:
    history = fetch_data.get_entry_history(mid)
    return {g["event"]: g["points"] for g in history.get("current", [])}


def _manager_histories(ids: list[int]) -> dict[int, dict[int, int]]:
    def one(mid: int):
        try:
            return mid, _manager_points(mid)
        except RuntimeError:
            return mid, {}

    with ThreadPoolExecutor(max_workers=8) as ex:
        return {mid: pts for mid, pts in ex.map(one, ids) if pts}


def report(team_id: int, bootstrap: dict, finished: list[int]) -> str:
    names = {el["id"]: el["web_name"] for el in bootstrap["elements"]}
    top_ids = fetch_data.get_top_manager_ids(TOP_N)
    histories = _manager_histories(top_ids)
    our_points = {g["event"]: g["points"]
                  for g in fetch_data.get_entry_history(team_id).get("current", [])}

    rows = []
    missed_pts: Counter = Counter()
    missed_n: Counter = Counter()
    diff_pts: Counter = Counter()
    for gw in finished:
        if gw not in our_points:
            continue
        elite_pts = [h[gw] for h in histories.values() if gw in h]
        if not elite_pts:
            continue
        ours = {pk["element"]: pk for pk in fetch_data.get_entry_picks(gw, team_id)["picks"]}
        our_cap = next((i for i, pk in ours.items() if pk.get("is_captain")), None)
        elite = fetch_data.get_manager_picks_bulk(top_ids, gw)
        n = len(elite)
        live = {e["id"]: e["stats"]["total_points"]
                for e in fetch_data.get_event_live(gw)["elements"]}

        share: Counter = Counter()
        captains: Counter = Counter()
        overlaps, cap_matches = [], 0
        for payload in elite.values():
            owned = {pk["element"] for pk in payload["picks"]}
            share.update(owned)
            overlaps.append(len(owned & set(ours)))
            cap = next((pk["element"] for pk in payload["picks"] if pk.get("is_captain")), None)
            if cap is not None:
                captains[cap] += 1
                cap_matches += cap == our_cap

        for pid, count in share.items():
            if count / n >= CONSENSUS and pid not in ours:
                missed_pts[pid] += live.get(pid, 0)
                missed_n[pid] += 1
        for pid in ours:
            if share.get(pid, 0) / n <= DIFFERENTIAL:
                diff_pts[pid] += live.get(pid, 0)

        elite_cap = captains.most_common(1)[0][0] if captains else None
        rows.append({
            "gw": gw, "ours": our_points[gw], "elite_avg": statistics.mean(elite_pts),
            "elite_med": statistics.median(elite_pts),
            "overlap": statistics.mean(overlaps) if overlaps else 0.0,
            "cap_match": cap_matches / n if n else 0.0,
            "our_cap": names.get(our_cap, "—"),
            "our_cap_pts": live.get(our_cap, 0) if our_cap else 0,
            "elite_cap": names.get(elite_cap, "—") if elite_cap else "—",
            "elite_cap_pts": live.get(elite_cap, 0) if elite_cap else 0,
        })

    if not rows:
        return "_No gameweeks with top-manager data yet._\n"

    out = ["## Your team vs the top 50", "",
           "| GW | Your pts | Top-50 avg | Top-50 median | Shared players (of 15) | "
           "Same captain | Your captain (pts) | Top-50 captain (pts) |",
           "|----|----------|------------|---------------|------------------------|"
           "--------------|--------------------|----------------------|"]
    for r in rows:
        out.append(f"| {r['gw']} | {r['ours']} | {r['elite_avg']:.0f} | "
                   f"{r['elite_med']:.0f} | {r['overlap']:.1f} | {r['cap_match']:.0%} | "
                   f"{r['our_cap']} ({r['our_cap_pts']}) | "
                   f"{r['elite_cap']} ({r['elite_cap_pts']}) |")

    gap = statistics.mean(r["elite_avg"] - r["ours"] for r in rows)
    out += ["", "## Summary", "",
            f"- Top-50 average beat you by **{gap:.1f} points** a gameweek.",
            f"- You shared **{statistics.mean(r['overlap'] for r in rows):.1f}** of 15 "
            "players with the average top manager.",
            f"- You matched the top managers' captain **"
            f"{statistics.mean(r['cap_match'] for r in rows):.0%}** of the time.",
            ""]
    if missed_pts:
        out += ["Consensus players you missed (owned by at least half the top 50), "
                "by points scored while they were on the consensus list:", ""]
        for pid, pts in missed_pts.most_common(5):
            weeks = missed_n[pid]
            out.append(f"- {names[pid]}: {pts} pts over {weeks} gameweek{'s' if weeks != 1 else ''}")
        out.append("")
    if diff_pts:
        out += ["Your differentials (owned by at most a tenth of the top 50), by points:",
                ""]
        for pid, pts in diff_pts.most_common(5):
            out.append(f"- {names[pid]}: {pts} pts")
        out.append("")
    out.append("_The top-50 list is current, so this shows managers who have done well "
               "overall. Points are actual gameweek points._")
    out.append("")
    return "\n".join(out)
