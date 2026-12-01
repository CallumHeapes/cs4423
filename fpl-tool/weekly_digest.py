"""weekly_digest.py — Phase 2 in-season weekly tracker for Corrib Athletic.

Run once before each deadline (after GW1 locks). It pulls your ACTUAL squad and
produces a single markdown digest: fixture outlook, flagged players (bad runs,
form dips, price-drop risk, availability), budget-matched transfer suggestions
that respect your free transfers and the -4 hit, and a captain pick.

    python weekly_digest.py                 # your team, next deadline
    python weekly_digest.py --free-transfers 2
    python weekly_digest.py --horizon 6 --team-id 5156799

It reuses the exact scoring model from optimize_squad.py, but with the
last-season weight decayed for the current gameweek (see optimize_squad.
weight_for_gw), so last year's data phases out automatically as the season runs.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone

import fetch_data
import optimize_squad as opt

# Flag thresholds.
FDR_BAD = 3.4              # avg fixture difficulty over the horizon
FORM_DIP_REL = 1.5        # form this far below season PPG = a dip
PRICE_DROP_NET = 40000    # net transfers out (this GW) that hints at a price drop
# Rotation risk: a fit player averaging fewer than this many minutes per GW so
# far is playing but not nailed (rotated / a sub at a new club). Needs a few GWs
# of data first — it can't judge a fresh signing with no minutes yet.
ROTATION_MINS_PER_GW = 60
ROTATION_MIN_SAMPLE = 3
# A suggested transfer must beat the player it replaces by at least this much
# projected score (over the horizon) to be worth showing — filters trivial swaps.
MIN_SUGGEST_GAIN = 6.0
ALL_CHIPS = ["wildcard", "freehit", "bboost", "3xc"]  # 2x wildcard over a season
CHIP_LABELS = {"wildcard": "Wildcard", "freehit": "Free Hit",
               "bboost": "Bench Boost", "3xc": "Triple Captain"}

CHIP_LOOKAHEAD = 15        # gameweeks to scan for blanks / doubles
BLANK_ALERT = 4            # >= this many of your 15 blanking = a notable blank GW
ELITE_TEMPLATE = 0.40     # owned by >= this share of top managers = a template pick
TEMPLATE_TOP_N = 50       # how many top managers to read elite ownership from
# Selling a player at/above this price (£m*10) to fund a template hole is a real
# sacrifice, not a free upgrade — we flag it so you weigh it, but never hide it:
# a premium doesn't have to stay every week if you rate the incoming pick.
PREMIUM_SELL = 80
FULL_SQUAD = 15
# A benched player must out-project a same-position starter by at least this many
# *this-week* expected points (opt.week_score scale, not the 5-GW score) before
# we tell you to start them — lineup changes are free (no transfer), so the bar
# is low, but not zero to avoid churn on ties.
LINEUP_MIN_EDGE = 1.5


def _f(v, default: float = 0.0) -> float:
    try:
        return default if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return default


CAPTAIN_FORM_FLOOR = 0.5  # a cold streak can halve a captain's value, not zero it
CAPTAIN_OPP_WEIGHT = 0.5   # weight on the opponent's recent goals conceded
CAPTAIN_TOP_WEIGHT = 0.5   # weight on top managers' captain share last gameweek
ELITE_WEIGHT = 10.0        # transfer rank bonus per 100% top-50 ownership (untested)


def _cap_key(p: opt.Player, el: dict) -> float:
    """This week's captaincy value: the actual next opponent (not a 5-GW average),
    discounted by recent form against season average."""
    base = opt.captain_score(p)
    ppg = _f(el.get("points_per_game"))
    if ppg <= 0:
        return base
    ratio = min(max(_f(el.get("form")) / ppg, 0.0), 1.0)
    return base * (CAPTAIN_FORM_FLOOR + (1 - CAPTAIN_FORM_FLOOR) * ratio)


def captain_eligible(p: opt.Player, el: dict, horizon: int,
                     current_gw: int | None) -> bool:
    """Never captain a doubtful/injured player or one in a form dip."""
    return not any(r.startswith(("availability", "form dip"))
                   for r in flag_reasons(p, el, horizon, current_gw))


def flag_reasons(p: opt.Player, el: dict, horizon: int,
                 current_gw: int | None = None) -> list[str]:
    """Genuine *points* reasons to consider moving this player. Price drops are
    a value signal, not a points one, so they are handled separately (see
    price_drop_risk) and never trigger a transfer suggestion on their own."""
    reasons: list[str] = []
    status = el.get("status", "a")
    chance = el.get("chance_of_playing_next_round")
    news = (el.get("news") or "").strip()
    if status in ("i", "s", "u", "n"):
        label = {"i": "injured", "s": "suspended", "u": "unavailable",
                 "n": "not in squad"}[status]
        reasons.append(f"availability: {news or label}")
    elif chance is not None and chance < 75:
        reasons.append(f"availability: {chance}% to play")
    elif chance == 75 and news:
        reasons.append(f"availability: 🟡 yellow flag — 75% to play ({news})")

    # Rotation risk: fit and featuring, but averaging low minutes (a sub / rotated,
    # e.g. after a move). Distinct from an injury flag; needs a few GWs of sample.
    if (status == "a" and not reasons and current_gw
            and current_gw >= ROTATION_MIN_SAMPLE):
        mins = _f(el.get("minutes"))
        starts = int(_f(el.get("starts")))
        if 0 < mins < ROTATION_MINS_PER_GW * current_gw:
            reasons.append(f"rotation risk (~{mins / current_gw:.0f} mins/GW, "
                           f"{starts} start{'s' if starts != 1 else ''} in "
                           f"{current_gw} GWs)")

    if p.avg_fdr and p.avg_fdr >= FDR_BAD:
        reasons.append(f"tough run (avg FDR {p.avg_fdr:.1f} over next {horizon})")

    form, ppg = _f(el.get("form")), _f(el.get("points_per_game"))
    if ppg > 0 and form < ppg - FORM_DIP_REL:
        reasons.append(f"form dip (form {form:.1f} vs season {ppg:.1f})")
    return reasons


def price_drop_risk(el: dict) -> bool:
    """Heavy net transfers out this GW — hints the player may lose value soon.
    Informational only (affects team value, not points)."""
    net_out = _f(el.get("transfers_out_event")) - _f(el.get("transfers_in_event"))
    return net_out > PRICE_DROP_NET


def suggest_replacements(p: opt.Player, players: list[opt.Player], my_ids: set[int],
                         bank: int, club_counts: Counter, n: int = 2,
                         elite: dict[int, float] | None = None) -> list[opt.Player]:
    """Budget-matched, rule-legal upgrades for a flagged player, ranked by projected
    score plus a bonus for top-50 ownership (the consensus the elite already back).

    Budget = player's current price (approx sale value) + bank. Respects the
    max-3-per-club rule after accounting for the outgoing player.
    """
    elite = elite or {}
    budget = p.cost + bank
    out = []
    for q in players:
        if q.position != p.position or q.id in my_ids:
            continue
        if q.cost > budget or q.score - p.score < MIN_SUGGEST_GAIN:
            continue
        # Club rule: swapping within the same club is fine; otherwise the new
        # club must currently hold < 3 of my players.
        if q.team_id != p.team_id and club_counts.get(q.team_id, 0) >= 3:
            continue
        out.append(q)
    out.sort(key=lambda q: -(q.score + ELITE_WEIGHT * elite.get(q.id, 0.0)))
    return out[:n]


def elite_ownership(top_n: int, gw: int
                    ) -> tuple[dict[int, float], dict[int, float], int]:
    """({player_id: share of the top `top_n` managers who own them},
    {player_id: share who captained them}, managers actually read). Same signal
    benchmark.py uses; the captain shares feed the captaincy score."""
    mgr_ids = fetch_data.get_top_manager_ids(top_n)
    picks_by = fetch_data.get_manager_picks_bulk(mgr_ids, gw)
    n = len(picks_by)
    if not n:
        return {}, {}, 0
    own: Counter = Counter()
    captains: Counter = Counter()
    for p in picks_by.values():
        for pk in p["picks"]:
            own[pk["element"]] += 1
            if pk.get("is_captain"):
                captains[pk["element"]] += 1
    return ({pid: c / n for pid, c in own.items()},
            {pid: c / n for pid, c in captains.items()}, n)


def recent_goals_conceded(fixtures: list[dict], current_gw: int | None,
                          window: int = 3) -> dict[int, float]:
    """{team_id: average goals conceded over its last `window` finished gameweeks}."""
    done = sorted({f["event"] for f in fixtures if f.get("finished") and f["event"]
                   and (current_gw is None or f["event"] <= current_gw)})[-window:]
    conceded: dict[int, list[int]] = {}
    for f in fixtures:
        if f["event"] in done and f.get("finished") and f.get("team_h_score") is not None:
            conceded.setdefault(f["team_h"], []).append(f["team_a_score"])
            conceded.setdefault(f["team_a"], []).append(f["team_h_score"])
    return {team: statistics.mean(goals) for team, goals in conceded.items()}


def next_opponents(fixtures: list[dict], next_gw: int | None) -> dict[int, int]:
    """{team_id: opponent team_id} for the upcoming gameweek."""
    opp: dict[int, int] = {}
    for f in fixtures:
        if next_gw and f["event"] == next_gw:
            opp[f["team_h"]] = f["team_a"]
            opp[f["team_a"]] = f["team_h"]
    return opp


def _z(values: dict[int, float]) -> dict[int, float]:
    xs = list(values.values())
    if len(xs) < 2:
        return {k: 0.0 for k in values}
    mean, sd = statistics.mean(xs), statistics.pstdev(xs)
    return {k: ((v - mean) / sd if sd else 0.0) for k, v in values.items()}


def template_holes(elite: dict[int, float], my_players, by_id, bank: int):
    """Elite picks you don't own, that you could afford by selling one of your
    same-position players. Returns [(hole_player, elite_share, sell_player,
    costly)], most-owned first, where `costly` is True when the funding sale is
    a premium — a judgment call rather than a clean upgrade, never hidden. These
    are rank-protection moves, distinct from the points-based suggestions."""
    my_ids = {p.id for p in my_players}
    holes = sorted(((pid, s) for pid, s in elite.items()
                    if s >= ELITE_TEMPLATE and pid not in my_ids),
                   key=lambda t: -t[1])
    result = []
    for pid, share in holes:
        hp = by_id.get(pid)
        if hp is None:
            continue
        same = [q for q in my_players if q.position == hp.position]
        affordable = [q for q in same if q.cost + bank >= hp.cost]
        if not affordable:  # can't fit with one sale — a bigger restructure
            continue
        # Fund it with the smallest points sacrifice — the weakest affordable
        # player. If even that is a premium, the swap costs you real points; we
        # mark it `costly` and let you decide, rather than pretending it's free.
        sell = min(affordable, key=lambda q: q.score)
        costly = sell.cost >= PREMIUM_SELL
        result.append((hp, share, sell, costly))
    return result


def lineup_check(picks: dict, by_id: dict):
    """Compare your set XI against the best *legal* XI from your 15 on this week's
    expected points (opt.week_score). Formation-aware: a swap can change shape
    (e.g. drop a defender to start a fit forward) as long as it stays a legal FPL
    formation — 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD. Availability is priced in, so an
    injured/benched player is never recommended to start. Returns
    (swaps, bench_order, formation):
      - swaps: [(bring_in, drop, edge)] pairs, biggest first;
      - bench_order: recommended outfield sub order (best this week first), else [];
      - formation: the resulting XI shape, e.g. "4-4-2"."""
    starters, bench = [], []
    for pk in picks.get("picks", []):
        p = by_id.get(pk["element"])
        if p is None:
            continue
        (starters if pk.get("position", 99) <= 11 else bench).append(
            (pk.get("position", 99), p))
    cur_xi = [p for _, p in starters]
    squad = cur_xi + [p for _, p in bench]
    if len(squad) < 11 or not cur_xi:
        return [], [], ""

    optimal = opt.best_xi(squad, opt.week_score)
    cur_ids = {p.id for p in cur_xi}
    opt_ids = {p.id for p in optimal}
    bring_in = sorted((p for p in optimal if p.id not in cur_ids),
                      key=lambda p: -opt.week_score(p))
    drop = sorted((p for p in cur_xi if p.id not in opt_ids),
                  key=lambda p: opt.week_score(p))
    delta = (sum(opt.week_score(p) for p in bring_in)
             - sum(opt.week_score(p) for p in drop))
    swaps = [(bi, dr, opt.week_score(bi) - opt.week_score(dr))
             for bi, dr in zip(bring_in, drop)] if delta >= LINEUP_MIN_EDGE else []

    resulting_xi = optimal if swaps else cur_xi
    formation = opt._formation(resulting_xi)
    # Outfield sub order (best this week first) for the resulting bench.
    xi_ids = {p.id for p in resulting_xi}
    new_bench_out = sorted((p for p in squad if p.id not in xi_ids and p.position != 1),
                           key=lambda p: -opt.week_score(p))
    cur_bench_out = [p for _, p in sorted(bench, key=lambda t: t[0]) if p.position != 1]
    bench_order = new_bench_out if (swaps or [p.id for p in cur_bench_out]
                                    != [p.id for p in new_bench_out]) else []
    return swaps, bench_order, formation


def _render_lineup(swaps, bench_order, formation="") -> str:
    out = ["## Starting XI check", ""]
    if not swaps and not bench_order:
        out.append("_Your XI already starts your best-projected eleven and your "
                   "bench is in autosub order — nothing to change._")
        out.append("")
        return "\n".join(out)
    if swaps:
        note = f" (your XI becomes {formation})" if formation else ""
        out.append("_A player on your bench out-projects one in your XI on this "
                   "week's fixtures. These are **free** — no transfer, no hit — so "
                   f"make the change before the deadline{note}:_")
        out.append("")
        rows = ["| Start (from bench) | Bench (from XI) | Δ this week |",
                "|--------------------|-----------------|-------------|"]
        for bi, dr, edge in swaps:
            rows.append(f"| {bi.name} ({bi.team_short}, {bi.position_name}) | "
                        f"{dr.name} ({dr.team_short}, {dr.position_name}) | "
                        f"+{edge:.1f} |")
        out.append("\n".join(rows))
        out.append("")
    if bench_order:
        order_str = " → ".join(p.name for p in bench_order)
        out.append(f"_Bench order for autosubs (strongest first): **{order_str}**. "
                   "Reorder so your best sub comes on first if a starter is a "
                   "no-show._")
        out.append("")
    return "\n".join(out)


def performance_summary(history: dict) -> str:
    """Season-so-far scoreboard from the entry's per-GW history."""
    current = history.get("current", [])
    if not current:
        return ""
    latest = current[-1]
    prev = current[-2] if len(current) >= 2 else None
    gw = latest.get("event")
    gw_pts = latest.get("points", 0)
    bench = latest.get("points_on_bench", 0)
    total = latest.get("total_points", 0)
    o_rank = latest.get("overall_rank")
    value = latest.get("value", 0) / 10
    hit = latest.get("event_transfers_cost", 0)

    out = ["## Season so far", ""]
    line = f"- **GW{gw}:** {gw_pts} pts"
    if hit:
        line += f" (after a −{hit} hit)"
    line += f" · {bench} left on the bench"
    out.append(line)
    if o_rank is not None:
        move = ""
        if prev and prev.get("overall_rank"):
            delta = prev["overall_rank"] - o_rank  # + = climbed
            if delta > 0:
                move = f" ▲ {delta:,} places"
            elif delta < 0:
                move = f" ▼ {abs(delta):,} places"
        out.append(f"- **Overall rank:** {o_rank:,}{move}")
    out.append(f"- **Total points:** {total} · **Squad value:** £{value:.1f}m")
    # Best / worst GW so far.
    if len(current) >= 2:
        best = max(current, key=lambda g: g.get("points", 0))
        worst = min(current, key=lambda g: g.get("points", 0))
        out.append(f"- **Best GW:** {best.get('points')} (GW{best.get('event')}) · "
                   f"**Worst:** {worst.get('points')} (GW{worst.get('event')})")
    out.append("")
    return "\n".join(out)


def _team_gw_counts(fixtures, current_gw, lookahead):
    """team_id -> {gw: number of fixtures} for the scheduled GWs ahead.

    Only scheduled fixtures (event set) count. Blank/double gameweeks don't exist
    in the data until cup rounds are drawn mid-season, so pre-season every team
    shows exactly one fixture per GW and this correctly reports nothing notable.
    """
    hi = (current_gw or 0) + lookahead
    counts = {}
    for f in fixtures:
        ev = f["event"]
        if ev is None or (current_gw is not None and ev <= current_gw) or ev > hi:
            continue
        for tid in (f["team_h"], f["team_a"]):
            counts.setdefault(tid, {}).setdefault(ev, 0)
            counts[tid][ev] += 1
    return counts


def fixture_radar(fixtures, my_players, current_gw, lookahead=CHIP_LOOKAHEAD):
    """Per upcoming GW: which of my players blank (0 fixtures) or double (2+),
    and the total fixture load across my 15 (a Bench Boost score)."""
    counts = _team_gw_counts(fixtures, current_gw, lookahead)
    gws = sorted({f["event"] for f in fixtures if f["event"] is not None
                  and (current_gw is None or f["event"] > current_gw)
                  and f["event"] <= (current_gw or 0) + lookahead})
    radar = {}
    for gw in gws:
        blanks = [p for p in my_players if counts.get(p.team_id, {}).get(gw, 0) == 0]
        doubles = [p for p in my_players if counts.get(p.team_id, {}).get(gw, 0) >= 2]
        load = sum(counts.get(p.team_id, {}).get(gw, 0) for p in my_players)
        radar[gw] = {"blanks": blanks, "doubles": doubles, "load": load}
    return radar


def recommend_chips(radar, my_players, chips_available_labels):
    """Suggest when to play each still-available chip, from the fixture radar."""
    lines = []
    avail = set(chips_available_labels)
    if not radar:
        return lines

    def top_attackers(pool, k=3):
        return sorted((p for p in pool if p.position in (3, 4)),
                      key=lambda p: -p.attack_pts)[:k]

    # Bench Boost — the GW your 15 have the most fixtures (doubles pay double).
    if "Bench Boost" in avail:
        bb = max(radar, key=lambda g: radar[g]["load"])
        if radar[bb]["load"] > FULL_SQUAD:
            n_dbl = len(radar[bb]["doubles"])
            lines.append(f"- **Bench Boost → GW{bb}**: {n_dbl} of your 15 have a "
                         f"double ({radar[bb]['load']} total fixtures) — the most "
                         "points on the board from a full 15.")
        else:
            lines.append("- **Bench Boost**: hold — no double gameweek scheduled "
                         "yet where your squad plays twice.")

    # Triple Captain — a premium attacker with a double gameweek.
    if "Triple Captain" in avail:
        tc = None
        for gw in sorted(radar):
            dbl_att = [p for p in top_attackers(radar[gw]["doubles"], 5)]
            if dbl_att:
                tc = (gw, max(dbl_att, key=lambda p: p.attack_pts))
                break
        if tc:
            lines.append(f"- **Triple Captain → GW{tc[0]}**: {tc[1].name} "
                         f"({tc[1].team_short}) plays twice — captain haul on two "
                         "games.")
        else:
            lines.append("- **Triple Captain**: hold for a double gameweek for one "
                         "of your big attackers.")

    # Free Hit — the worst blank gameweek for you (field a one-week team).
    if "Free Hit" in avail:
        fh = max(radar, key=lambda g: len(radar[g]["blanks"]))
        n = len(radar[fh]["blanks"])
        if n >= BLANK_ALERT:
            lines.append(f"- **Free Hit → GW{fh}**: {n} of your 15 blank — field a "
                         "full temporary team instead of carrying blanks.")
        else:
            lines.append("- **Free Hit**: hold — no big blank gameweek scheduled "
                         "for your squad yet.")

    # Wildcard — restructure ahead of a blank-heavy stretch.
    if "Wildcard" in avail:
        worst = max(radar, key=lambda g: len(radar[g]["blanks"]))
        if len(radar[worst]["blanks"]) >= BLANK_ALERT:
            lines.append(f"- **Wildcard**: consider before GW{worst} to move players "
                         "off the blanking clubs (a permanent fix vs Free Hit's "
                         "one-week patch).")
        else:
            lines.append("- **Wildcard**: hold — no fixture pile-up forcing your "
                         "hand yet.")
    return lines


def _render_radar(radar, current_gw):
    notable = [(gw, r) for gw, r in sorted(radar.items())
               if r["blanks"] or r["doubles"]]
    out = ["## Fixture radar — blanks & doubles ahead", ""]
    if not notable:
        out.append("_No blank or double gameweeks scheduled for your squad yet. "
                   "These appear mid-season when cup rounds are drawn — this will "
                   "populate then._")
        out.append("")
        return "\n".join(out)
    rows = ["| GW | Your blanks | Your doubles |",
            "|----|-------------|--------------|"]
    for gw, r in notable:
        b = ", ".join(p.name for p in r["blanks"]) or "—"
        d = ", ".join(p.name for p in r["doubles"]) or "—"
        rows.append(f"| {gw} | {b} | {d} |")
    out.append("\n".join(rows))
    out.append("")
    return "\n".join(out)


def log_run(path: str, next_gw: int, my_players, captain) -> None:
    """Record this run's projections and captain pick, keyed by gameweek, so
    review_history.py can later compare them with what actually happened."""
    try:
        with open(path) as f:
            log = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        log = {"runs": {}}
    log["runs"][str(next_gw)] = {
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "captain": {"id": captain.id, "name": captain.name},
        "projections": {str(p.id): round(opt.week_score(p), 2) for p in my_players},
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(log, f, indent=1)


def build_digest(*, team_id: int, horizon: int, free_transfers: int,
                 offline: bool, use_template: bool = True,
                 template_top_n: int = TEMPLATE_TOP_N,
                 log_path: str | None = None) -> str:
    bootstrap = fetch_data.get_bootstrap(refresh=not offline, offline=offline)
    fixtures = fetch_data.get_fixtures(refresh=not offline, offline=offline)
    current_gw, next_gw = fetch_data.current_and_next_gw(bootstrap)

    if current_gw is None:
        return ("# Weekly digest\n\nNo gameweek has locked yet — Phase 2 works "
                "once GW1 is underway. Until then use `optimize_squad.py` to "
                "build your initial squad.")

    ids = [el["id"] for el in bootstrap["elements"]]
    last_season = fetch_data.get_last_season_stats(
        ids, refresh=not offline, offline=offline,
        progress=lambda m: print(m, file=sys.stderr))
    weight = opt.weight_for_gw(next_gw)
    # Team strength: betting odds -> ClubElo -> last-good (survives a Colab
    # re-clone) -> FPL/neutral — the same resolver the optimizer uses.
    elo_by_team, strength_source = opt.load_team_strength(
        bootstrap, offline=offline)

    players = opt.build_players(bootstrap, fixtures, horizon, last_season, weight,
                               elo_by_team=elo_by_team)
    by_id = {p.id: p for p in players}
    el_by_id = {el["id"]: el for el in bootstrap["elements"]}

    picks = fetch_data.get_entry_picks(current_gw, team_id)
    entry = fetch_data.get_entry(team_id, refresh=not offline, offline=offline)
    history = fetch_data.get_entry_history(team_id)

    my_pick_ids = [pk["element"] for pk in picks["picks"]]
    my_ids = set(my_pick_ids)
    current_cap = next((pk["element"] for pk in picks["picks"] if pk.get("is_captain")), None)
    bank = picks.get("entry_history", {}).get("bank", 0)
    squad_value = picks.get("entry_history", {}).get("value", 0)
    chips_used = {c.get("name") for c in history.get("chips", [])}
    available_chips = [CHIP_LABELS[c] for c in ALL_CHIPS if c not in chips_used]

    my_players = [by_id[i] for i in my_pick_ids if i in by_id]
    club_counts = Counter(p.team_id for p in my_players)

    print(f"Reading top managers' squads and captains from the top {template_top_n} "
          "managers...", file=sys.stderr)
    elite, cap_share, n_elite = elite_ownership(template_top_n, current_gw)

    # Flag (real points concerns) + suggest; price drops tracked separately.
    flagged = []
    price_watch = []
    for p in my_players:
        reasons = flag_reasons(p, el_by_id.get(p.id, {}), horizon, current_gw)
        if reasons:
            # Don't suggest replacements for availability-flagged players.
            has_availability_flag = any("availability:" in r for r in reasons)
            suggestions = [] if has_availability_flag else suggest_replacements(
                p, players, my_ids, bank, club_counts, elite=elite)
            flagged.append((p, reasons, suggestions))
        if price_drop_risk(el_by_id.get(p.id, {})):
            price_watch.append(p)

    # Captaincy: this week's fixture value, plus the upcoming opponent's recent goals
    # conceded and how many top managers captained each player last gameweek (both
    # known before the deadline). Captains must be attackers with a fixture and
    # no doubt or form dip; the weights are untested, so they stay modest.
    conceded = recent_goals_conceded(fixtures, current_gw)
    opp_of = next_opponents(fixtures, next_gw)

    attackers = [p for p in my_players if p.position in (3, 4)]
    opp_conc = {}
    for p in attackers:
        opp = opp_of.get(p.team_id)
        opp_conc[p.id] = conceded.get(opp, 1.0) if opp else 1.0
    fixture_val = {p.id: _cap_key(p, el_by_id.get(p.id, {})) for p in attackers}
    top_share = {p.id: cap_share.get(p.id, 0.0) for p in attackers}
    z_fix, z_opp, z_top = _z(fixture_val), _z(opp_conc), _z(top_share)
    cap_score = {p.id: z_fix[p.id] + CAPTAIN_OPP_WEIGHT * z_opp[p.id]
                 + CAPTAIN_TOP_WEIGHT * z_top[p.id] for p in attackers}
    cap_detail = {p.id: {"score": cap_score[p.id], "opp": opp_conc[p.id],
                         "top": top_share[p.id]} for p in attackers}

    with_fixture = [p for p in attackers if p.next_n]
    eligible = [p for p in with_fixture
                if captain_eligible(p, el_by_id.get(p.id, {}), horizon, current_gw)]
    cap_pool = eligible or with_fixture or attackers or my_players

    def cap_value(p):
        return cap_score.get(p.id, float("-inf"))

    captain = max(cap_pool, key=cap_value)
    vice_pool = [p for p in cap_pool if p.team_id != captain.team_id] or \
                [p for p in cap_pool if p.id != captain.id]
    vice = max(vice_pool, key=cap_value)
    if log_path and next_gw:
        log_run(log_path, next_gw, my_players, captain)

    # Blank/double radar + chip predictor.
    radar = fixture_radar(fixtures, my_players, current_gw)
    radar_md = _render_radar(radar, current_gw)
    chip_lines = recommend_chips(radar, my_players, available_chips)
    chip_md = ""
    if available_chips:
        chip_md = "## Chip watch\n\n" + (
            "\n".join(chip_lines) if chip_lines else
            "_No chips available._") + "\n"

    # Starting XI / bench-order check — free points you may be leaving benched.
    swaps, bench_order, formation = lineup_check(picks, by_id)
    lineup_md = _render_lineup(swaps, bench_order, formation)

    perf_md = performance_summary(history)

    price_md = ""
    if price_watch:
        names = ", ".join(f"{p.name} ({p.team_short})" for p in price_watch)
        price_md = ("## Price watch (value only)\n\n_Heavy net transfers out — "
                    "these may drop £0.1m soon. A team-value note, **not** a reason "
                    f"to sell: {names}._\n")

    # Template holes — elite picks you're missing that you could afford.
    template_md = ""
    if use_template:
        holes = template_holes(elite, my_players, by_id, bank) if elite else []
        template_md = _render_template(holes, n_elite)

    return _render(entry, next_gw, bank, squad_value, free_transfers,
                   available_chips, my_players, flagged, captain, vice,
                   current_cap, weight, horizon, el_by_id,
                   extra=template_md + "\n" + price_md + "\n" + radar_md + "\n" + chip_md,
                   perf_md=perf_md, lineup_md=lineup_md,
                   strength_source=strength_source, n_strength=len(elo_by_team),
                   cap_detail=cap_detail, elite=elite)


def _render_template(holes, n_elite) -> str:
    out = [f"## Template holes — what the top {n_elite} managers own that you don't",
           ""]
    if not holes:
        out.append("_You cover the affordable template — no elite pick is both "
                   "heavily owned and a one-transfer add for you right now._")
        out.append("")
        return "\n".join(out)
    out.append("_Rank-protection moves: if one of these hauls, the field pulls "
               "away from you. Ranked by elite ownership._")
    out.append("")
    rows = ["| Bring in | Pos | Club | £m | Elite% | Fund by selling | Δ score |",
            "|----------|-----|------|----|--------|-----------------|---------|"]
    costly_any = False
    for hp, share, sell, costly in holes[:6]:
        delta = hp.score - sell.score
        mark = " ⚠" if costly else ""
        costly_any = costly_any or costly
        rows.append(f"| {hp.name} | {hp.position_name} | {hp.team_short} | "
                    f"{hp.cost_m:.1f} | {share*100:.0f}% | {sell.name} "
                    f"(£{sell.cost_m:.1f}m){mark} | {delta:+.1f} |")
    out.append("\n".join(rows))
    out.append("")
    out.append("_Δ score is the projected-points change over the horizon — a "
               "small/negative Δ can still be worth it purely to cover rank risk._")
    if costly_any:
        out.append("")
        out.append("_⚠ funding this sells a premium, so the model has it costing "
                   "you points — a judgment call, not a free upgrade. Worth it if "
                   "you rate the incoming pick over the one you'd drop._")
    out.append("")
    return "\n".join(out)


def _render(entry, next_gw, bank, squad_value, free_transfers, available_chips,
            my_players, flagged, captain, vice, current_cap, weight, horizon,
            el_by_id, extra="", perf_md="", lineup_md="",
            strength_source="FPL/neutral", n_strength=0, cap_detail=None,
            elite=None) -> str:
    cap_detail = cap_detail or {}
    elite = elite or {}
    # Defensive: never let a non-string section crash the whole digest.
    extra = extra if isinstance(extra, str) else ("" if extra is None else str(extra))
    perf_md = perf_md if isinstance(perf_md, str) else ("" if perf_md is None else str(perf_md))
    lineup_md = lineup_md if isinstance(lineup_md, str) else ""
    name = entry.get("name", "My team")
    order = {1: 0, 2: 1, 3: 2, 4: 3}
    out = [f"# {name} — Gameweek {next_gw} digest", ""]
    if perf_md.strip():
        out.append(perf_md.rstrip())
        out.append("")
    out.append(f"**In the bank:** £{bank/10:.1f}m · **Squad value:** "
               f"£{squad_value/10:.1f}m · **Free transfers:** {free_transfers} "
               f"(extra transfers cost -4 pts)  ")
    out.append(f"**Chips available:** {', '.join(available_chips) or 'none'}  ")
    out.append(f"**Data basis:** last-season weight {weight:.2f} "
               f"(decaying to 0 by GW{opt.DECAY_GWS}) — current form takes over "
               "as the season runs.  ")
    if n_strength:
        out.append(f"**Team strength:** {strength_source} ratings for "
                   f"{n_strength} clubs (forward-looking quality prior).")
    else:
        out.append(f"**Team strength:** {strength_source} — external source "
                   "unreachable, using FPL's own ratings.")
    out.append("")

    # Squad overview.
    out.append(f"## Your squad — next {horizon} GWs")
    out.append("")
    rows = ["| Pos | Player | Club | £m | Score | xGI/90 | Fix (FDR) | Watch |",
            "|-----|--------|------|----|-------|--------|-----------|-------|"]
    flag_map = {p.id: reasons for p, reasons, _ in flagged}
    for p in sorted(my_players, key=lambda x: (order[x.position], -x.score)):
        fdr = f"{p.n_fixtures} ({p.avg_fdr:.1f})" if p.avg_fdr else f"{p.n_fixtures}"
        watch = "⚠️" if p.id in flag_map else "—"
        rows.append(f"| {p.position_name} | {p.name} | {p.team_short} | "
                    f"{p.cost_m:.1f} | {p.score:.1f} | {p.xgi90:.2f} | {fdr} | {watch} |")
    out.append("\n".join(rows))
    out.append("")

    # Starting XI / bench check — free points before any transfer talk.
    if lineup_md.strip():
        out.append(lineup_md.rstrip())
        out.append("")

    # Flags + transfer suggestions.
    out.append("## Flags & transfer suggestions")
    out.append("")
    if not flagged:
        out.append("No pressing concerns — every player is fit, in form, and has "
                   "a reasonable run. **Consider rolling your transfer** (bank it, "
                   "up to 5).")
    else:
        for p, reasons, repl in sorted(flagged, key=lambda t: -len(t[1])):
            out.append(f"**{p.name} ({p.team_short}, £{p.cost_m:.1f}m)** — "
                       + "; ".join(reasons))
            if repl:
                for q in repl:
                    el = el_by_id.get(q.id, {})
                    delta = q.score - p.score
                    cost_diff = ((q.cost - p.cost) / 10)
                    money = ("free swap" if cost_diff <= 0 else f"+£{cost_diff:.1f}m")
                    out.append(f"  - → **{q.name} ({q.team_short}, £{q.cost_m:.1f}m)** "
                               f"— +{delta:.1f} projected over {horizon} GWs, {money}, "
                               f"form {_f(el.get('form')):.1f}, own {q.selected_by:.1f}%, "
                               f"top-50 own {elite.get(q.id, 0.0) * 100:.0f}%")
            else:
                out.append("  - _No budget-matched upgrade found — hold, or free up "
                           "funds elsewhere._")
            out.append("")

    # Transfer strategy.
    out.append("## Transfer plan")
    out.append("")
    n_flagged = len(flagged)
    if n_flagged == 0:
        out.append(f"- Nothing forced. Roll to bank a 2nd free transfer for next week.")
    else:
        out.append(f"- You have **{free_transfers} free transfer(s)**. "
                   f"{n_flagged} player(s) flagged.")
        if n_flagged > free_transfers:
            hits = n_flagged - free_transfers
            out.append(f"- Addressing all of them needs {hits} extra transfer(s) "
                       f"= **-{hits*4} pts**. Only take a hit if a suggested swap's "
                       "projected gain clearly beats 4 pts; otherwise do the single "
                       "highest-gain move and roll the rest.")
        else:
            out.append("- All flagged players can be addressed within your free "
                       "transfers — no points hit needed.")
    out.append("")

    # Captaincy.
    out.append(f"## Captaincy — GW{next_gw}")
    out.append("")
    cur = next((p for p in my_players if p.id == current_cap), None)
    if cur and cur.id != captain.id:
        cur_fix = f" ({cur.next_opp})" if cur.next_opp else ""
        out.append(f"- Your current captain is **{cur.name}**{cur_fix}; the model "
                   f"prefers **{captain.name}** on this week's fixture.")
    cap_fix = f" vs {captain.next_opp}" if captain.next_opp else ""
    out.append(f"- **Captain: {captain.name} ({captain.team_short})**{cap_fix} — "
               f"best this-week fixture (xGI/90 {captain.xgi90:.2f}, ease "
               f"{captain.next_attack_ease:.2f}×"
               + (", on penalties" if captain.is_pen_taker else "") + ").")
    out.append(f"- **Vice: {vice.name} ({vice.team_short})"
               + (f" vs {vice.next_opp}" if vice.next_opp else "") + "** — backup "
               "threat from a different club.")
    # Ranked shortlist so a big-name pick with a hard fixture is visibly demoted.
    ranked = sorted([p for p in my_players if p.position in (3, 4)],
                    key=lambda p: cap_detail.get(p.id, {}).get("score", float("-inf")),
                    reverse=True)[:4]
    if len(ranked) > 1:
        out.append("")
        out.append("_This week's armband options. Score = fixture value (attacking "
                   "threat × ease, discounted for form) + opponent goals conceded "
                   f"over their last three matches (weight {CAPTAIN_OPP_WEIGHT}) + "
                   "share of top managers who captained the player last gameweek "
                   f"(weight {CAPTAIN_TOP_WEIGHT}). Untested weights._")
        out.append("")
        out.append("| Player | Fixture | FDR | xGI/90 | Ease | Form | Opp goals conceded "
                   "| Top managers captained | Score | Captain? |")
        out.append("|--------|---------|-----|--------|------|------|--------------------"
                   "|------------------------|-------|----------|")
        for p in ranked:
            el = el_by_id.get(p.id, {})
            detail = cap_detail.get(p.id, {})
            fx = p.next_opp or "blank"
            fdr = f"{p.next_fdr:.0f}" if (p.next_n and p.next_fdr) else "—"
            ease = f"{p.next_attack_ease:.2f}×" if p.next_n else "— (blank)"
            ok = ("yes" if captain_eligible(p, el, horizon, None)
                  else "no (doubt / form dip)")
            out.append(f"| {p.name} ({p.team_short}) | {fx} | {fdr} | "
                       f"{p.xgi90:.2f} | {ease} | {_f(el.get('form')):.1f} | "
                       f"{detail.get('opp', 0):.1f} | {detail.get('top', 0) * 100:.0f}% | "
                       f"{detail.get('score', 0):+.2f} | {ok} |")
    out.append("")

    if extra.strip():
        out.append(extra.rstrip())
        out.append("")
    out.append("> Prices, availability and fixtures are pulled live at run time.")
    out.append("")
    return "\n".join(out)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 2 — weekly in-season FPL digest for your team.")
    parser.add_argument("--team-id", type=int, default=fetch_data.default_team_id(),
                        help="FPL entry id (default from team_id.txt / 5156799)")
    parser.add_argument("--horizon", type=int, default=5,
                        help="fixture look-ahead in gameweeks (default 5; try 4-6)")
    parser.add_argument("--free-transfers", type=int, default=1,
                        help="your free transfers this week (the public API can't "
                             "report this reliably; default 1)")
    parser.add_argument("--no-template", action="store_true",
                        help="skip the template-holes section (the top managers are "
                             "still read for captaincy)")
    parser.add_argument("--top", type=int, default=TEMPLATE_TOP_N,
                        help=f"how many top managers to read for template holes "
                             f"(default {TEMPLATE_TOP_N})")
    parser.add_argument("--offline", action="store_true",
                        help="use the cached ./data snapshot instead of fetching live")
    parser.add_argument("--log", default=os.path.expanduser("~/.fpl_digest_log.json"),
                        help="where to log each run's projections for review_history.py "
                             "(on Colab, use a Drive path so it survives restarts)")
    args = parser.parse_args(argv)

    try:
        digest = build_digest(team_id=args.team_id, horizon=args.horizon,
                              free_transfers=args.free_transfers, offline=args.offline,
                              use_template=not args.no_template, template_top_n=args.top,
                              log_path=args.log)
    except (RuntimeError, opt.OptimizationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
