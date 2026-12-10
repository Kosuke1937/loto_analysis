#!/usr/bin/env python3
"""Audit archived Loto6 ten-ticket forecasts without changing source records.

Examples:
  python scripts/audit_loto6_forecast.py --forecast data/loto6-2160-reconstructed-blind.json
  python scripts/audit_loto6_forecast.py --forecast data/loto6-forecast-2158-predraw.json

Only data/loto6-chunk-*.js is accepted as the result authority. Unknown results
are PENDING, not zero-match failures. Actual purchases are never inferred.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from math import comb
from pathlib import Path
import re
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE = comb(43, 6)


def load_history(data_dir: Path) -> dict[int, dict[str, Any]]:
    """Parse repository-owned static JavaScript chunks, not web placeholders."""
    chunks = list(data_dir.glob("loto6-chunk-*.js"))
    if not chunks:
        raise ValueError(f"No Loto6 history chunks in {data_dir}")
    chunks.sort(key=lambda p: int(re.search(r"chunk-(\d+)\.js$", p.name).group(1)))
    draws: dict[int, dict[str, Any]] = {}
    for path in chunks:
        raw = path.read_text(encoding="utf-8")
        marker = "window.LOTO6_CHUNKS.push("
        if raw.count(marker) != 1:
            raise ValueError(f"Unexpected JS chunk layout: {path}")
        payload = raw.split(marker, 1)[1].split(");", 1)[0]
        for row in json.loads(payload):
            if len(row) < 9:
                raise ValueError(f"Incomplete history row in {path}: {row}")
            no, date, *rest = row
            nums = rest[:6]
            bonus = rest[6]
            validate_numbers(nums)
            if type(no) is not int or no in draws:
                raise ValueError(f"Duplicate/invalid draw number: {no}")
            if not (type(bonus) is int and bonus in range(1, 44) and bonus not in nums):
                raise ValueError(f"Invalid bonus for draw {no}")
            draws[no] = {"date": date, "main": nums, "bonus": bonus}
    return draws


def validate_numbers(nums: Any) -> None:
    if not isinstance(nums, list) or len(nums) != 6:
        raise ValueError("Each ticket must contain six numbers")
    if any(type(n) is not int or not 1 <= n <= 43 for n in nums):
        raise ValueError("Each number must be an integer 1..43")
    if len(set(nums)) != 6:
        raise ValueError("Each ticket must have six distinct numbers")


def read_forecast(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    draw = data.get("draw", data.get("target"))
    cutoff = next((data[key] for key in (
        "predictionCutoffDraw", "trainingDataEnds", "trainedThrough", "latestKnownDraw"
    ) if key in data), None)
    tickets = next((data[key] for key in ("tickets", "prediction", "predicted")
                    if key in data), None)
    if type(draw) is not int or type(cutoff) is not int or cutoff >= draw:
        raise ValueError("Forecast requires draw and earlier history cutoff")
    if not isinstance(tickets, list) or len(tickets) != 10:
        raise ValueError("Forecast must contain exactly ten tickets")
    for ticket in tickets:
        validate_numbers(ticket)
    if len({tuple(sorted(t)) for t in tickets}) != 10:
        raise ValueError("Forecast tickets must be unique")
    marker = " ".join(str(data.get(k, "")) for k in (
        "status", "predictionStatus", "forecastLabel", "createdIn", "reconstructedOn"
    )).lower()
    provenance = "retrospective" if any(w in marker for w in (
        "postdraw", "post-draw", "retrospective", "reconstructed", "after evening draw"
    )) else "claimed_predraw" if any(w in marker for w in (
        "pre-draw", "predraw", "before draw"
    )) else "unknown"
    baseline = data.get("baseline")
    if baseline is not None:
        if not isinstance(baseline, list) or len(baseline) != 10:
            raise ValueError("Baseline must contain exactly ten tickets")
        for ticket in baseline:
            validate_numbers(ticket)
        if len({tuple(sorted(t)) for t in baseline}) != 10:
            raise ValueError("Baseline tickets must be unique")
    return {"draw": draw, "cutoff": cutoff, "tickets": tickets,
            "baseline": baseline, "provenance": provenance}


def portfolio_geometry(tickets: list[list[int]]) -> dict[str, Any]:
    used = Counter(n for t in tickets for n in t)
    overlaps = [len(set(a) & set(b)) for a, b in combinations(tickets, 2)]
    max_overlap = max(overlaps)
    # 5+ neighborhoods are disjoint when any pair of tickets overlaps <= 3.
    p5 = len(tickets) * (1 + 6 * 37) / UNIVERSE if max_overlap <= 3 else None
    # 4+ neighborhoods are disjoint when pairwise overlaps are <= 1.
    p4 = len(tickets) * (comb(6, 4) * comb(37, 2) + 6 * 37 + 1) / UNIVERSE if max_overlap <= 1 else None
    return {"distinct_numbers": len(used), "max_pairwise_overlap": max_overlap,
            "numbers_used_twice": sum(v == 2 for v in used.values()),
            "tickets": len(tickets), "fair_p_5plus_if_disjoint": p5,
            "fair_p_4plus_if_disjoint": p4,
            "fair_p_exact6": len(tickets) / UNIVERSE,
            "fair_p_3plus": None, "fair_p_3plus_note":
            "Depends on portfolio geometry; requires exact enumeration. Do not assume v3 constant for arbitrary tickets."}


def ticket_audit(tickets: list[list[int]], winner: dict[str, Any]) -> dict[str, Any]:
    main = winner["main"]
    ws = set(main)
    bonus = winner["bonus"]
    lines = []
    for i, ticket in enumerate(tickets, 1):
        matched = sorted(ws.intersection(ticket))
        n = len(matched)
        prize = ("1等" if n == 6 else "2等" if n == 5 and bonus in ticket else
                 "3等" if n == 5 else "4等" if n == 4 else
                 "5等" if n == 3 else "なし")
        lines.append({"position": i, "ticket": ticket, "matched": matched,
                      "main_match_count": n, "bonus_present": bonus in ticket,
                      "prize_tier": prize})
    recalls: dict[str, Any] = {}
    for k in (1, 2, 3, 4, 5, 6):
        candidates = {tuple(c) for row in tickets for c in combinations(sorted(row), k)}
        hits = [list(c) for c in combinations(sorted(main), k) if c in candidates]
        recalls[str(k)] = {"covered": len(hits), "total": comb(6, k)}
        if k <= 3:
            recalls[str(k)]["examples"] = hits
    return {"tickets": lines, "maximum_match": max(line["main_match_count"] for line in lines),
            "distribution": {str(n): sum(x["main_match_count"] == n for x in lines)
                             for n in range(7)},
            "winner_subset_recall": recalls,
            "hypothetical_5th_prize_yen": 1000 * sum(x["prize_tier"] == "5等" for x in lines),
            "purchase_status": "UNCONFIRMED; do not calculate actual ledger"}


def audit(forecast: dict[str, Any], history: dict[int, dict[str, Any]]) -> dict[str, Any]:
    draw, cutoff = forecast["draw"], forecast["cutoff"]
    if cutoff not in history or max((n for n in history if n < draw), default=0) < cutoff:
        raise ValueError("Missing input history through declared forecast cutoff")
    result: dict[str, Any] = {"draw": draw, "training_cutoff": cutoff,
        "provenance": forecast["provenance"],
        "portfolio": portfolio_geometry(forecast["tickets"])}
    if draw not in history:
        result["status"] = "PENDING_RESULT"
        result["outcome"] = None
        result["evaluation"] = None
        return result
    result["status"] = "HISTORY_RESULT_AVAILABLE"
    result["outcome"] = history[draw]
    result["evaluation"] = ticket_audit(forecast["tickets"], history[draw])
    if forecast.get("baseline") is not None:
        baseline = ticket_audit(forecast["baseline"], history[draw])
        result["baseline_evaluation"] = baseline
        current = result["evaluation"]
        result["paired_differences"] = {
            "maximum_match": current["maximum_match"] - baseline["maximum_match"],
            **{f"at_least_{k}": int(current["maximum_match"] >= k)
               - int(baseline["maximum_match"] >= k) for k in (3, 4, 5, 6)},
            **{f"correct_subsets_{k}": current["winner_subset_recall"][str(k)]["covered"]
               - baseline["winner_subset_recall"][str(k)]["covered"] for k in (2, 3, 4)}
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", required=True, type=Path)
    parser.add_argument("--history-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, help="New audit file; existing files are never overwritten")
    args = parser.parse_args()
    result = audit(read_forecast(args.forecast), load_history(args.history_dir))
    data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            out.write(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
