"""Flakiness analysis, pass thresholds, and run-vs-run diffs."""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import store

THRESHOLDS_PATH = Path(__file__).resolve().parent.parent / "thresholds.json"


# --------------------------------------------------------------------------- flakiness

def classify(pass_rate: float) -> str:
    if pass_rate == 1.0:
        return "stable-pass"
    if pass_rate == 0.0:
        return "stable-fail"
    return "flaky"


def compute_thresholds(stats: dict[str, dict]) -> dict[str, dict]:
    """Per-case pass threshold from a repeated run.

    stable-pass -> 1.0 (every repeat must pass)
    flaky       -> observed rate minus one repeat's worth of slack, so a single
                   unlucky run doesn't fail CI but a real drop does
    stable-fail -> 0.0 and marked known_fail (reported, doesn't block)
    """
    out = {}
    for case_id, s in sorted(stats.items()):
        kind = classify(s["pass_rate"])
        if kind == "stable-pass":
            thr = 1.0
        elif kind == "stable-fail":
            thr = 0.0
        else:
            thr = max(0.0, math.floor((s["pass_rate"] - 1 / s["n"]) * 100) / 100)
        out[case_id] = {"threshold": thr, "observed": round(s["pass_rate"], 2), "repeats": s["n"],
                        "status": kind}
    return out


def load_thresholds(path: str | Path = THRESHOLDS_PATH) -> dict[str, dict]:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def write_thresholds(thresholds: dict, run_id: int, path: str | Path = THRESHOLDS_PATH) -> None:
    Path(path).write_text(json.dumps(
        {"_source_run": run_id, **thresholds}, indent=2, sort_keys=False) + "\n")


def flaky_report(conn, run_id: int) -> tuple[str, dict]:
    stats = store.case_stats(conn, run_id)
    thresholds = compute_thresholds(stats)
    lines = []
    groups = {"flaky": [], "stable-fail": [], "stable-pass": []}
    for cid, t in thresholds.items():
        groups[t["status"]].append(cid)
    lines.append(f"Run {run_id}: {len(stats)} cases, "
                 f"{len(groups['stable-pass'])} stable-pass, {len(groups['flaky'])} flaky, "
                 f"{len(groups['stable-fail'])} stable-fail")
    for kind in ("flaky", "stable-fail"):
        if not groups[kind]:
            continue
        lines.append(f"\n{kind.upper()}:")
        for cid in groups[kind]:
            s, t = stats[cid], thresholds[cid]
            seqs = sorted(set(s["sequences"]), key=s["sequences"].count, reverse=True)
            lines.append(f"  {cid:<12} {s['passes']}/{s['n']} passed  threshold={t['threshold']:.2f}")
            for seq in seqs:
                lines.append(f"      {s['sequences'].count(seq)}x  {seq}")
            for reason in sorted(set(s["reasons"]))[:3]:
                lines.append(f"      why: {reason[:150]}")
    return "\n".join(lines), thresholds


# --------------------------------------------------------------------------- diff

def _run_desc(row) -> str:
    return (f"run {row['id']} [{row['label'] or '-'}] {row['model']} effort={row['effort']} "
            f"prompt={Path(row['prompt_path']).name}@{row['prompt_hash']} x{row['repeats']}")


def diff_runs(conn, base_id: int, head_id: int, *, flaky_ids: set[str] | None = None,
              noise: float = 0.0) -> tuple[str, dict]:
    """Compare two runs case by case. A case counts as changed when its pass rate
    moved by more than `noise`; if pass rates tie, mean score breaks it."""
    base, head = store.case_stats(conn, base_id), store.case_stats(conn, head_id)
    flaky_ids = flaky_ids or set()
    better, worse, same = [], [], []
    for cid in sorted(set(base) & set(head)):
        b, h = base[cid], head[cid]
        d_rate = h["pass_rate"] - b["pass_rate"]
        d_score = h["mean_score"] - b["mean_score"]
        row = (cid, b, h, d_rate, d_score)
        if d_rate > noise or (d_rate == 0 and d_score > 0.05):
            better.append(row)
        elif d_rate < -noise or (d_rate == 0 and d_score < -0.05):
            worse.append(row)
        else:
            same.append(row)

    def agg(stats):
        n = sum(s["n"] for s in stats.values()) or 1
        return (sum(s["passes"] for s in stats.values()) / n,
                sum(s["score_sum"] for s in stats.values()) / n)

    common = set(base) & set(head)
    b_rate, b_score = agg({k: base[k] for k in common})
    h_rate, h_score = agg({k: head[k] for k in common})
    lines = [
        f"BASE  {_run_desc(store.get_run(conn, base_id))}",
        f"HEAD  {_run_desc(store.get_run(conn, head_id))}",
        "",
        f"pass rate  {b_rate:6.1%} -> {h_rate:6.1%}  ({h_rate - b_rate:+.1%})",
        f"mean score {b_score:6.3f} -> {h_score:6.3f}  ({h_score - b_score:+.3f})",
        f"{len(better)} better, {len(worse)} worse, {len(same)} unchanged"
        + (f"; only in base: {sorted(set(base) - set(head))}" if set(base) - set(head) else "")
        + (f"; only in head: {sorted(set(head) - set(base))}" if set(head) - set(base) else ""),
    ]

    def section(title, rows):
        if not rows:
            return
        lines.append(f"\n{title}")
        for cid, b, h, d_rate, d_score in rows:
            tag = "  (flaky)" if cid in flaky_ids else ""
            lines.append(f"  {cid:<12} {b['passes']}/{b['n']} -> {h['passes']}/{h['n']}   "
                         f"score {b['mean_score']:.2f} -> {h['mean_score']:.2f}{tag}")
            if title.startswith("WORSE"):
                base_seq = max(set(b["sequences"]), key=b["sequences"].count)
                head_seq = max(set(h["sequences"]), key=h["sequences"].count)
                if base_seq != head_seq:
                    lines.append(f"      tools: {base_seq}  =>  {head_seq}")
                for reason in sorted(set(h["reasons"]))[:2]:
                    lines.append(f"      why: {reason[:150]}")

    section("WORSE (regressions)", sorted(worse, key=lambda r: (r[3], r[4])))
    section("BETTER (improvements)", sorted(better, key=lambda r: (-r[3], -r[4])))

    by_cat: dict[str, list] = {}
    for cid in common:
        by_cat.setdefault(head[cid]["category"], []).append(cid)
    lines.append("\nBy category (pass rate):")
    for cat, ids in sorted(by_cat.items()):
        br = sum(base[i]["passes"] for i in ids) / sum(base[i]["n"] for i in ids)
        hr = sum(head[i]["passes"] for i in ids) / sum(head[i]["n"] for i in ids)
        lines.append(f"  {cat:<20} {br:6.1%} -> {hr:6.1%}  ({hr - br:+.1%})")

    summary = {"better": [r[0] for r in better], "worse": [r[0] for r in worse],
               "pass_rate": (b_rate, h_rate), "mean_score": (b_score, h_score)}
    return "\n".join(lines), summary
