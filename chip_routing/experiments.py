"""실험 1~3 실행 → results/ 에 원자료 CSV, 요약 CSV, 그래프 PNG 저장.

    python experiments.py            # 실험 1, 2, 3 전부 (수 분 걸림)
    python experiments.py --quick    # 반복 수를 줄인 빠른 확인용
    python experiments.py --exp 2    # 실험 2만

실험 1: 격자 크기 변화      → 탐색 칸 수, 실행 시간 (장애물 20% 고정)
실험 2: 장애물 비율 변화    → 탐색 칸 수, 실행 시간, 경로 존재율 (100x100 고정)
실험 3: 다중 넷 배선 순서   → 전체 성공률, 넷 성공률, 총 배선 길이
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import statistics as st
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithms import ALGORITHMS
from grid import is_connected, make_grid, random_nets, random_pin_pair
from multinet import best_of_random_orders, order_nets, route_all
from plotstyle import COLORS, MARKERS, TEXT2, apply_style

OUT = "results"
ALG_NAMES = list(ALGORITHMS)


def timed(fn, grid, s, t, reps: int):
    """같은 탐색을 reps 번 돌려 가장 짧은 시간(ms)을 쓴다 (다른 프로그램 영향 줄이기)."""
    best = float("inf")
    res = None
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn(grid, s, t)
        best = min(best, time.perf_counter() - t0)
    return res, best * 1000


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows, key, metrics, group_extra=("algorithm",)):
    """key(+algorithm) 별 평균·표준편차 요약."""
    groups = {}
    for r in rows:
        g = tuple(r[k] for k in (key, *group_extra))
        groups.setdefault(g, []).append(r)
    out = []
    for g, rs in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1:]))):
        row = {key: g[0]}
        for i, k in enumerate(group_extra):
            row[k] = g[i + 1]
        row["n"] = len(rs)
        for m in metrics:
            vals = [float(r[m]) for r in rs if r[m] not in ("", None)]
            row[f"{m}_mean"] = round(st.mean(vals), 4) if vals else ""
            row[f"{m}_sd"] = round(st.stdev(vals), 4) if len(vals) > 1 else ""
        out.append(row)
    return out


def line_plot(summary, x, y, series_key, series_order, xlabel, ylabel, title, fname,
              logx=False, logy=False, labels=None, yerr=True):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name in series_order:
        pts = [r for r in summary if r[series_key] == name and r[f"{y}_mean"] != ""]
        if not pts:
            continue
        xs = [float(r[x]) for r in pts]
        ys = [float(r[f"{y}_mean"]) for r in pts]
        lab = (labels or {}).get(name, name)
        ax.plot(xs, ys, marker=MARKERS.get(name, "o"), color=COLORS.get(name), label=lab)
        if yerr and pts[0].get(f"{y}_sd", "") != "":
            sd = [float(r[f"{y}_sd"] or 0) for r in pts]
            ax.fill_between(xs, [a - b for a, b in zip(ys, sd)], [a + b for a, b in zip(ys, sd)],
                            color=COLORS.get(name), alpha=0.12, linewidth=0)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=12)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 실험 1: 격자 크기
# ---------------------------------------------------------------------------
def exp1(sizes, ratio, trials, reps, seed=1):
    rows = []
    mismatch = 0
    for n in sizes:
        k = 0
        trial_seed = seed * 100000 + n * 1000
        while k < trials:
            trial_seed += 1
            g = make_grid(n, n, ratio, seed=trial_seed)
            rng = random.Random(trial_seed)
            s, t = random_pin_pair(g, rng, min_dist=n // 2)
            if not is_connected(g, s, t):
                continue                  # 실험 1은 경로가 있는 경우만 비교
            lengths = set()
            for name, fn in ALGORITHMS.items():
                res, ms = timed(fn, g, s, t, reps)
                lengths.add(res.length)
                rows.append({"size": n, "trial": k, "algorithm": name,
                             "manhattan": abs(s[0] - t[0]) + abs(s[1] - t[1]),
                             "path_length": res.length, "expanded": res.expanded,
                             "expanded_ratio": res.expanded / (n * n), "time_ms": ms})
            mismatch += len(lengths) != 1
            k += 1
        print(f"  [실험1] {n}x{n} 완료")
    write_csv(os.path.join(OUT, "exp1_raw.csv"), rows)
    summ = summarize(rows, "size", ["expanded", "expanded_ratio", "time_ms", "path_length"])
    write_csv(os.path.join(OUT, "exp1_summary.csv"), summ)
    line_plot(summ, "size", "expanded", "algorithm", ALG_NAMES, "격자 한 변 칸 수 N (N×N)",
              "탐색한 칸 수", "격자 크기별 탐색한 칸 수 (장애물 20%)", "exp1_expanded.png",
              logx=True, logy=True)
    line_plot(summ, "size", "time_ms", "algorithm", ALG_NAMES, "격자 한 변 칸 수 N (N×N)",
              "실행 시간 (ms)", "격자 크기별 실행 시간 (장애물 20%)", "exp1_time.png",
              logx=True, logy=True)
    print(f"  [실험1] 세 알고리즘 경로 길이 불일치: {mismatch}건 (0이어야 정상)")
    return summ


# ---------------------------------------------------------------------------
# 실험 2: 장애물 비율
# ---------------------------------------------------------------------------
def exp2(size, ratios, trials, reps, seed=2):
    rows = []
    for p in ratios:
        for k in range(trials):
            trial_seed = seed * 100000 + int(p * 1000) * 100 + k
            g = make_grid(size, size, p, seed=trial_seed)
            rng = random.Random(trial_seed)
            s, t = random_pin_pair(g, rng, min_dist=size // 2)
            for name, fn in ALGORITHMS.items():
                res, ms = timed(fn, g, s, t, reps)
                rows.append({"ratio": p, "trial": k, "algorithm": name,
                             "found": int(res.found),
                             "path_length": res.length if res.found else "",
                             "detour": (res.length - abs(s[0] - t[0]) - abs(s[1] - t[1]))
                             if res.found else "",
                             "expanded": res.expanded, "time_ms": ms})
        print(f"  [실험2] 장애물 {p:.2f} 완료")
    write_csv(os.path.join(OUT, "exp2_raw.csv"), rows)
    summ = summarize(rows, "ratio", ["found", "expanded", "time_ms", "path_length", "detour"])
    # 경로가 있는 경우만 따로 요약 (경로 없음이면 셋 다 연결된 영역 전체를 뒤지므로 섞이면 해석이 흐려짐)
    summ_found = summarize([r for r in rows if r["found"] == 1], "ratio",
                           ["expanded", "time_ms"])
    write_csv(os.path.join(OUT, "exp2_summary.csv"), summ)
    write_csv(os.path.join(OUT, "exp2_summary_found_only.csv"), summ_found)

    line_plot(summ_found, "ratio", "expanded", "algorithm", ALG_NAMES, "장애물 비율",
              "탐색한 칸 수 (경로 있는 경우)", f"장애물 비율별 탐색한 칸 수 ({size}×{size})",
              "exp2_expanded.png")
    line_plot(summ_found, "ratio", "time_ms", "algorithm", ALG_NAMES, "장애물 비율",
              "실행 시간 (ms, 경로 있는 경우)", f"장애물 비율별 실행 시간 ({size}×{size})",
              "exp2_time.png")
    # 경로 존재율은 알고리즘과 무관 → 한 줄만
    bfs = [r for r in summ if r["algorithm"] == "BFS (Lee)"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot([r["ratio"] for r in bfs], [r["found_mean"] * 100 for r in bfs],
            marker="o", color=COLORS["BFS (Lee)"])
    ax.set_ylim(-3, 103)
    ax.set_xlabel("장애물 비율")
    ax.set_ylabel("경로가 존재한 비율 (%)")
    ax.set_title(f"장애물 비율별 배선 가능 비율 ({size}×{size}, 시행 {trials}회)",
                 loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp2_found_rate.png"), dpi=150)
    plt.close(fig)
    return summ


# ---------------------------------------------------------------------------
# 실험 3: 다중 넷 배선 순서
# ---------------------------------------------------------------------------
POLICY_LABELS = {"given": "주어진 순서", "short_first": "짧은 넷 먼저",
                 "long_first": "긴 넷 먼저", "best_random": "무작위 순서 중 최고"}


def exp3(size, ratio, net_counts, trials, random_orders, max_dist=10, seed=3):
    rows = []
    for m in net_counts:
        for k in range(trials):
            trial_seed = seed * 100000 + m * 1000 + k
            g = make_grid(size, size, ratio, seed=trial_seed)
            rng = random.Random(trial_seed)
            nets = random_nets(g, m, rng, max_dist=max_dist)
            results = {p: route_all(g, nets, order_nets(nets, p))
                       for p in ("given", "short_first", "long_first")}
            results["best_random"] = best_of_random_orders(g, nets, random_orders,
                                                           random.Random(trial_seed))
            for p, r in results.items():
                rows.append({"n_nets": m, "trial": k, "policy": p,
                             "all_ok": int(r["all_ok"]),
                             "net_success": r["n_ok"] / m,
                             "wirelength": r["wirelength"],
                             "wirelength_per_net": r["wirelength"] / max(r["n_ok"], 1),
                             "expanded": r["expanded"]})
        print(f"  [실험3] 넷 {m}개 완료")
    write_csv(os.path.join(OUT, "exp3_raw.csv"), rows)
    summ = summarize(rows, "n_nets", ["all_ok", "net_success", "wirelength_per_net", "expanded"],
                     group_extra=("policy",))
    write_csv(os.path.join(OUT, "exp3_summary.csv"), summ)
    pols = ["given", "short_first", "long_first", "best_random"]
    for r in summ:                         # % 단위로
        for m in ("all_ok", "net_success"):
            r[f"{m}_pct_mean"] = r[f"{m}_mean"] * 100
            r[f"{m}_pct_sd"] = ""
    line_plot(summ, "n_nets", "all_ok_pct", "policy", pols, "넷 개수",
              "모든 넷 배선 성공 비율 (%)",
              f"배선 순서별 전체 성공률 ({size}×{size}, 장애물 {int(ratio*100)}%)",
              "exp3_all_ok.png", labels=POLICY_LABELS, yerr=False)
    line_plot(summ, "n_nets", "net_success_pct", "policy", pols, "넷 개수",
              "배선에 성공한 넷 비율 (%)",
              f"배선 순서별 넷 성공률 ({size}×{size}, 장애물 {int(ratio*100)}%)",
              "exp3_net_success.png", labels=POLICY_LABELS, yerr=False)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--quick", action="store_true", help="반복 수를 줄여 빠르게 확인")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    apply_style()
    q = args.quick

    if 1 in args.exp:
        print("실험 1: 격자 크기")
        exp1(sizes=[25, 50, 100, 200] if q else [25, 50, 100, 200, 400],
             ratio=0.2, trials=5 if q else 30, reps=1 if q else 3)
    if 2 in args.exp:
        print("실험 2: 장애물 비율")
        exp2(size=100, ratios=[0.0, 0.1, 0.2, 0.3, 0.4] if q else
             [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45],
             trials=10 if q else 50, reps=1 if q else 3)
    if 3 in args.exp:
        print("실험 3: 다중 넷 배선 순서")
        exp3(size=30, ratio=0.10, net_counts=[5, 10, 15, 20] if q else [5, 10, 15, 20, 25, 30],
             trials=10 if q else 100, random_orders=10 if q else 20, max_dist=10)
    print(f"완료 → {OUT}/ 폴더의 CSV·PNG 확인")


if __name__ == "__main__":
    main()
