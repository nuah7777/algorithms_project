"""시각화: BFS 파면 애니메이션, 알고리즘별 탐색 영역 비교, 다중 넷 배선 결과.

사용 예)
    python visualize.py                 # 기본 예제로 그림/GIF 모두 생성 (results/ 폴더)
    python visualize.py --size 30 --ratio 0.25 --seed 3
"""
from __future__ import annotations

import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.colors import ListedColormap

from algorithms import ALGORITHMS, lee_bfs
from grid import is_connected, make_grid, random_pin_pair, random_nets
from multinet import order_nets, route_all
from plotstyle import COLORS, TEXT, TEXT2, apply_style

OUT = "results"

# 바탕 색: 빈 칸, 장애물
BASE_CMAP = ListedColormap(["#ffffff", "#3d3d3d"])
WAVE_CMAP = plt.get_cmap("Blues")
PIN_S, PIN_T = "#00b894", "#ec4647"
PATH_COLOR = "#f47230"
NET_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
              "#008a17", "#6a4ce2", "#ec4647"]


def _draw_base(ax, grid):
    ax.imshow(grid, cmap=BASE_CMAP, vmin=0, vmax=1, interpolation="nearest")
    h, w = grid.shape
    if max(h, w) <= 50:                   # 작은 격자만 칸 경계선을 그린다
        ax.set_xticks(np.arange(-.5, w, 1), minor=True)
        ax.set_yticks(np.arange(-.5, h, 1), minor=True)
        ax.grid(which="minor", color="#e6e6e6", linewidth=0.4)
    ax.set_xticks([]); ax.set_yticks([])
    ax.tick_params(which="both", length=0)


def _draw_pins(ax, s, t, size=60):
    ax.scatter([s[1]], [s[0]], s=size, c=PIN_S, marker="s", edgecolors="white",
               linewidths=1.5, zorder=5, label="S (출발 핀)")
    ax.scatter([t[1]], [t[0]], s=size, c=PIN_T, marker="s", edgecolors="white",
               linewidths=1.5, zorder=5, label="T (도착 핀)")


def _draw_path(ax, path, color=PATH_COLOR, lw=2.5):
    ys = [p[0] for p in path]; xs = [p[1] for p in path]
    ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", zorder=4)


# ---------------------------------------------------------------------------
# 1) BFS 파면이 물결처럼 퍼지는 애니메이션
# ---------------------------------------------------------------------------
def bfs_wave_animation(grid, s, t, filename="bfs_wave.gif", fps=12, max_frames=120):
    res = lee_bfs(grid, s, t, record=True)
    dist = res.dist_map
    # 실제로 꺼내 본(expanded) 칸만 파면으로 칠한다
    expanded_mask = np.zeros_like(grid, dtype=bool)
    for c in res.order:
        expanded_mask[c] = True
    max_d = int(dist[expanded_mask].max())

    # 파면 단계(거리 d) 하나당 한 프레임. 너무 많으면 몇 단계씩 묶는다.
    step = max(1, int(np.ceil((max_d + 1) / max_frames)))
    levels = list(range(0, max_d + 1, step)) + [max_d]
    n_path_frames = 15 if res.found else 0
    hold = 10

    fig, ax = plt.subplots(figsize=(6, 6.4))
    _draw_base(ax, grid)
    wave = np.ma.masked_all(grid.shape)
    im = ax.imshow(wave, cmap=WAVE_CMAP, vmin=-max_d * 0.25, vmax=max_d,
                   interpolation="nearest", alpha=0.9)
    _draw_pins(ax, s, t, size=max(20, 3000 / max(grid.shape)))
    title = ax.set_title("", color=TEXT, fontsize=12, loc="left")
    path_line, = ax.plot([], [], color=PATH_COLOR, linewidth=2.5, zorder=4)
    # 파면 번호 숫자 (작은 격자에서만)
    show_numbers = max(grid.shape) <= 20
    texts = []

    def update(i):
        if i < len(levels):
            d = levels[i]
            m = expanded_mask & (dist <= d)
            im.set_data(np.ma.masked_where(~m, dist))
            title.set_text(f"Lee(BFS) 파면 확장: 거리 {d} 까지 ({int(m.sum())}칸 탐색)")
            if show_numbers:
                for tx in texts:
                    tx.remove()
                texts.clear()
                for (y, x) in zip(*np.where(m)):
                    col = "white" if dist[y, x] > 0.55 * max_d else TEXT
                    texts.append(ax.text(x, y, str(dist[y, x]), ha="center", va="center",
                                         fontsize=7, color=col, zorder=3))
        else:
            k = i - len(levels)
            if res.found:
                n = int(len(res.path) * min(1.0, (k + 1) / n_path_frames))
                p = res.path[::-1][:max(n, 1)]          # T에서 S로 역추적하는 모습
                path_line.set_data([c[1] for c in p], [c[0] for c in p])
                title.set_text(f"역추적: 최단 배선 길이 {res.length}")
            else:
                title.set_text("경로 없음: 파면이 T에 닿지 못함")
        return im, path_line, title

    frames = len(levels) + n_path_frames + hold
    ani = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    path = os.path.join(OUT, filename)
    ani.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 2) 같은 문제에서 세 알고리즘이 탐색한 칸 비교 (정지 그림)
# ---------------------------------------------------------------------------
def compare_explored(grid, s, t, filename="explored_compare.png"):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    for ax, (name, fn) in zip(axes, ALGORITHMS.items()):
        res = fn(grid, s, t, record=True)
        _draw_base(ax, grid)
        m = np.zeros(grid.shape, dtype=bool)
        for c in res.order:
            m[c] = True
        overlay = np.ma.masked_where(~m, np.ones(grid.shape))
        ax.imshow(overlay, cmap=ListedColormap(["#a9cdf5"]), interpolation="nearest")
        if res.found:
            _draw_path(ax, res.path)
        _draw_pins(ax, s, t, size=max(20, 3000 / max(grid.shape)))
        length = res.length if res.found else "-"
        ax.set_title(f"{name}\n탐색 {res.expanded}칸 · 배선 길이 {length}",
                     color=TEXT, fontsize=11, loc="left")
    fig.suptitle("같은 핀 쌍에서 알고리즘별 탐색 영역 (파란 칸 = 탐색한 칸, 주황 선 = 최종 배선)",
                 color=TEXT2, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(OUT, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 3) 다중 넷 배선: 순서 정책별 결과 비교
# ---------------------------------------------------------------------------
def draw_multinet(grid, nets, policies=("given", "short_first", "long_first"),
                  filename="multinet_compare.png"):
    labels = {"given": "주어진 순서", "short_first": "짧은 넷 먼저",
              "long_first": "긴 넷 먼저", "random": "무작위"}
    fig, axes = plt.subplots(1, len(policies), figsize=(4.4 * len(policies), 4.9))
    for ax, pol in zip(np.atleast_1d(axes), policies):
        order = order_nets(nets, pol, random.Random(0))
        r = route_all(grid, nets, order)
        _draw_base(ax, grid)
        for i, (s, t) in enumerate(nets):
            col = NET_COLORS[i % len(NET_COLORS)]
            path = r["routed"][i]
            if path:
                _draw_path(ax, path, color=col, lw=2.2)
                mk = "s"
            else:
                ax.plot([s[1], t[1]], [s[0], t[0]], color=col, lw=1, ls=":", zorder=3)
                mk = "X"
            ax.scatter([s[1], t[1]], [s[0], t[0]], c=col, marker=mk, s=45,
                       edgecolors="white", linewidths=1, zorder=5)
            ax.text(s[1], s[0] - 0.9, str(i), color=TEXT, fontsize=7, ha="center")
        ax.set_title(f"{labels[pol]}: {r['n_ok']}/{r['n_nets']} 성공, 길이 {r['wirelength']}",
                     color=TEXT, fontsize=11, loc="left")
    fig.suptitle("배선 순서에 따른 다중 넷 배선 결과 (점선·X = 실패한 넷, 숫자 = 넷 번호)",
                 color=TEXT2, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(OUT, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def find_interesting_multinet(size=20, ratio=0.10, n_nets=8, max_dist=10, tries=500):
    """정책마다 성공 수가 다른 예제를 찾는다 (순서 효과가 눈에 보이도록)."""
    for seed in range(tries):
        g = make_grid(size, size, ratio, seed=seed)
        nets = random_nets(g, n_nets, random.Random(seed), max_dist=max_dist)
        oks = [route_all(g, nets, order_nets(nets, p))["n_ok"]
               for p in ("given", "short_first", "long_first")]
        if len(set(oks)) == 3 or (max(oks) == n_nets and min(oks) <= n_nets - 2):
            return g, nets, seed
    return g, nets, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=40)
    ap.add_argument("--ratio", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    apply_style()

    # 경로가 존재하고 적당히 먼 핀 쌍을 고른다
    seed = args.seed
    while True:
        g = make_grid(args.size, args.size, args.ratio, seed=seed)
        rng = random.Random(seed)
        s, t = random_pin_pair(g, rng, min_dist=args.size)
        if is_connected(g, s, t):
            break
        seed += 1
    print("BFS 파면 GIF :", bfs_wave_animation(g, s, t))
    print("탐색 영역 비교:", compare_explored(g, s, t))

    # 작은 격자에서는 파면 번호까지 보이는 GIF
    gs = make_grid(15, 15, 0.2, seed=1)
    s2, t2 = (0, 0), (14, 14)
    gs[s2] = gs[t2] = 0
    if is_connected(gs, s2, t2):
        print("작은 격자 GIF:", bfs_wave_animation(gs, s2, t2, "bfs_wave_small.gif", fps=4))

    gm, nets, mseed = find_interesting_multinet()
    print(f"다중 넷 비교 (seed={mseed}):", draw_multinet(gm, nets))


if __name__ == "__main__":
    main()
