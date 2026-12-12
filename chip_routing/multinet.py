"""여러 넷(핀 쌍)을 순서대로 배선한다.

앞에서 깐 배선은 격자에 장애물로 박혀서 뒤의 넷을 막는다.
배선 순서를 정하는 정책(policy)에 따라 성공률이 달라지는지 본다.
"""
from __future__ import annotations

import random

import numpy as np

from algorithms import lee_bfs


def manhattan(net) -> int:
    (sy, sx), (ty, tx) = net
    return abs(sy - ty) + abs(sx - tx)


def order_nets(nets: list, policy: str, rng: random.Random | None = None) -> list:
    """배선 순서 정책.

    given       : 주어진(무작위로 생성된) 순서 그대로
    short_first : 핀 사이 맨해튼 거리가 짧은 넷부터
    long_first  : 핀 사이 맨해튼 거리가 긴 넷부터
    random      : 매번 무작위로 섞기
    """
    idx = list(range(len(nets)))
    if policy == "given":
        pass
    elif policy == "short_first":
        idx.sort(key=lambda i: manhattan(nets[i]))
    elif policy == "long_first":
        idx.sort(key=lambda i: -manhattan(nets[i]))
    elif policy == "random":
        (rng or random).shuffle(idx)
    else:
        raise ValueError(policy)
    return idx


def route_all(grid: np.ndarray, nets: list, order: list, router=lee_bfs) -> dict:
    """order 순서대로 넷을 하나씩 배선한다.

    반환: routed(넷 번호 -> 경로 또는 None), 성공 수, 총 배선 길이, 탐색 칸 수 합.
    """
    work = grid.copy()
    pins = {p for net in nets for p in net}
    for p in pins:                         # 모든 핀은 남의 배선이 못 지나가게 막아 둔다
        work[p] = 1
    routed = {}
    n_ok, wirelength, expanded = 0, 0, 0
    for i in order:
        s, t = nets[i]
        work[s] = 0                        # 지금 배선하는 넷의 핀만 잠시 연다
        work[t] = 0
        res = router(work, s, t)
        expanded += res.expanded
        if res.found:
            routed[i] = res.path
            n_ok += 1
            wirelength += res.length
            for c in res.path:             # 깐 배선은 이후 넷의 장애물
                work[c] = 1
        else:
            routed[i] = None
            work[s] = 1
            work[t] = 1
    return {
        "routed": routed,
        "n_ok": n_ok,
        "n_nets": len(nets),
        "all_ok": n_ok == len(nets),
        "wirelength": wirelength,
        "expanded": expanded,
    }


def best_of_random_orders(grid, nets, trials: int, rng: random.Random) -> dict:
    """무작위 순서를 trials 번 시도해 가장 많이 성공한 결과 (순서 효과의 상한 참고용)."""
    best = None
    for _ in range(trials):
        r = route_all(grid, nets, order_nets(nets, "random", rng))
        if best is None or (r["n_ok"], -r["wirelength"]) > (best["n_ok"], -best["wirelength"]):
            best = r
        if best["all_ok"]:
            break
    return best
