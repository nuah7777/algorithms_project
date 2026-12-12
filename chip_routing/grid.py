"""격자(칩 영역)와 핀 쌍(넷) 생성.

격자 표현: numpy 2차원 배열 grid[y, x]
    0 = 빈 칸(배선 가능), 1 = 장애물(배선 불가)
좌표는 항상 (y, x) = (행, 열) 순서로 쓴다.
"""
from __future__ import annotations

import random
from collections import deque

import numpy as np

FREE, BLOCKED = 0, 1


def make_grid(height: int, width: int, obstacle_ratio: float,
              seed: int | None = None, mode: str = "random") -> np.ndarray:
    """장애물 비율 obstacle_ratio 인 격자를 만든다.

    mode="random": 칸 하나하나를 독립적으로 장애물로 만든다 (정확히 비율만큼).
    mode="blocks": 직사각형 블록(매크로 셀처럼)을 비율에 도달할 때까지 놓는다.
    """
    rng = np.random.default_rng(seed)
    grid = np.zeros((height, width), dtype=np.uint8)
    n_target = int(round(height * width * obstacle_ratio))
    if n_target == 0:
        return grid

    if mode == "random":
        idx = rng.choice(height * width, size=n_target, replace=False)
        grid.flat[idx] = BLOCKED
    elif mode == "blocks":
        while grid.sum() < n_target:
            bh = int(rng.integers(2, max(3, height // 8)))
            bw = int(rng.integers(2, max(3, width // 8)))
            y = int(rng.integers(0, height - bh + 1))
            x = int(rng.integers(0, width - bw + 1))
            grid[y:y + bh, x:x + bw] = BLOCKED
    else:
        raise ValueError(f"unknown mode: {mode}")
    return grid


def random_free_cells(grid: np.ndarray, k: int, rng: random.Random,
                      exclude: set | None = None) -> list[tuple[int, int]]:
    """빈 칸 k 개를 겹치지 않게 무작위로 고른다."""
    exclude = exclude or set()
    free = [tuple(map(int, c)) for c in np.argwhere(grid == FREE)]
    free = [c for c in free if c not in exclude]
    if len(free) < k:
        raise ValueError("빈 칸이 부족합니다")
    return rng.sample(free, k)


def random_pin_pair(grid: np.ndarray, rng: random.Random,
                    min_dist: int = 0) -> tuple[tuple[int, int], tuple[int, int]]:
    """맨해튼 거리가 min_dist 이상인 (S, T) 핀 쌍 하나."""
    for _ in range(1000):
        s, t = random_free_cells(grid, 2, rng)
        if abs(s[0] - t[0]) + abs(s[1] - t[1]) >= min_dist:
            return s, t
    return s, t


def random_nets(grid: np.ndarray, n_nets: int, rng: random.Random,
                min_dist: int = 2, max_dist: int | None = None
                ) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """서로 핀이 겹치지 않는 넷 n_nets 개.

    max_dist 를 주면 두 핀의 맨해튼 거리가 max_dist 이하인 '지역 넷'만 만든다
    (실제 칩에서도 대부분의 넷은 가까운 셀끼리 연결된다).
    """
    h, w = grid.shape
    free = [tuple(map(int, c)) for c in np.argwhere(grid == 0)]
    used: set = set()
    nets = []
    for _ in range(n_nets):
        for _ in range(10000):
            s = rng.choice(free)
            if s in used:
                continue
            if max_dist is None:
                t = rng.choice(free)
            else:
                dy = rng.randint(-max_dist, max_dist)
                rem = max_dist - abs(dy)
                dx = rng.randint(-rem, rem)
                t = (s[0] + dy, s[1] + dx)
                if not (0 <= t[0] < h and 0 <= t[1] < w) or grid[t] != 0:
                    continue
            d = abs(s[0] - t[0]) + abs(s[1] - t[1])
            if t in used or t == s or d < min_dist:
                continue
            used.update((s, t))
            nets.append((s, t))
            break
        else:
            raise ValueError("넷을 만들 빈 칸이 부족합니다")
    return nets


def is_connected(grid: np.ndarray, s, t) -> bool:
    """S와 T 사이에 경로가 존재하는지 (정답 확인용 간단 BFS)."""
    h, w = grid.shape
    seen = np.zeros_like(grid, dtype=bool)
    q = deque([s])
    seen[s] = True
    while q:
        y, x = q.popleft()
        if (y, x) == t:
            return True
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and grid[ny, nx] == FREE:
                seen[ny, nx] = True
                q.append((ny, nx))
    return False
