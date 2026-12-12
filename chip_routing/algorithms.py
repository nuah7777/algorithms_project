"""미로 라우팅 탐색 알고리즘: Lee(BFS), 다익스트라, A*.

세 함수 모두 같은 형식의 결과(SearchResult)를 돌려준다.
- path      : S부터 T까지 칸 좌표 리스트 (경로가 없으면 None)
- expanded  : 탐색한(큐/힙에서 꺼내 이웃을 살펴본) 칸 수  ← 실험의 핵심 지표
- order     : 칸을 꺼낸 순서 (시각화용, record=True 일 때만)
- dist_map  : 각 칸의 출발점 거리 (BFS 파면 그림용, 미방문은 -1)

공정한 비교를 위해 세 알고리즘 모두 "T를 큐/힙에서 꺼내는 순간" 종료한다.
"""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field
from itertools import count

import numpy as np

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # 상, 하, 좌, 우 (4방향)


@dataclass
class SearchResult:
    path: list | None
    expanded: int
    order: list = field(default_factory=list)
    dist_map: np.ndarray | None = None

    @property
    def found(self) -> bool:
        return self.path is not None

    @property
    def length(self) -> int | None:
        """배선 길이 = 지나간 칸 사이 선분 수 (칸 수 - 1)."""
        return None if self.path is None else len(self.path) - 1


def _backtrace(parent: dict, t) -> list:
    path = [t]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def lee_bfs(grid: np.ndarray, s, t, record: bool = False) -> SearchResult:
    """Lee 알고리즘: 큐(FIFO)로 파면을 한 겹씩 넓힌다."""
    h, w = grid.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    parent = {s: None}
    dist[s] = 0
    q = deque([s])
    expanded = 0
    order = []
    while q:
        cur = q.popleft()
        expanded += 1
        if record:
            order.append(cur)
        if cur == t:
            return SearchResult(_backtrace(parent, t), expanded, order, dist)
        y, x = cur
        d = dist[y, x] + 1
        for dy, dx in DIRS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] == 0 and dist[ny, nx] < 0:
                dist[ny, nx] = d          # 파면 번호 기록 (방문 표시 겸)
                parent[(ny, nx)] = cur
                q.append((ny, nx))
    return SearchResult(None, expanded, order, dist)


def dijkstra(grid: np.ndarray, s, t, record: bool = False,
             cost: np.ndarray | None = None) -> SearchResult:
    """다익스트라: g(출발점부터 비용)가 가장 작은 칸부터 꺼낸다.

    cost 가 주어지면 그 칸에 들어갈 때 드는 비용을 쓰고, 없으면 모든 칸 비용 1.
    """
    h, w = grid.shape
    INF = np.iinfo(np.int64).max
    g = np.full((h, w), INF, dtype=np.int64)
    closed = np.zeros((h, w), dtype=bool)
    parent = {s: None}
    g[s] = 0
    tie = count()
    heap = [(0, next(tie), s)]
    expanded = 0
    order = []
    while heap:
        gc, _, cur = heapq.heappop(heap)
        if closed[cur]:
            continue                      # 이미 더 짧은 거리로 처리된 낡은 항목
        closed[cur] = True
        expanded += 1
        if record:
            order.append(cur)
        if cur == t:
            return SearchResult(_backtrace(parent, t), expanded, order, _to_dist(g, INF))
        y, x = cur
        for dy, dx in DIRS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] == 0 and not closed[ny, nx]:
                ng = gc + (1 if cost is None else int(cost[ny, nx]))
                if ng < g[ny, nx]:
                    g[ny, nx] = ng
                    parent[(ny, nx)] = cur
                    heapq.heappush(heap, (ng, next(tie), (ny, nx)))
    return SearchResult(None, expanded, order, _to_dist(g, INF))


def astar(grid: np.ndarray, s, t, record: bool = False) -> SearchResult:
    """A*: f = g + h (h = 맨해튼 거리) 가 가장 작은 칸부터 꺼낸다.

    f 가 같으면 h 가 작은(목표에 더 가까운) 칸을 먼저 꺼낸다.
    """
    h_, w_ = grid.shape
    ty, tx = t
    INF = np.iinfo(np.int64).max
    g = np.full((h_, w_), INF, dtype=np.int64)
    closed = np.zeros((h_, w_), dtype=bool)
    parent = {s: None}
    g[s] = 0
    tie = count()

    def heur(y, x):
        return abs(y - ty) + abs(x - tx)

    h0 = heur(*s)
    heap = [(h0, h0, next(tie), s)]
    expanded = 0
    order = []
    while heap:
        _, _, _, cur = heapq.heappop(heap)
        if closed[cur]:
            continue
        closed[cur] = True
        expanded += 1
        if record:
            order.append(cur)
        if cur == t:
            return SearchResult(_backtrace(parent, t), expanded, order, _to_dist(g, INF))
        y, x = cur
        gc = g[y, x]
        for dy, dx in DIRS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h_ and 0 <= nx < w_ and grid[ny, nx] == 0 and not closed[ny, nx]:
                ng = gc + 1
                if ng < g[ny, nx]:
                    g[ny, nx] = ng
                    parent[(ny, nx)] = cur
                    hh = heur(ny, nx)
                    heapq.heappush(heap, (ng + hh, hh, next(tie), (ny, nx)))
    return SearchResult(None, expanded, order, _to_dist(g, INF))


def _to_dist(g: np.ndarray, inf) -> np.ndarray:
    d = g.copy()
    d[d == inf] = -1
    return d.astype(np.int32)


ALGORITHMS = {
    "BFS (Lee)": lee_bfs,
    "Dijkstra": dijkstra,
    "A*": astar,
}
