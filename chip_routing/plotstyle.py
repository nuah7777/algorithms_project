"""그래프 공통 스타일 (한글 폰트, 색, 축)."""
import matplotlib.pyplot as plt
from matplotlib import font_manager

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
# 알고리즘/정책 색은 항상 같은 대상에 같은 색 (순서 고정)
COLORS = {
    "BFS (Lee)": "#257de0",
    "Dijkstra": "#f47230",
    "A*": "#00b894",
    "given": "#257de0",
    "short_first": "#f47230",
    "long_first": "#00b894",
    "best_random": "#f2a600",
}
MARKERS = {"BFS (Lee)": "o", "Dijkstra": "s", "A*": "^",
           "given": "o", "short_first": "s", "long_first": "^", "best_random": "D"}


def _korean_font():
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR",
                 "Noto Sans KR", "UnDotum"):
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            return name
    return None


def apply_style():
    font = _korean_font()
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 6,
    })
