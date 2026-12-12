# 칩 배선 길찾기 (미로 라우팅)

Lee 알고리즘(BFS), 다익스트라, A*로 격자 위 두 핀을 장애물을 피해 연결하고,
격자 크기·장애물 비율·다중 넷 배선 순서에 따른 성능을 비교하는 실험 코드.

## 준비

Python 3.10 이상, 패키지: numpy, matplotlib, pillow

```
pip install -r requirements.txt
```

## 실행 (이 폴더 안에서)

```
python experiments.py --quick   # 반복 수를 줄인 빠른 확인 (약 10초)
python visualize.py             # BFS 파면 GIF, 탐색 영역 비교, 다중 넷 그림
python experiments.py           # 본 실험 1~3 전체
python experiments.py --exp 3   # 실험 3만
```

결과는 모두 `results/` 폴더에 저장된다.

## 파일

| 파일 | 내용 |
| --- | --- |
| grid.py | 격자(장애물) 생성, 핀 쌍·넷 생성, 연결 여부 확인 |
| algorithms.py | lee_bfs, dijkstra, astar (공통 결과 형식 SearchResult) |
| multinet.py | 배선 순서 정책, 여러 넷 순차 배선 |
| experiments.py | 실험 1~3, CSV·그래프 저장 |
| visualize.py | BFS 파면 애니메이션, 알고리즘별 탐색 영역, 다중 넷 결과 그림 |
| plotstyle.py | 그래프 공통 스타일 (한글 폰트, 색) |

## 결과 파일

| 파일 | 내용 |
| --- | --- |
| exp1_raw.csv / exp1_summary.csv | 격자 크기별 탐색 칸 수·시간·배선 길이 |
| exp1_expanded.png, exp1_time.png | 실험 1 그래프 (로그-로그 축) |
| exp2_raw.csv / exp2_summary.csv / exp2_summary_found_only.csv | 장애물 비율별 결과 |
| exp2_expanded.png, exp2_time.png, exp2_found_rate.png | 실험 2 그래프 |
| exp3_raw.csv / exp3_summary.csv | 넷 개수·순서 정책별 성공률 |
| exp3_all_ok.png, exp3_net_success.png | 실험 3 그래프 |
| bfs_wave.gif, bfs_wave_small.gif | BFS 파면이 퍼지는 애니메이션 |
| explored_compare.png | 같은 문제에서 세 알고리즘의 탐색 영역 |
| multinet_compare.png | 배선 순서별 다중 넷 배선 결과 |

CSV는 엑셀에서 한글이 깨지지 않도록 UTF-8(BOM)으로 저장한다.
