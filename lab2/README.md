# 当代人工智能实验二：搜索算法

本目录包含实验要求中的全部四个题目。搜索算法与自动测试只使用 Python 标准库；
PDF 报告构建脚本使用 ReportLab。

## 运行

```powershell
python main.py
```

运行后会在终端展示四个题目的结果，并生成：

- `outputs/experiment_results.json`：全部对照实验数据；
- `outputs/distance_matrix.csv`：综合题要求的 6×6 距离矩阵。

只输出 JSON：

```powershell
python main.py --json
```

运行单元测试：

```powershell
python -m unittest discover -s tests -v
```

最终实验报告为 `实验二实验报告.pdf`，链接指向 `homework02` 分支。

## 代码结构

- `search_lab/astar.py`：迷宫 A* 与加权地形 A*，支持零启发式和曼哈顿启发式；
- `search_lab/game_tree.py`：Minimax、Alpha-Beta、JSON 树转换与子节点排序；
- `search_lab/treasure_game.py`：综合题状态建模、A* 距离矩阵、博弈搜索；
- `experiments.py`：自动运行报告所需的对照实验并保存结果；
- `main.py`：统一命令行入口；
- `tests/`：给定样例、边界条件与两种算法一致性测试。
- `build_report.py`：从同一份实验数据生成不超过五页的 PDF 报告。

## 输入输出

`a_star(start, goal, grid)` 返回最短路径坐标列表，无解时返回 `[]`。

`weighted_a_star(start, goal, grid)` 返回最小移动代价，无解时返回 `-1`。进入格子时支付该格地形代价，终点 `E` 的进入代价为 0。

`minimax_value(root)` 和 `alpha_beta_value(root)` 均以根节点为 MAX，并逐层交替 MAX/MIN，返回对应玩家的最终得分。

`solve_treasure_game(depth, use_alpha_beta=...)` 返回最佳首步、最佳收益差、主变例和搜索统计。

## 关键设计

### A* 搜索

优先队列键为 `(f, h, insertion_order)`，其中 `f=g+h`。附加 `h` 和插入顺序只用于稳定地打破同代价节点的平局。节点从优先队列取出后进入关闭集；只有找到更小的 `g` 时才更新父节点和队列。

迷宫题使用曼哈顿距离：

```text
h(n) = |r_n-r_E| + |c_n-c_E|
```

加权地形题使用：

```text
h(n) = minimum_entry_cost * Manhattan(n, E)
```

因为每次真实移动至少支付 `minimum_entry_cost`，该启发函数不会高估剩余代价，因此仍是可采纳的。即使终点进入代价为 0，计算最小地形代价时排除终点也不会产生高估。

### Alpha-Beta

MAX 节点维护 `alpha`，MIN 节点维护 `beta`。当 `alpha >= beta` 时，后续子节点不可能影响祖先节点的最终选择，因此停止扩展该节点。实现统计访问节点、叶子评估和截断后未访问的直接子节点数，用于对照分析。

### 宝藏博弈

状态至少保存 A 位置、B 位置、剩余宝藏、双方累计收益和当前玩家。每个候选宝藏的价值为：

```text
Gain(p, Ti) = Vi - d(p, Ti)
U = Score_A - Score_B
```

A 最大化 `U`，B 最小化 `U`。当搜索深度耗尽或宝藏全部取完时，直接返回当前 `U`。A* 距离只依赖起终点，因此用缓存避免在博弈搜索中重复计算相同距离。

## 给定结果

- 题目一最短路径包含 8 个坐标、共 7 步，路径和图例一致；
- 题目二最小总代价为 7；
- 题目三 Minimax 与 Alpha-Beta 的结果均为 5；
- 题目四在 `H=2` 时选择 T2，收益差为 -1；在 `H=4` 时选择 T3，收益差为 3。

完整距离矩阵、节点访问数、剪枝数和主变例见运行输出及 `outputs/experiment_results.json`。
