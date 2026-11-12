"""Build a compact, plain-text PDF report from the lab experiment data."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from experiments import run_experiments


ROOT = Path(__file__).resolve().parent
REPORT_PATH = ROOT / "实验二实验报告.pdf"
SCREENSHOT_PATH = ROOT / "report_assets" / "vscode_terminal.png"

# Both typefaces are Kai-style Chinese faces. The second is mapped to <b> so
# headings use the same calligraphic family while keeping a bold distinction.
pdfmetrics.registerFont(TTFont("KaiTi", r"C:\Windows\Fonts\STKAITI.TTF"))
pdfmetrics.registerFont(TTFont("KaiTiBold", r"C:\Windows\Fonts\simkai.ttf"))
pdfmetrics.registerFontFamily(
    "KaiTi",
    normal="KaiTi",
    bold="KaiTiBold",
    italic="KaiTi",
    boldItalic="KaiTiBold",
)


def make_styles() -> dict[str, ParagraphStyle]:
    sample = getSampleStyleSheet()
    return {
        "Title": ParagraphStyle(
            "Title",
            parent=sample["Title"],
            fontName="KaiTiBold",
            fontSize=18.5,
            leading=22,
            alignment=TA_CENTER,
            spaceAfter=4,
        ),
        "Meta": ParagraphStyle(
            "Meta",
            parent=sample["Normal"],
            fontName="KaiTi",
            fontSize=10,
            leading=13,
            alignment=TA_CENTER,
            spaceAfter=1,
        ),
        "Subtitle": ParagraphStyle(
            "Subtitle",
            parent=sample["Normal"],
            fontName="KaiTi",
            fontSize=10.5,
            leading=13.5,
            alignment=TA_CENTER,
            spaceAfter=7,
        ),
        "H1": ParagraphStyle(
            "H1",
            parent=sample["Heading1"],
            fontName="KaiTiBold",
            fontSize=12.8,
            leading=16,
            textColor="black",
            spaceBefore=10,
            spaceAfter=3,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=sample["Heading2"],
            fontName="KaiTiBold",
            fontSize=10.8,
            leading=13.8,
            textColor="black",
            spaceBefore=7,
            spaceAfter=2,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=sample["BodyText"],
            fontName="KaiTi",
            fontSize=9.3,
            leading=12.3,
            textColor="black",
            alignment=TA_LEFT,
            spaceAfter=3,
        ),
        "Small": ParagraphStyle(
            "Small",
            parent=sample["BodyText"],
            fontName="KaiTi",
            fontSize=8.8,
            leading=11.5,
            textColor="black",
            alignment=TA_LEFT,
            spaceAfter=2,
        ),
        "Code": ParagraphStyle(
            "Code",
            parent=sample["Code"],
            fontName="KaiTi",
            fontSize=8.8,
            leading=11.5,
            leftIndent=9,
            textColor="black",
            alignment=TA_LEFT,
            spaceAfter=2,
        ),
        "Table": ParagraphStyle(
            "Table",
            parent=sample["BodyText"],
            fontName="KaiTi",
            fontSize=7.4,
            leading=9,
            textColor="black",
            alignment=TA_CENTER,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            parent=sample["BodyText"],
            fontName="KaiTiBold",
            fontSize=7.4,
            leading=9,
            textColor="black",
            alignment=TA_CENTER,
        ),
        "Caption": ParagraphStyle(
            "Caption",
            parent=sample["BodyText"],
            fontName="KaiTi",
            fontSize=8.2,
            leading=10.5,
            textColor="black",
            alignment=TA_CENTER,
            spaceBefore=1,
            spaceAfter=4,
        ),
    }


def para(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def table(
    data: list[list[object]],
    widths: list[float],
    styles: dict[str, ParagraphStyle],
) -> Table:
    rows = [
        [
            para(
                f"<b>{cell}</b>" if row_index == 0 else str(cell),
                styles["TableHeader"] if row_index == 0 else styles["Table"],
            )
            for cell in row
        ]
        for row_index, row in enumerate(data)
    ]
    result = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.45, "black"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return result


def heading(number: int, title: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    return para(f"<b>{number}. {title}</b>", styles["H1"])


def subheading(number: str, title: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    return para(f"<b>{number} {title}</b>", styles["H2"])


def build_story(
    results: dict[str, object], styles: dict[str, ParagraphStyle]
) -> list[object]:
    maze = results["maze"]
    weighted = results["weighted_terrain"]
    game_tree = results["game_tree"]
    treasure = results["treasure_game"]
    matrix = results["distance_matrix"]["values"]
    matrix_table = [["起/终", "A", "B", "T1", "T2", "T3", "T4"]]
    for label, row in zip(("A", "B", "T1", "T2", "T3", "T4"), matrix):
        matrix_table.append([label, *row])
    story: list[object] = []

    story.extend(
        [
            para("当代人工智能实验二", styles["Title"]),
            para("学号：10245501475　姓名：徐文杰", styles["Meta"]),
            para(
                "GitHub：https://github.com/Day0God/Courses_AI/tree/homework02",
                styles["Meta"],
            ),
            para("搜索算法：A*、Minimax 与 Alpha-Beta", styles["Subtitle"]),
            heading(1, "实验目标与设置", styles),
            para(
                "本实验实现迷宫寻路、加权地形、博弈树和竞争宝藏四类搜索任务。"
                "算法代码使用 Python 标准库；统一入口为 python main.py，自动测试"
                "命令为 python -m unittest discover -s tests -v。实验节点数由搜索器"
                "内部计数，时间使用 time.perf_counter() 采集，报告数据与终端截图"
                "来自同一份实现。",
                styles["Body"],
            ),
            table(
                [
                    ["模块", "主要职责"],
                    ["search_lab/astar.py", "单位代价与加权 A*、启发式对照和统计"],
                    ["search_lab/game_tree.py", "Minimax、Alpha-Beta 和访问顺序实验"],
                    ["search_lab/treasure_game.py", "距离矩阵、博弈状态和综合求解"],
                    ["experiments.py", "生成 JSON、CSV 和报告中的全部对照数据"],
                ],
                [5.0 * cm, 12.3 * cm],
                styles,
            ),
            heading(2, "算法设计", styles),
            subheading("2.1", "A* 状态、代价和优先队列", styles),
            para(
                "状态为坐标 (row, col)。g(n) 是起点到当前节点的最小已知代价，"
                "h(n) 是到终点的估计代价，f(n)=g(n)+h(n)。打开列表使用小根堆，"
                "按 (f, h, 插入顺序) 排序；came_from 保存父指针，best_g 和关闭集"
                "避免较差路径重复扩展。找到更小 g 时更新父节点并重新加入队列；"
                "目标节点第一次弹出时得到最短路径。",
                styles["Body"],
            ),
            subheading("2.2", "Minimax 与 Alpha-Beta", styles),
            para(
                "根节点为 MAX，层间交替 MAX 和 MIN。Minimax 递归计算全部子节点后"
                "取最大值或最小值；Alpha-Beta 传递 alpha 下界和 beta 上界，当 "
                "alpha >= beta 时跳过不可能影响最终选择的兄弟分支。程序同时统计"
                "访问节点、叶子评估、剪除候选分支和耗时。",
                styles["Body"],
            ),
            subheading("2.3", "宝藏博弈状态", styles),
            para(
                "TreasureState 保存 A 位置、B 位置、剩余宝藏、双方累计收益和当前"
                "玩家。选择 Ti 后，Gain(p,Ti)=Vi-d(p,Ti)，位置更新为 Ti，剩余集合"
                "删除 Ti，再过到下一玩家。评价函数为 U=Score_A-Score_B，A 最大化 U，"
                "B 最小化 U；到达深度 H 或取完宝藏时返回当前 U。",
                styles["Body"],
            ),
            heading(3, "题目一：迷宫 A*", styles),
            para(
                "每步代价为 1，启发函数为曼哈顿距离 "
                "h=|r-rE|+|c-cE|。样例从 (0,0) 向右到达 (0,2)，向下进入中部通道，"
                "再沿右侧通道向下到达 E。",
                styles["Body"],
            ),
            para(
                "(0,0) -> (0,1) -> (0,2) -> (1,2) -> (1,3) -> (1,4) "
                "-> (2,4) -> (3,4)",
                styles["Code"],
            ),
            para(
                "路径包含 8 个坐标、7 次移动，总代价为 7。零启发式等价于 Dijkstra，"
                "与曼哈顿距离的对照如下。",
                styles["Body"],
            ),
            table(
                [
                    ["启发式", "代价", "访问节点", "生成节点", "最大前沿", "耗时/ms"],
                    [
                        "h=0",
                        maze["zero"]["path_cost"],
                        maze["zero"]["visited_nodes"],
                        maze["zero"]["generated_nodes"],
                        maze["zero"]["max_frontier_size"],
                        f'{maze["zero"]["elapsed_ms"]:.3f}',
                    ],
                    [
                        "曼哈顿",
                        maze["manhattan"]["path_cost"],
                        maze["manhattan"]["visited_nodes"],
                        maze["manhattan"]["generated_nodes"],
                        maze["manhattan"]["max_frontier_size"],
                        f'{maze["manhattan"]["elapsed_ms"]:.3f}',
                    ],
                ],
                [2.2 * cm, 1.7 * cm, 2.2 * cm, 2.2 * cm, 2.4 * cm, 2.6 * cm],
                styles,
            ),
            para(
                f"两种启发式得到相同代价。曼哈顿距离把访问节点从 "
                f"{maze['zero']['visited_nodes']} 降到 "
                f"{maze['manhattan']['visited_nodes']}，因为它优先展开更接近目标的"
                "状态。最大前沿从 3 变为 4，说明启发式改变了节点生成次序；评估"
                "效率时需要同时观察访问节点、生成节点和耗时。",
                styles["Body"],
            ),
            heading(4, "题目二：加权地形 A*", styles),
            para(
                "进入节点时支付该格权值，起点代价为 0，终点 E 的进入代价为 0。"
                "启发函数使用 h=min_entry_cost × Manhattan。样例最小正移动代价为 1，"
                "因此该启发值与曼哈顿距离相同。",
                styles["Body"],
            ),
            para(
                "(0,0) -> (1,0) -> (2,0) -> (3,0) -> (3,1) -> (3,2)\n"
                "      -> (4,2) -> (4,3) -> (4,4)",
                styles["Code"],
            ),
            para(
                "除起点外共进入 8 个格子：7 个代价为 1 的格子和代价为 0 的终点，"
                "累计代价为 1+1+1+1+1+1+1+0=7。路径避开权值为 8 的高成本区域。",
                styles["Body"],
            ),
            table(
                [
                    ["启发式", "代价", "访问节点", "生成节点", "最大前沿", "耗时/ms"],
                    [
                        "h=0",
                        weighted["zero"]["path_cost"],
                        weighted["zero"]["visited_nodes"],
                        weighted["zero"]["generated_nodes"],
                        weighted["zero"]["max_frontier_size"],
                        f'{weighted["zero"]["elapsed_ms"]:.3f}',
                    ],
                    [
                        "地形缩放曼哈顿",
                        weighted["terrain"]["path_cost"],
                        weighted["terrain"]["visited_nodes"],
                        weighted["terrain"]["generated_nodes"],
                        weighted["terrain"]["max_frontier_size"],
                        f'{weighted["terrain"]["elapsed_ms"]:.3f}',
                    ],
                ],
                [3.5 * cm, 1.5 * cm, 2.0 * cm, 2.0 * cm, 2.1 * cm, 2.3 * cm],
                styles,
            ),
            para(
                "该启发函数可采纳：每次真实移动至少支付最小可通行正代价，乘曼哈顿"
                "步数不会高估剩余代价。计算最小值时排除终点，避免终点代价 0 把下界"
                "错误压到 0。若用最大权值 8 缩放，则会高估并可能破坏最优性。地形"
                f"启发把访问节点从 {weighted['zero']['visited_nodes']} 降到 "
                f"{weighted['terrain']['visited_nodes']}。",
                styles["Body"],
            ),
            heading(5, "题目三：博弈树与剪枝", styles),
            para(
                "样例树叶值从左到右为 3,5；6,9；6,9；1,2。四个 MAX 中间节点得到"
                "5、9、9、2；两个 MIN 节点得到 5 和 2；根 MAX 得到 5。",
                styles["Body"],
            ),
            para(
                "MAX leaves: (3,5)->5  (6,9)->9  (6,9)->9  (1,2)->2\n"
                "MIN parents: 5, 2    root: max(5,2)=5",
                styles["Code"],
            ),
            para(
                "MAX 节点维护 alpha，MIN 节点维护 beta。当 alpha >= beta 时，当前"
                "子树不能改变祖先节点的选择，因此剩余兄弟分支可以跳过。",
                styles["Body"],
            ),
            table(
                [
                    ["算法与顺序", "结果", "访问节点", "叶子评估", "剪除候选", "耗时/ms"],
                    [
                        "Minimax",
                        game_tree["minimax"]["value"],
                        game_tree["minimax"]["visited_nodes"],
                        game_tree["minimax"]["leaf_evaluations"],
                        game_tree["minimax"]["pruned_children"],
                        f'{game_tree["minimax"]["elapsed_ms"]:.3f}',
                    ],
                    [
                        "Alpha-Beta 原始",
                        game_tree["alpha_beta_left_to_right"]["value"],
                        game_tree["alpha_beta_left_to_right"]["visited_nodes"],
                        game_tree["alpha_beta_left_to_right"]["leaf_evaluations"],
                        game_tree["alpha_beta_left_to_right"]["pruned_children"],
                        f'{game_tree["alpha_beta_left_to_right"]["elapsed_ms"]:.3f}',
                    ],
                    [
                        "Alpha-Beta 高值优先",
                        game_tree["alpha_beta_high_first"]["value"],
                        game_tree["alpha_beta_high_first"]["visited_nodes"],
                        game_tree["alpha_beta_high_first"]["leaf_evaluations"],
                        game_tree["alpha_beta_high_first"]["pruned_children"],
                        f'{game_tree["alpha_beta_high_first"]["elapsed_ms"]:.3f}',
                    ],
                    [
                        "Alpha-Beta 低值优先",
                        game_tree["alpha_beta_low_first"]["value"],
                        game_tree["alpha_beta_low_first"]["visited_nodes"],
                        game_tree["alpha_beta_low_first"]["leaf_evaluations"],
                        game_tree["alpha_beta_low_first"]["pruned_children"],
                        f'{game_tree["alpha_beta_low_first"]["elapsed_ms"]:.3f}',
                    ],
                ],
                [4.6 * cm, 1.3 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 2.2 * cm],
                styles,
            ),
            para(
                "四种计算都返回 5。原始顺序剪掉 1 个候选分支，访问节点为 14；"
                "低值优先剪掉 2 个候选分支，访问节点进一步降到 13。高值优先在该树"
                "没有剪枝，访问节点为 15。原因在于 MIN 层希望尽早得到较小上界，"
                "MAX 层希望尽早得到较大下界，固定采用高值优先不能适配所有深度。",
                styles["Body"],
            ),
            KeepTogether(
                [
                    heading(6, "题目四：竞争宝藏分配", styles),
                    para(
                        "先用加权 A* 计算 A、B、T1、T2、T3、T4 两两之间的最小移动"
                        "代价，再以这些距离作为博弈搜索的边权。矩阵关于对角线对称。",
                        styles["Body"],
                    ),
                    table(
                        matrix_table,
                        [2.0 * cm] * 7,
                        styles,
                    ),
                ]
            ),
            subheading("6.1", "状态迁移与评价", styles),
            para(
                "状态包含双方位置、剩余宝藏、累计收益和当前玩家。玩家 p 选择 Ti 时，"
                "Gain(p,Ti)=Vi-d(p,Ti)，将位置更新为 Ti、删除 Ti，再到下一玩家。"
                "已收集宝藏的位置仍可通行，对方不阻挡寻路。到达 H 层或宝藏取完时，"
                "以当前 U 为叶值。",
                styles["Body"],
            ),
            subheading("6.2", "H=2 与 H=4 结果", styles),
            table(
                [
                    ["H", "算法", "首步", "最佳 U", "访问状态", "剪除", "主变例", "耗时/ms"],
                    [
                        "2",
                        "Minimax",
                        treasure["minimax_h2"]["best_target"],
                        treasure["minimax_h2"]["best_value"],
                        treasure["minimax_h2"]["visited_states"],
                        treasure["minimax_h2"]["pruned_children"],
                        " -> ".join(treasure["minimax_h2"]["principal_variation"]),
                        f'{treasure["minimax_h2"]["elapsed_ms"]:.3f}',
                    ],
                    [
                        "2",
                        "Alpha-Beta",
                        treasure["alpha_beta_h2"]["best_target"],
                        treasure["alpha_beta_h2"]["best_value"],
                        treasure["alpha_beta_h2"]["visited_states"],
                        treasure["alpha_beta_h2"]["pruned_children"],
                        " -> ".join(treasure["alpha_beta_h2"]["principal_variation"]),
                        f'{treasure["alpha_beta_h2"]["elapsed_ms"]:.3f}',
                    ],
                    [
                        "4",
                        "Minimax",
                        treasure["minimax_h4"]["best_target"],
                        treasure["minimax_h4"]["best_value"],
                        treasure["minimax_h4"]["visited_states"],
                        treasure["minimax_h4"]["pruned_children"],
                        " -> ".join(treasure["minimax_h4"]["principal_variation"]),
                        f'{treasure["minimax_h4"]["elapsed_ms"]:.3f}',
                    ],
                    [
                        "4",
                        "Alpha-Beta",
                        treasure["alpha_beta_h4"]["best_target"],
                        treasure["alpha_beta_h4"]["best_value"],
                        treasure["alpha_beta_h4"]["visited_states"],
                        treasure["alpha_beta_h4"]["pruned_children"],
                        " -> ".join(treasure["alpha_beta_h4"]["principal_variation"]),
                        f'{treasure["alpha_beta_h4"]["elapsed_ms"]:.3f}',
                    ],
                ],
                [0.8 * cm, 2.4 * cm, 1.3 * cm, 1.4 * cm, 1.9 * cm, 1.5 * cm, 5.4 * cm, 1.6 * cm],
                styles,
            ),
            para(
                "H=2 时四个首步根值为 T1=-4、T2=-1、T3=-2、T4=-4，A 选择 T2，"
                "B 随后选择 T3，终值 U=-1。H=4 时根值为 T1=-5、T2=1、T3=3、"
                "T4=-7，A 选择 T3，主变例为 T3 -> T1 -> T2 -> T4，终值 U=3。"
                "短深度只看到即时收益和对手下一回合，完整四回合能够纳入剩余宝藏"
                "分配和位置变化，因此决策发生改变。",
                styles["Body"],
            ),
            para(
                "Alpha-Beta 在 H=2 将访问状态由 17 降到 13，在 H=4 由 65 降到 47，"
                "最佳首步和收益差均不变。深度越深、候选分支越多，可用的边界信息"
                "越多，剪枝收益越明显。",
                styles["Body"],
            ),
            para(
                "从实际耗时看，H=4 的 Minimax 为 10.311 ms，Alpha-Beta 为 7.316 ms；"
                "H=2 分别为 0.174 ms 和 0.116 ms。两种深度的访问状态和耗时均下降，"
                "且最优结果保持一致，说明剪枝减少的是冗余搜索。",
                styles["Body"],
            ),
            KeepTogether(
                [
                    heading(7, "运行结果截图", styles),
                    para(
                        "图 1 是在项目目录执行 python main.py 的 VSCode 内置终端"
                        "截图，展示四个题目的运行结果和综合题的两种搜索深度。",
                        styles["Body"],
                    ),
                    Image(str(SCREENSHOT_PATH), width=18 * cm, height=11.97 * cm),
                    para(
                        "图 1　VSCode 内置终端运行结果（D:\\LAB\\AI\\lab2）",
                        styles["Caption"],
                    ),
                ]
            ),
            para(
                "综合对照表明，迷宫曼哈顿启发把访问节点减少 3/17，加权地形减少"
                " 6/15，说明地形代价差异越大，带下界的启发排序越有价值。"
                "Alpha-Beta 原始顺序减少 1/15，低值优先减少 2/15；宝藏题 H=2 和"
                " H=4 分别减少 4/17 和 18/65 个访问状态。节点数反映搜索过程，"
                "耗时补充反映实现开销。",
                styles["Body"],
            ),
            subheading("7.1", "关键结果汇总", styles),
            table(
                [
                    ["任务", "最优结果", "主要对照"],
                    ["迷宫", "7 步", "访问节点 17 -> 14"],
                    ["加权地形", "代价 7", "访问节点 15 -> 9"],
                    ["博弈树", "得分 5", "访问节点 15 -> 13（低值优先）"],
                    ["宝藏 H=2", "T2, U=-1", "访问状态 17 -> 13"],
                    ["宝藏 H=4", "T3, U=3", "访问状态 65 -> 47"],
                ],
                [3.0 * cm, 3.2 * cm, 11.3 * cm],
                styles,
            ),
            subheading("7.2", "搜索开销分析", styles),
            para(
                "A* 的时间开销主要由优先队列操作和扩展节点数决定；在启发函数一致时，"
                "每个节点通常只在较小的 g 值上更新。博弈搜索的开销由分支因子 b 和"
                "深度 d 决定，Minimax 的叶节点上限约为 b 的 d 次方；Alpha-Beta "
                "在理想访问顺序下可把有效深度减半，但样例规模较小，实际收益仍需"
                "结合访问节点和剪枝数观察。",
                styles["Body"],
            ),
            heading(8, "结论", styles),
            para(
                "A* 通过 g 的累计和可采纳启发得到最优路径；加权地形下按最小进入"
                "代价缩放曼哈顿距离能够保持下界性质。Minimax 提供完整 min/max"
                "回传，Alpha-Beta 在不改变结果的前提下利用 alpha >= beta 截断"
                "无效子树。综合题将 A* 距离与四回合博弈结合，H=2 选择 T2 且 U=-1，"
                "H=4 选择 T3 且 U=3，说明搜索深度会直接影响最优决策。",
                styles["Body"],
            ),
            para(
                "复现实验时运行 python main.py 生成终端结果、实验 JSON 和距离矩阵 "
                "CSV；运行 python -m unittest discover -s tests -v 完成 15 项自动测试，"
                "覆盖给定样例、无解情况、启发式一致性和 Minimax/Alpha-Beta 一致性。",
                styles["Small"],
            ),
        ]
    )
    return story


def build_pdf() -> Path:
    results = run_experiments(ROOT / "outputs")
    styles = make_styles()
    document = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=A4,
        rightMargin=1.4 * cm,
        leftMargin=1.4 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm,
        title="当代人工智能实验二",
        author="徐文杰",
    )
    document.build(build_story(results, styles))
    return REPORT_PATH


if __name__ == "__main__":
    output = build_pdf()
    print(output)
    print(json.dumps({"pdf": str(output)}, ensure_ascii=False))
