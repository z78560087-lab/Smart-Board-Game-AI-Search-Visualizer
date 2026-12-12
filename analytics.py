import matplotlib.pyplot as plt

from game_engine import AI, HUMAN, ConnectFourGame
from minimax_ai import choose_move
from secondary_ai import choose_greedy_move


def build_sample_positions() -> list[tuple[str, ConnectFourGame]]:
    """تجهيز مواقف لعب متنوعة لاختبار الخوارزميات بعدالة."""
    # الموقف 1: بداية اللعبة (3 حركات)
    g1 = ConnectFourGame()
    g1.drop_piece(3, HUMAN)
    g1.drop_piece(3, AI)
    g1.drop_piece(2, HUMAN)

    # الموقف 2: منتصف اللعب (6 حركات)
    g2 = ConnectFourGame()
    for col, piece in [(3, HUMAN), (3, AI), (4, HUMAN), (2, AI), (4, HUMAN), (5, AI)]:
        g2.drop_piece(col, piece)

    # الموقف 3: وضع فيه تهديد وتنافس على المنتصف (8 حركات)
    g3 = ConnectFourGame()
    for col, piece in [
        (3, HUMAN),
        (3, AI),
        (3, HUMAN),
        (4, AI),
        (2, HUMAN),
        (2, AI),
        (4, HUMAN),
        (5, AI),
    ]:
        g3.drop_piece(col, piece)

    return [
        ("Opening (3 moves)", g1),
        ("Midgame (6 moves)", g2),
        ("Tactical (8 moves)", g3),
    ]


def run_benchmark(depth: int = 4, save_chart_path: str = "algorithm_comparison.png"):
    positions = build_sample_positions()

    ab_nodes = []
    mm_nodes = []
    greedy_nodes = []

    ab_times = []
    mm_times = []
    greedy_times = []
    labels = []

    print(f"\n=== Benchmark Results (Depth = {depth}) ===")
    print(f"{'Position':<22} | {'Algo':<18} | {'Nodes':>10} | {'Time (ms)':>10} | {'Best Col':>8}")
    print("-" * 80)

    for label, game in positions:
        labels.append(label)

        res_ab = choose_move(game, depth=depth, use_alpha_beta=True, maximizing_for_piece=AI)
        res_mm = choose_move(game, depth=depth, use_alpha_beta=False, maximizing_for_piece=AI)
        res_gr = choose_greedy_move(game, maximizing_for_piece=AI)

        ab_nodes.append(res_ab.nodes_explored)
        mm_nodes.append(res_mm.nodes_explored)
        greedy_nodes.append(res_gr.nodes_explored)

        ab_times.append(res_ab.elapsed_ms)
        mm_times.append(res_mm.elapsed_ms)
        greedy_times.append(res_gr.elapsed_ms)

        for r in (res_ab, res_mm, res_gr):
            print(
                f"{label:<22} | {r.algorithm_name:<18} | {r.nodes_explored:>10,} | "
                f"{r.elapsed_ms:>10.2f} | {str(r.best_col):>8}"
            )
        print("-" * 80)

    # رسم مقارنة عدد الـ Nodes والزمن
    x = range(len(labels))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar([i - width for i in x], mm_nodes, width=width, label="Minimax (No Pruning)")
    ax1.bar(x, ab_nodes, width=width, label="Alpha-Beta Minimax")
    ax1.bar([i + width for i in x], greedy_nodes, width=width, label="Greedy (1-Step)")
    ax1.set_title(f"Nodes Explored (Depth {depth})")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Nodes Count")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.bar([i - width for i in x], mm_times, width=width, label="Minimax (No Pruning)")
    ax2.bar(x, ab_times, width=width, label="Alpha-Beta Minimax")
    ax2.bar([i + width for i in x], greedy_times, width=width, label="Greedy (1-Step)")
    ax2.set_title(f"Decision Time (Depth {depth})")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("Time (ms)")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_chart_path, dpi=200)
    print(f"\nSaved comparison chart to: {save_chart_path}")


if __name__ == "__main__":
    run_benchmark(depth=4)