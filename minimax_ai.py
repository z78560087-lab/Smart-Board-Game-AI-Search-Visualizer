import math
import random
import time
from dataclasses import dataclass, field

from game_engine import AI, COLS, EMPTY, HUMAN, ROWS, ConnectFourGame

WINDOW_LENGTH = 4


@dataclass
class SearchStats:
    best_col: int | None
    best_score: float
    nodes_explored: int
    elapsed_ms: float
    column_scores: dict[int, float] = field(default_factory=dict)
    algorithm_name: str = ""


def _evaluate_window(window: list[int], ai_piece: int, human_piece: int) -> float:
    """تقييم نافذة مكونة من 4 خلايا من وجهة نظر الذكاء الاصطناعي."""
    score = 0.0
    ai_count = window.count(ai_piece)
    human_count = window.count(human_piece)
    empty_count = window.count(EMPTY)

    if ai_count == 4:
        score += 100_000.0
    elif ai_count == 3 and empty_count == 1:
        score += 10.0
    elif ai_count == 2 and empty_count == 2:
        score += 3.0

    if human_count == 3 and empty_count == 1:
        score -= 80.0
    elif human_count == 2 and empty_count == 2:
        score -= 2.0

    return score


def score_position(board: list[list[int]], ai_piece: int = AI, human_piece: int = HUMAN) -> float:
    """دالة التقييم العامة لحالة اللوحة بالكامل."""
    score = 0.0

    # 1. أفضلية السيطرة على العمود الأوسط
    center_col = COLS // 2
    center_array = [board[r][center_col] for r in range(ROWS)]
    center_count = center_array.count(ai_piece)
    score += center_count * 6.0

    # 2. تقييم الصفوف (أفقي)
    for r in range(ROWS):
        row_array = board[r]
        for c in range(COLS - WINDOW_LENGTH + 1):
            window = row_array[c : c + WINDOW_LENGTH]
            score += _evaluate_window(window, ai_piece, human_piece)

    # 3. تقييم الأعمدة (رأسي)
    for c in range(COLS):
        col_array = [board[r][c] for r in range(ROWS)]
        for r in range(ROWS - WINDOW_LENGTH + 1):
            window = col_array[r : r + WINDOW_LENGTH]
            score += _evaluate_window(window, ai_piece, human_piece)

    # 4. تقييم الأقطار الصاعدة (/)
    for r in range(WINDOW_LENGTH - 1, ROWS):
        for c in range(COLS - WINDOW_LENGTH + 1):
            window = [board[r - i][c + i] for i in range(WINDOW_LENGTH)]
            score += _evaluate_window(window, ai_piece, human_piece)

    # 5. تقييم الأقطار الهابطة (\)
    for r in range(ROWS - WINDOW_LENGTH + 1):
        for c in range(COLS - WINDOW_LENGTH + 1):
            window = [board[r + i][c + i] for i in range(WINDOW_LENGTH)]
            score += _evaluate_window(window, ai_piece, human_piece)

    return score


def _ordered_columns(valid_cols: list[int]) -> list[int]:
    """ترتيب الأعمدة بحيث يبدأ البحث بالأقرب للمنتصف لزيادة كفاءة Alpha-Beta Pruning."""
    center = COLS // 2
    return sorted(valid_cols, key=lambda c: abs(c - center))


def _is_terminal_node(game: ConnectFourGame, board: list[list[int]]) -> tuple[bool, int | str | None]:
    if game.check_win(AI, board):
        return True, AI
    if game.check_win(HUMAN, board):
        return True, HUMAN
    if game.is_board_full(board):
        return True, "DRAW"
    return False, None


def _minimax_no_pruning(
    game: ConnectFourGame,
    board: list[list[int]],
    depth: int,
    maximizing_player: bool,
    ai_piece: int,
    human_piece: int,
    counter: dict[str, int],
) -> tuple[int | None, float]:
    counter["nodes"] += 1
    valid_locations = _ordered_columns(game.get_valid_locations(board))
    is_terminal, winner = _is_terminal_node(game, board)

    if is_terminal:
        if winner == ai_piece:
            return None, 10_000_000.0 + depth * 1000
        elif winner == human_piece:
            return None, -10_000_000.0 - depth * 1000
        else:
            return None, 0.0

    if depth == 0:
        return None, score_position(board, ai_piece, human_piece)

    if maximizing_player:
        value = -math.inf
        best_col = random.choice(valid_locations) if valid_locations else None
        for col in valid_locations:
            b_copy = game.clone_board(board)
            game.drop_piece(col, ai_piece, b_copy)
            _, new_score = _minimax_no_pruning(game, b_copy, depth - 1, False, ai_piece, human_piece, counter)
            if new_score > value:
                value = new_score
                best_col = col
        return best_col, value
    else:
        value = math.inf
        best_col = random.choice(valid_locations) if valid_locations else None
        for col in valid_locations:
            b_copy = game.clone_board(board)
            game.drop_piece(col, human_piece, b_copy)
            _, new_score = _minimax_no_pruning(game, b_copy, depth - 1, True, ai_piece, human_piece, counter)
            if new_score < value:
                value = new_score
                best_col = col
        return best_col, value


def _alphabeta(
    game: ConnectFourGame,
    board: list[list[int]],
    depth: int,
    alpha: float,
    beta: float,
    maximizing_player: bool,
    ai_piece: int,
    human_piece: int,
    counter: dict[str, int],
) -> tuple[int | None, float]:
    counter["nodes"] += 1
    valid_locations = _ordered_columns(game.get_valid_locations(board))
    is_terminal, winner = _is_terminal_node(game, board)

    if is_terminal:
        if winner == ai_piece:
            return None, 10_000_000.0 + depth * 1000
        elif winner == human_piece:
            return None, -10_000_000.0 - depth * 1000
        else:
            return None, 0.0

    if depth == 0:
        return None, score_position(board, ai_piece, human_piece)

    if maximizing_player:
        value = -math.inf
        best_col = random.choice(valid_locations) if valid_locations else None
        for col in valid_locations:
            b_copy = game.clone_board(board)
            game.drop_piece(col, ai_piece, b_copy)
            _, new_score = _alphabeta(game, b_copy, depth - 1, alpha, beta, False, ai_piece, human_piece, counter)
            if new_score > value:
                value = new_score
                best_col = col
            alpha = max(alpha, value)
            if alpha >= beta:
                break  # Beta Cutoff (تقليم الفروع غير المفيدة)
        return best_col, value
    else:
        value = math.inf
        best_col = random.choice(valid_locations) if valid_locations else None
        for col in valid_locations:
            b_copy = game.clone_board(board)
            game.drop_piece(col, human_piece, b_copy)
            _, new_score = _alphabeta(game, b_copy, depth - 1, alpha, beta, True, ai_piece, human_piece, counter)
            if new_score < value:
                value = new_score
                best_col = col
            beta = min(beta, value)
            if alpha >= beta:
                break  # Alpha Cutoff (تقليم الفروع غير المفيدة)
        return best_col, value


def choose_move(
    game: ConnectFourGame,
    depth: int = 4,
    use_alpha_beta: bool = True,
    maximizing_for_piece: int = AI,
) -> SearchStats:
    """
    يختار أفضل عمود للاعب المحدد (`maximizing_for_piece`) ويرجع إحصائيات البحث الكاملة.
    يمكن استخدام `maximizing_for_piece=HUMAN` لتشغيل نظام الـ Hint للاعب البشري.
    """
    start_time = time.perf_counter()
    counter = {"nodes": 0}
    valid_cols = game.get_valid_locations()
    column_scores: dict[int, float] = {}

    if not valid_cols:
        return SearchStats(
            best_col=None,
            best_score=0.0,
            nodes_explored=0,
            elapsed_ms=0.0,
            column_scores={},
            algorithm_name="Alpha-Beta Minimax" if use_alpha_beta else "Minimax",
        )

    opponent_piece = HUMAN if maximizing_for_piece == AI else AI

    # حساب تقييم كل عمود متاح مبدئياً لعرضه بصرياً في الـ Visualizer
    for col in valid_cols:
        b_copy = game.clone_board()
        game.drop_piece(col, maximizing_for_piece, b_copy)
        if use_alpha_beta:
            _, col_score = _alphabeta(
                game, b_copy, depth - 1, -math.inf, math.inf, False, maximizing_for_piece, opponent_piece, counter
            )
        else:
            _, col_score = _minimax_no_pruning(
                game, b_copy, depth - 1, False, maximizing_for_piece, opponent_piece, counter
            )
        column_scores[col] = round(col_score, 1)

    best_col = max(column_scores, key=lambda c: column_scores[c])
    best_score = column_scores[best_col]
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    return SearchStats(
        best_col=best_col,
        best_score=best_score,
        nodes_explored=counter["nodes"],
        elapsed_ms=round(elapsed_ms, 2),
        column_scores=column_scores,
        algorithm_name="Alpha-Beta Minimax" if use_alpha_beta else "Minimax",
    )


if __name__ == "__main__":
    # اختبار مقارنة سريع بين Minimax العادي و Alpha-Beta على نفس اللوحة
    test_game = ConnectFourGame()
    test_game.drop_piece(3, HUMAN)
    test_game.drop_piece(3, AI)
    test_game.drop_piece(4, HUMAN)

    stats_ab = choose_move(test_game, depth=4, use_alpha_beta=True, maximizing_for_piece=AI)
    stats_mm = choose_move(test_game, depth=4, use_alpha_beta=False, maximizing_for_piece=AI)

    print("Alpha-Beta -> Best Col:", stats_ab.best_col, "| Nodes:", stats_ab.nodes_explored, "| Time (ms):", stats_ab.elapsed_ms)
    print("Minimax    -> Best Col:", stats_mm.best_col, "| Nodes:", stats_mm.nodes_explored, "| Time (ms):", stats_mm.elapsed_ms)
    print("Column Scores:", stats_ab.column_scores)