import random
import time
from dataclasses import dataclass, field

from game_engine import AI, COLS, EMPTY, HUMAN, ROWS, ConnectFourGame
from minimax_ai import SearchStats, _evaluate_window, score_position


@dataclass
class HintResult:
    suggested_col: int | None
    reason: str
    score: float
    nodes_explored: int
    elapsed_ms: float


def _has_immediate_win(game: ConnectFourGame, board: list[list[int]], col: int, piece: int) -> bool:
    """يتحقق هل إسقاط قطعة في عمود معين يحقق فوزاً فورياً."""
    if not game.is_valid_location(col, board):
        return False
    b_copy = game.clone_board(board)
    game.drop_piece(col, piece, b_copy)
    return game.check_win(piece, b_copy) is not None


def _count_threats(game: ConnectFourGame, board: list[list[int]], piece: int) -> int:
    """يحسب عدد الأعمدة التي لو لعب فيها (piece) في الدور التالي سيحقق فوزاً فورياً."""
    threats = 0
    for col in game.get_valid_locations(board):
        if _has_immediate_win(game, board, col, piece):
            threats += 1
    return threats


def choose_greedy_move(
    game: ConnectFourGame,
    maximizing_for_piece: int = AI,
) -> SearchStats:
    """
    خوارزمية Greedy: تختار أفضل حركة بناءً على تقييم الحالة المباشرة بعد خطوة واحدة فقط
    مع مكافأة/عقوبة بسيطة للفوز المباشر أو منع الفوز المباشر للخصم.
    """
    start_time = time.perf_counter()
    valid_cols = game.get_valid_locations()
    opponent_piece = HUMAN if maximizing_for_piece == AI else AI
    column_scores: dict[int, float] = {}
    nodes = 0

    if not valid_cols:
        return SearchStats(
            best_col=None,
            best_score=0.0,
            nodes_explored=0,
            elapsed_ms=0.0,
            column_scores={},
            algorithm_name="Greedy (1-Step)",
        )

    for col in valid_cols:
        nodes += 1
        b_copy = game.clone_board()
        game.drop_piece(col, maximizing_for_piece, b_copy)

        if game.check_win(maximizing_for_piece, b_copy):
            column_scores[col] = 1_000_000.0
            continue

        # تقييم الحالة الحالية للـ piece
        base_score = score_position(b_copy, ai_piece=maximizing_for_piece, human_piece=opponent_piece)

        # خصم إذا تركنا للخصم فوزاً مباشراً في الخطوة التالية
        opp_immediate_wins = _count_threats(game, b_copy, opponent_piece)
        if opp_immediate_wins > 0:
            base_score -= 50_000.0 * opp_immediate_wins

        column_scores[col] = round(base_score, 1)

    max_val = max(column_scores.values())
    best_candidates = [c for c, val in column_scores.items() if val == max_val]
    best_col = random.choice(best_candidates)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    return SearchStats(
        best_col=best_col,
        best_score=max_val,
        nodes_explored=nodes,
        elapsed_ms=round(elapsed_ms, 2),
        column_scores=column_scores,
        algorithm_name="Greedy (1-Step)",
    )


def get_hint(game: ConnectFourGame, player_piece: int = HUMAN) -> HintResult:
    """
    يقترح أفضل عمود للاعب البشري مع شرح مختصر وواضح لسبب الاختيار.
    """
    start_time = time.perf_counter()
    valid_cols = game.get_valid_locations()
    opponent_piece = AI if player_piece == HUMAN else HUMAN

    if not valid_cols:
        return HintResult(
            suggested_col=None,
            reason="لا توجد حركات متاحة.",
            score=0.0,
            nodes_explored=0,
            elapsed_ms=0.0,
        )

    # 1. هل هناك فوز مباشر في هذه الخطوة؟
    for col in valid_cols:
        if _has_immediate_win(game, game.board, col, player_piece):
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return HintResult(
                suggested_col=col,
                reason=f"فوز مباشر! وضع القطعة في العمود {col} يكوّن 4 قطع متصلة فوراً.",
                score=1_000_000.0,
                nodes_explored=len(valid_cols),
                elapsed_ms=round(elapsed_ms, 2),
            )

    # 2. هل يجب إيقاف فوز مباشر للخصم في الخطوة التالية؟
    blocking_cols = []
    for col in valid_cols:
        b_copy = game.clone_board()
        game.drop_piece(col, player_piece, b_copy)
        # لو لم يعد بإمكان الخصم الفوز في هذا العمود بعد لعبنا فيه
        if not _has_immediate_win(game, game.board, col, opponent_piece):
            # نتحقق هل الخصم كان يهدد بفوز مباشر في عمود معين وأغلقناه
            pass
    for opp_col in valid_cols:
        if _has_immediate_win(game, game.board, opp_col, opponent_piece) and opp_col in valid_cols:
            blocking_cols.append(opp_col)

    if blocking_cols:
        chosen_block = blocking_cols[0]
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return HintResult(
            suggested_col=chosen_block,
            reason=f"إغلاق تهديد خطير! العمود {chosen_block} يمنع الخصم من الفوز في الخطوة القادمة.",
            score=500_000.0,
            nodes_explored=len(valid_cols) * 2,
            elapsed_ms=round(elapsed_ms, 2),
        )

    # 3. استخدام تقييم الحركات لاختيار أفضل حركة استراتيجية
    greedy_stats = choose_greedy_move(game, maximizing_for_piece=player_piece)
    best_col = greedy_stats.best_col
    center_col = COLS // 2

    if best_col == center_col:
        reason = f"السيطرة على المنتصف (العمود {best_col}) تزيد فرص تكوين سلاسل أفقية ورأسية وقطرية."
    else:
        reason = f"أفضل تقييم استراتيجي حالياً في العمود {best_col} لبناء تهديد أو تحسين ترتيب القطع."

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return HintResult(
        suggested_col=best_col,
        reason=reason,
        score=greedy_stats.best_score,
        nodes_explored=greedy_stats.nodes_explored,
        elapsed_ms=round(elapsed_ms, 2),
    )


if __name__ == "__main__":
    g = ConnectFourGame()
    g.drop_piece(3, HUMAN)
    g.drop_piece(2, AI)
    g.drop_piece(3, HUMAN)
    g.drop_piece(4, AI)
    g.drop_piece(3, HUMAN)  # هنا اللاعب البشري يهدد بـ 4 في العمود 3

    hint = get_hint(g, player_piece=HUMAN)
    greedy = choose_greedy_move(g, maximizing_for_piece=AI)

    print("Hint Col:", hint.suggested_col, "| Reason:", hint.reason)
    print("Greedy AI Col:", greedy.best_col, "| Nodes:", greedy.nodes_explored, "| Time (ms):", greedy.elapsed_ms)