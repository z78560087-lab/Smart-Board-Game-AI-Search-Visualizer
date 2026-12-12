import pygame

from game_engine import AI, COLS, EMPTY, HUMAN, ROWS, ConnectFourGame
from minimax_ai import SearchStats, choose_move
from secondary_ai import HintResult, choose_greedy_move, get_hint

# أبعاد النافذة واللوحة
SQUARE_SIZE = 85
RADIUS = SQUARE_SIZE // 2 - 7
BOARD_WIDTH = COLS * SQUARE_SIZE
BOARD_HEIGHT = (ROWS + 1) * SQUARE_SIZE  # صف علوي لمعاينة القطعة قبل إسقاطها
PANEL_WIDTH = 340
WIDTH = BOARD_WIDTH + PANEL_WIDTH
HEIGHT = BOARD_HEIGHT

# لوحة الألوان
BG_COLOR = (18, 22, 31)
PANEL_COLOR = (27, 33, 46)
BOARD_COLOR = (28, 78, 168)
EMPTY_SLOT_COLOR = BG_COLOR
HUMAN_COLOR = (239, 68, 68)      # أحمر
AI_COLOR = (250, 204, 21)        # أصفر
HINT_COLOR = (34, 197, 94)       # أخضر لتوضيح التلميح
WIN_HIGHLIGHT = (56, 189, 248)   # أزرق سماوي لتمييز خط الفوز
TEXT_PRIMARY = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
BTN_COLOR = (51, 65, 85)
BTN_HOVER = (71, 85, 105)
BTN_ACCENT = (37, 99, 235)
BORDER_COLOR = (51, 65, 85)

ALGO_MODES = ["ALPHABETA", "MINIMAX", "GREEDY"]
DEPTH_MODES = [2, 4, 5]


class Button:
    def __init__(self, rect: pygame.Rect, label: str, accent: bool = False):
        self.rect = rect
        self.label = label
        self.accent = accent

    def draw(self, screen: pygame.Surface, font: pygame.font.Font, mouse_pos: tuple[int, int]):
        hovered = self.rect.collidepoint(mouse_pos)
        if self.accent:
            fill = BTN_HOVER if hovered else BTN_ACCENT
        else:
            fill = BTN_HOVER if hovered else BTN_COLOR

        pygame.draw.rect(screen, fill, self.rect, border_radius=8)
        pygame.draw.rect(screen, BORDER_COLOR, self.rect, width=1, border_radius=8)

        text_surf = font.render(self.label, True, TEXT_PRIMARY)
        text_rect = text_surf.get_rect(center=self.rect.center)
        screen.blit(text_surf, text_rect)

    def is_clicked(self, pos: tuple[int, int]) -> bool:
        return self.rect.collidepoint(pos)


class ConnectFourGUI:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Smart Board Game AI & Search Visualizer")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.SysFont("arial", 22, bold=True)
        self.font_body = pygame.font.SysFont("arial", 16)
        self.font_small = pygame.font.SysFont("arial", 14)
        self.font_status = pygame.font.SysFont("arial", 18, bold=True)

        self.game = ConnectFourGame()
        self.algo_idx = 0
        self.depth_idx = 1  # افتراضياً Depth = 4
        self.last_stats: SearchStats | None = None
        self.hint_result: HintResult | None = None
        self.winning_cells: list[tuple[int, int]] = []
        self.hover_col: int | None = None

        self._init_buttons()

    def _init_buttons(self):
        panel_x = BOARD_WIDTH + 20
        btn_w = PANEL_WIDTH - 40
        btn_h = 38
        gap = 10
        start_y = HEIGHT - (btn_h * 4 + gap * 3 + 20)

        self.btn_algo = Button(pygame.Rect(panel_x, start_y, btn_w, btn_h), "", accent=True)
        self.btn_depth = Button(pygame.Rect(panel_x, start_y + (btn_h + gap), btn_w, btn_h), "")
        self.btn_hint = Button(pygame.Rect(panel_x, start_y + 2 * (btn_h + gap), btn_w, btn_h), "Get AI Hint")
        self.btn_restart = Button(pygame.Rect(panel_x, start_y + 3 * (btn_h + gap), btn_w, btn_h), "Restart Game")

    @property
    def current_algo(self) -> str:
        return ALGO_MODES[self.algo_idx]

    @property
    def current_depth(self) -> int:
        return DEPTH_MODES[self.depth_idx]

    def reset_match(self):
        self.game.reset()
        self.last_stats = None
        self.hint_result = None
        self.winning_cells = []

    def _compute_ai_move(self) -> SearchStats:
        algo = self.current_algo
        if algo == "ALPHABETA":
            return choose_move(self.game, depth=self.current_depth, use_alpha_beta=True, maximizing_for_piece=AI)
        elif algo == "MINIMAX":
            return choose_move(self.game, depth=self.current_depth, use_alpha_beta=False, maximizing_for_piece=AI)
        else:
            return choose_greedy_move(self.game, maximizing_for_piece=AI)

    def _apply_move(self, col: int, piece: int):
        placed = self.game.drop_piece(col, piece)
        if placed is None:
            return
        self.hint_result = None
        state_result = self.game.update_game_state(piece)
        if isinstance(state_result, list):
            self.winning_cells = state_result

    def _draw_board(self):
        pygame.draw.rect(self.screen, BG_COLOR, (0, 0, BOARD_WIDTH, HEIGHT))

        # معاينة قطعة اللاعب في الصف العلوي
        if not self.game.game_over and self.game.current_turn == HUMAN and self.hover_col is not None:
            if self.game.is_valid_location(self.hover_col):
                cx = self.hover_col * SQUARE_SIZE + SQUARE_SIZE // 2
                cy = SQUARE_SIZE // 2
                pygame.draw.circle(self.screen, HUMAN_COLOR, (cx, cy), RADIUS)

        # رسم إطار اللوحة والفتحات
        pygame.draw.rect(
            self.screen,
            BOARD_COLOR,
            (0, SQUARE_SIZE, BOARD_WIDTH, ROWS * SQUARE_SIZE),
            border_radius=12,
        )

        win_set = set(self.winning_cells)
        for r in range(ROWS):
            for c in range(COLS):
                cx = c * SQUARE_SIZE + SQUARE_SIZE // 2
                cy = (r + 1) * SQUARE_SIZE + SQUARE_SIZE // 2
                cell = self.game.board[r][c]

                if cell == EMPTY:
                    color = EMPTY_SLOT_COLOR
                elif cell == HUMAN:
                    color = HUMAN_COLOR
                else:
                    color = AI_COLOR

                pygame.draw.circle(self.screen, color, (cx, cy), RADIUS)

                if (r, c) in win_set:
                    pygame.draw.circle(self.screen, WIN_HIGHLIGHT, (cx, cy), RADIUS + 3, width=4)

        # تمييز العمود المقترح من التلميح (Hint)
        if self.hint_result and self.hint_result.suggested_col is not None and not self.game.game_over:
            h_col = self.hint_result.suggested_col
            hx = h_col * SQUARE_SIZE + SQUARE_SIZE // 2
            hy = SQUARE_SIZE // 2
            pygame.draw.circle(self.screen, HINT_COLOR, (hx, hy), RADIUS // 2)
            pygame.draw.rect(
                self.screen,
                HINT_COLOR,
                (h_col * SQUARE_SIZE + 4, SQUARE_SIZE + 4, SQUARE_SIZE - 8, ROWS * SQUARE_SIZE - 8),
                width=2,
                border_radius=8,
            )

    def _draw_wrapped_text(self, text: str, x: int, y: int, max_width: int, font: pygame.font.Font, color) -> int:
        words = text.split(" ")
        lines: list[str] = []
        current_line = ""

        for word in words:
            test_line = f"{current_line} {word}".strip()
            if font.size(test_line)[0] <= max_width:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        if current_line:
            lines.append(current_line)

        curr_y = y
        for line in lines:
            surf = font.render(line, True, color)
            self.screen.blit(surf, (x, curr_y))
            curr_y += font.get_linesize() + 2
        return curr_y

    def _draw_panel(self, mouse_pos: tuple[int, int]):
        pygame.draw.rect(self.screen, PANEL_COLOR, (BOARD_WIDTH, 0, PANEL_WIDTH, HEIGHT))
        pygame.draw.line(self.screen, BORDER_COLOR, (BOARD_WIDTH, 0), (BOARD_WIDTH, HEIGHT), width=2)

        x = BOARD_WIDTH + 20
        y = 18
        max_w = PANEL_WIDTH - 40

        self.screen.blit(self.font_title.render("AI Search Visualizer", True, TEXT_PRIMARY), (x, y))
        y += 32

        # حالة اللعبة الحالية
        if self.game.game_over:
            if self.game.winner == HUMAN:
                status_str = "Result: Human Wins!"
                status_col = HINT_COLOR
            elif self.game.winner == AI:
                status_str = "Result: AI Wins!"
                status_col = AI_COLOR
            else:
                status_str = "Result: Draw!"
                status_col = TEXT_PRIMARY
        else:
            status_str = "Turn: Human (Red)" if self.game.current_turn == HUMAN else "Turn: AI Thinking..."
            status_col = HUMAN_COLOR if self.game.current_turn == HUMAN else AI_COLOR

        self.screen.blit(self.font_status.render(status_str, True, status_col), (x, y))
        y += 30

        # إحصائيات آخر قرار للذكاء الاصطناعي
        if self.last_stats:
            stats_lines = [
                f"Algorithm: {self.last_stats.algorithm_name}",
                f"Best Col: {self.last_stats.best_col} | Score: {self.last_stats.best_score}",
                f"Nodes Explored: {self.last_stats.nodes_explored:,}",
                f"Decision Time: {self.last_stats.elapsed_ms} ms",
            ]
            for line in stats_lines:
                self.screen.blit(self.font_small.render(line, True, TEXT_PRIMARY), (x, y))
                y += 20

            # عرض تقييم الأعمدة المتاحة
            if self.last_stats.column_scores:
                y += 4
                self.screen.blit(self.font_small.render("Column Scores:", True, TEXT_MUTED), (x, y))
                y += 18
                scores_str = ", ".join(f"C{c}:{v}" for c, v in sorted(self.last_stats.column_scores.items()))
                y = self._draw_wrapped_text(scores_str, x, y, max_w, self.font_small, TEXT_MUTED)
        else:
            y = self._draw_wrapped_text(
                "Click a column on the board to play. AI stats will appear after its move.",
                x,
                y,
                max_w,
                self.font_small,
                TEXT_MUTED,
            )

        # عرض التلميح (Hint) إن وجد
        if self.hint_result and self.hint_result.suggested_col is not None:
            y += 8
            hint_header = f"Hint -> Col {self.hint_result.suggested_col} (Score: {self.hint_result.score})"
            self.screen.blit(self.font_small.render(hint_header, True, HINT_COLOR), (x, y))
            y += 18
            y = self._draw_wrapped_text(self.hint_result.reason, x, y, max_w, self.font_small, TEXT_PRIMARY)

        # تحديث نصوص الأزرار ورسمها
        self.btn_algo.label = f"Algo: {self.current_algo}"
        self.btn_depth.label = f"Search Depth: {self.current_depth}"

        for btn in (self.btn_algo, self.btn_depth, self.btn_hint, self.btn_restart):
            btn.draw(self.screen, self.font_body, mouse_pos)

    def run(self):
        running = True
        while running:
            mouse_pos = pygame.mouse.get_pos()
            self.hover_col = mouse_pos[0] // SQUARE_SIZE if mouse_pos[0] < BOARD_WIDTH else None

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if self.btn_algo.is_clicked(mouse_pos):
                        self.algo_idx = (self.algo_idx + 1) % len(ALGO_MODES)
                    elif self.btn_depth.is_clicked(mouse_pos):
                        self.depth_idx = (self.depth_idx + 1) % len(DEPTH_MODES)
                    elif self.btn_hint.is_clicked(mouse_pos):
                        if not self.game.game_over and self.game.current_turn == HUMAN:
                            self.hint_result = get_hint(self.game, player_piece=HUMAN)
                    elif self.btn_restart.is_clicked(mouse_pos):
                        self.reset_match()
                    elif not self.game.game_over and self.game.current_turn == HUMAN:
                        if mouse_pos[0] < BOARD_WIDTH:
                            col = mouse_pos[0] // SQUARE_SIZE
                            if self.game.is_valid_location(col):
                                self._apply_move(col, HUMAN)

            # دور الذكاء الاصطناعي تلقائياً بعد حركة اللاعب
            if running and not self.game.game_over and self.game.current_turn == AI:
                self._draw_board()
                self._draw_panel(mouse_pos)
                pygame.display.flip()

                stats = self._compute_ai_move()
                self.last_stats = stats
                if stats.best_col is not None:
                    self._apply_move(stats.best_col, AI)

            self._draw_board()
            self._draw_panel(mouse_pos)
            pygame.display.flip()
            self.clock.tick(30)

        pygame.quit()


if __name__ == "__main__":
    ConnectFourGUI().run()