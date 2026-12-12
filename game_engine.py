import copy

ROWS = 6
COLS = 7

EMPTY = 0
HUMAN = 1   # اللاعب البشري
AI = 2      # الذكاء الاصطناعي


class ConnectFourGame:
    def __init__(self):
        self.board = self.create_board()
        self.current_turn = HUMAN
        self.game_over = False
        self.winner = None  # None, HUMAN, AI, or "DRAW"

    @staticmethod
    def create_board():
        return [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]

    def reset(self):
        self.board = self.create_board()
        self.current_turn = HUMAN
        self.game_over = False
        self.winner = None

    def clone_board(self, board=None):
        target = self.board if board is None else board
        return copy.deepcopy(target)

    def get_valid_locations(self, board=None):
        target = self.board if board is None else board
        return [col for col in range(COLS) if target[0][col] == EMPTY]

    def is_valid_location(self, col, board=None):
        target = self.board if board is None else board
        return 0 <= col < COLS and target[0][col] == EMPTY

    def get_next_open_row(self, col, board=None):
        target = self.board if board is None else board
        for r in range(ROWS - 1, -1, -1):
            if target[r][col] == EMPTY:
                return r
        return -1

    def drop_piece(self, col, piece, board=None):
        """ينفذ حركة إسقاط قطعة في عمود معين. يرجع (row, col) إذا نجحت أو None إذا العمود ممتلئ."""
        target = self.board if board is None else board
        if not self.is_valid_location(col, target):
            return None
        row = self.get_next_open_row(col, target)
        target[row][col] = piece
        return (row, col)

    def is_board_full(self, board=None):
        target = self.board if board is None else board
        return len(self.get_valid_locations(target)) == 0

    def check_win(self, piece, board=None):
        """يتحقق هل اللاعب (piece) كسب 4 قطع متصلة ويرجع قائمة إحداثياتها لتلوينها في الواجهة."""
        target = self.board if board is None else board

        # أفقي (Horizontal)
        for r in range(ROWS):
            for c in range(COLS - 3):
                if all(target[r][c + i] == piece for i in range(4)):
                    return [(r, c + i) for i in range(4)]

        # رأسي (Vertical)
        for r in range(ROWS - 3):
            for c in range(COLS):
                if all(target[r + i][c] == piece for i in range(4)):
                    return [(r + i, c) for i in range(4)]

        # قطري صاعد (Positive Diagonal /)
        for r in range(3, ROWS):
            for c in range(COLS - 3):
                if all(target[r - i][c + i] == piece for i in range(4)):
                    return [(r - i, c + i) for i in range(4)]

        # قطري هابط (Negative Diagonal \)
        for r in range(ROWS - 3):
            for c in range(COLS - 3):
                if all(target[r + i][c + i] == piece for i in range(4)):
                    return [(r + i, c + i) for i in range(4)]

        return None

    def update_game_state(self, last_piece):
        winning_cells = self.check_win(last_piece)
        if winning_cells:
            self.game_over = True
            self.winner = last_piece
            return winning_cells
        if self.is_board_full():
            self.game_over = True
            self.winner = "DRAW"
            return []
        self.current_turn = AI if self.current_turn == HUMAN else HUMAN
        return None

    def print_board(self):
        """طباعة اللوحة في الـ Terminal لاختبار المنطق سريعاً."""
        symbols = {EMPTY: ".", HUMAN: "X", AI: "O"}
        print("\n" + " ".join(str(c) for c in range(COLS)))
        print("-" * (COLS * 2 - 1))
        for r in range(ROWS):
            print(" ".join(symbols[self.board[r][c]] for c in range(COLS)))
        print()


if __name__ == "__main__":
    # تجربة سريعة في الـ Console للتأكد من عمل قواعد اللعبة
    game = ConnectFourGame()
    while not game.game_over:
        game.print_board()
        player_label = "Human (X)" if game.current_turn == HUMAN else "AI (O)"
        try:
            col = int(input(f"{player_label} - Choose column (0-{COLS - 1}): "))
        except ValueError:
            print("من فضلك أدخل رقم عمود صحيح.")
            continue

        move = game.drop_piece(col, game.current_turn)
        if move is None:
            print("العمود ممتلئ أو غير صحيح، جرّب عموداً آخر.")
            continue

        win_cells = game.update_game_state(game.current_turn)
        if game.game_over:
            game.print_board()
            if game.winner == "DRAW":
                print("انتهت اللعبة بالتعادل!")
            else:
                winner_name = "Human (X)" if game.winner == HUMAN else "AI (O)"
                print(f"الفائز هو: {winner_name}!")
                print("إحداثيات الفوز:", win_cells)