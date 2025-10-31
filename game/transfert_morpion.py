import numpy as np

class MorpionGame:
    def __init__(self, board_rows=3, board_cols=4, win_length=3):
        self.board_rows = board_rows        # 行数
        self.board_cols = board_cols        # 列数
        self.win_length = win_length        # 连几子获胜
        self.board = np.zeros((board_rows, board_cols), dtype=int)
        self.current_player = 1             # 玩家1先手

    def clone(self):
        clone_game = MorpionGame(self.board_rows, self.board_cols, self.win_length)
        clone_game.board = self.board.copy()
        clone_game.current_player = self.current_player
        return clone_game

    def get_valid_moves(self):
        return [(i, j) for i in range(self.board_rows) for j in range(self.board_cols) if self.board[i, j] == 0]

    def make_move(self, move):
        i, j = move
        if self.board[i, j] != 0:
            raise ValueError("Invalid move!")
        self.board[i, j] = self.current_player
        self.current_player *= -1

    def check_winner(self):
        """
        棋盘方向：下和右为正方向 0代表不变 1代表向右移动 -1代表向左移动
            (1, 0)	下	        ↓ 
            (0, 1)	右	        →
            (1, 1)	右下对角线	↘
            (1, -1)	左下对角线	↙
        """
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)]  # 下、右、右下、左下
        """
            针对每个位置：
            (1, 0)	ligne向下加1 collonne不变	    (i,j) → (i+1,j) → (i+2,j)
            (0, 1)  ligne不变 collonne向右加1	    (i,j) → (i,j+1) → (i,j+2)
            (1, 1)  ligne向下加1 collonne向右加1    (i,j) → (i+1,j+1) → (i+2,j+2)
            (1, -1) ligne向下加1 collonne向左加1   (i,j) → (i+1,j-1) → (i+2,j-2)
        """
        for i in range(self.board_rows):
            for j in range(self.board_cols):
                player = self.board[i, j]
                if player == 0:
                    continue
                for dx, dy in directions:
                    count = 1
                    x, y = i + dx, j + dy
                    while 0 <= x < self.board_rows and 0 <= y < self.board_cols and self.board[x, y] == player:
                        count += 1
                        if count == self.win_length:
                            return player
                        x += dx
                        y += dy
        return 0

    def is_terminal(self):
        return self.check_winner() != 0 or np.all(self.board != 0)

    def print_board(self):
        symbols = {1: "X", -1: "O", 0: "."}
        for row in self.board:
            print(" ".join(symbols[cell] for cell in row))
        print()

    def get_canonical_form(self):
        return self.current_player * self.board

    def get_action_size(self):
        return self.board_rows * self.board_cols

    def get_flat_valid_moves(self):
        valid = np.zeros(self.get_action_size(), dtype=np.float32)
        for i, j in self.get_valid_moves():
            valid[i * self.board_cols + j] = 1
        return valid

    def get_flat_board(self):
        return self.board.flatten().astype(np.float32)

    def get_reward(self):
        winner = self.check_winner()
        if winner == 0 and self.is_terminal():
            return 0.2
        elif winner == self.current_player * -1:
            return 1.0
        elif winner == self.current_player:
            return -1.0
        return 0