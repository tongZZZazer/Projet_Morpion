import re
import os

"""
    从保存的GDL文件中提取棋盘信息 包括行数、列数和胜利连线长度
"""

def extract_board_info_from_gdl(gdl_path="tictactoe.gdl"):
    if not os.path.exists(gdl_path):
        raise FileNotFoundError(f"GDL file not found at path: {gdl_path}")

    with open(gdl_path, "r", encoding="utf-8") as f:
        gdl_code = f.read()

    # 提取所有初始 cell 格子坐标
    """
    例如：
        (init (cell 1 1 b))
        (init (cell 1 2 b))
        (init (cell 2 3 b))
    """
    cell_inits = re.findall(r"\(init\s+\(cell\s+(\d+)\s+(\d+)\s+[^\)]+\)\)", gdl_code)
    if not cell_inits:
        raise ValueError("No (init (cell i j ...)) entries found in GDL.")

    # 提取棋盘行数和列数 也就是取所有格子的最大行号和列号
    rows = max(int(i) for i, _ in cell_inits)
    cols = max(int(j) for _, j in cell_inits)

    # 提取连线定义规则中 cell 的个数（用来推断 win_length）
    # 例如: (<= (row ?m ?x) (true (cell ?m 1 ?x)) (true (cell ?m 2 ?x)) (true (cell ?m 3 ?x)))
    """
    例如：
        (<= (row ?m ?x)
        (true (cell ?m 1 ?x))
        (true (cell ?m 2 ?x))
        (true (cell ?m 3 ?x)))
    """
    win_patterns = re.findall(r"\(<=\s+\(\w+\s+\??[a-zA-Z]+\)\s+((?:\s*\(true\s+\(cell[^\)]+\)\))+)", gdl_code)
    max_win_length = 0
    for pattern in win_patterns:
        cells = re.findall(r"\(true\s+\(cell\s+[^\)]+\)\)", pattern)
        max_win_length = max(max_win_length, len(cells), max_win_length)

    return {
        "rows": rows,
        "cols": cols,
        "win_length": max_win_length
    }

# 执行主函数
if __name__ == "__main__":
    info = extract_board_info_from_gdl("tictactoe.gdl")
    print("从 GDL 中提取的游戏参数：")
    print(f"棋盘行数: {info['rows']}")
    print(f"棋盘列数: {info['cols']}")
    print(f"胜利连线长度: {info['win_length']}")
