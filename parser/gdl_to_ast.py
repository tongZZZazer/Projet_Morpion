from lark import Lark, Transformer

# -------------------------------------
# 上半部分：解析器、AST 构造、分类器函数
# -------------------------------------

# 更强健的 GDL s-expression 语法
gdl_grammar = """
    start: expr+

    expr: "(" expr_content ")"
    expr_content: atom_or_expr+

    atom_or_expr: atom
                | expr

    atom: SYMBOL | INT

    SYMBOL: /[a-zA-Z0-9_?<=+*\\/\\-]+/
    INT: /[0-9]+/

    %import common.WS
    %ignore WS
"""


class GDLTransformer(Transformer):
    def SYMBOL(self, token):
        return str(token)
    def INT(self, token):
        return int(token)
    def atom(self, token):
        return token[0]
    def atom_or_expr(self, token):
        return token[0]
    def expr_content(self, items):
        return items
    def expr(self, items):
        return items[0]
    def start(self, items):
        return items

parser = Lark(gdl_grammar, start='start', parser='lalr', transformer=GDLTransformer())

# 加载 GDL 文件并去除注释
with open("tictactoe.gdl", "r") as file:
    gdl_code = file.read()
gdl_code = "\n".join(line for line in gdl_code.splitlines() if not line.strip().startswith(";"))

# 解析
ast = parser.parse(gdl_code)

# 显示前5条规则
from pprint import pprint
#pprint(ast[:5])
#pprint(ast)  # 打印全部规则



#添加分类器函数
def classify_gdl_ast(ast):
    categories = {
        "role": [],
        "init": [],
        "next": [],
        "legal": [],
        "goal": [],
        "terminal": [],
        "rule": [],  # 所有 <= 规则
        "other": []
    }

    for expr in ast:
        if not isinstance(expr, list) or len(expr) == 0:
            continue

        head = expr[0]

        if head == "role":
            categories["role"].append(expr)
        elif head == "init":
            categories["init"].append(expr)
        elif head == "<=":
            body = expr[1]
            if isinstance(body, list):
                if body[0] == "next":
                    categories["next"].append(expr)
                elif body[0] == "legal":
                    categories["legal"].append(expr)
                elif body[0] == "goal":
                    categories["goal"].append(expr)
                elif body[0] == "terminal":
                    categories["terminal"].append(expr)
                else:
                    categories["rule"].append(expr)
            else:
                categories["rule"].append(expr)
        else:
            categories["other"].append(expr)

    return categories

def translate_rule_to_natural_language(rule):
    """Translate specific GDL rules to human-readable strategy descriptions."""
    if not isinstance(rule, list) or len(rule) < 2:
        return "Règle inconnue ou vide."

    head = rule[1] if rule[0] == "<=" else rule[0]

    # Translate 'row', 'column', 'diagonal' definitions
    if rule[0] == "<=" and head[0] == "row":
        return f"Si toutes les cellules de la ligne {head[1]} sont occupées par {head[2]}, alors il y a une ligne gagnante."
    elif rule[0] == "<=" and head[0] == "column":
        return f"Si toutes les cellules de la colonne {head[1]} sont occupées par {head[2]}, alors il y a une colonne gagnante."
    elif rule[0] == "<=" and head[0] == "diagonal":
        return f"Si toutes les cellules de la diagonale sont occupées par {head[1]}, alors il y a une diagonale gagnante."
    elif rule[0] == "<=" and head[0] == "line":
        return f"Un joueur gagne s'il forme une ligne avec trois de ses marques alignées horizontalement, verticalement ou en diagonale."
    elif rule[0] == "<=" and head[0] == "goal":
        player = head[1]
        score = head[2]
        if rule[2][0] == "line":
            return f"{player} reçoit {score} points s'il forme une ligne gagnante."
        elif rule[2][0] == "not" and score == "50":
            return f"{player} reçoit 50 points en cas d'égalité (aucun joueur n'a gagné et le plateau est plein)."
        elif score == "0":
            return f"{player} reçoit 0 point si l'adversaire forme une ligne gagnante."
    elif rule[0] == "<=" and head == "terminal":
        if rule[1][0] == "line":
            return f"La partie se termine si {rule[1][1]} forme une ligne gagnante."
        elif rule[1][0] == "not" and rule[1][1] == "open":
            return "La partie se termine si toutes les cellules sont remplies sans gagnant (égalité)."
    return "Règle détectée mais sans traduction définie."

# 在解析完 AST 后使用分类器并输出：
# AST 已成功解析
ast = parser.parse(gdl_code)

# 使用分类器
classified_ast = classify_gdl_ast(ast)

# 打印结果
from pprint import pprint
for key, rules in classified_ast.items():
    print(f"\n===== {key.upper()} ({len(rules)} items) =====")
    for rule in rules:
        pprint(rule)
        print("-" * 50)


# 1. 解析 GDL 并生成 AST
ast = parser.parse(gdl_code)

# 2. 分类 GDL AST
classified_ast = classify_gdl_ast(ast)

# 3. 翻译为自然语言（翻译模块我已经写好了）
translated = []
for rule in classified_ast["rule"] + classified_ast["goal"] + classified_ast["terminal"]:
    explanation = translate_rule_to_natural_language(rule)
    translated.append(explanation)

from pprint import pprint
for rule, comment in zip(classified_ast["rule"] + classified_ast["goal"] + classified_ast["terminal"], translated):
    pprint(rule)
    print("→", comment)
    print("─" * 50)
