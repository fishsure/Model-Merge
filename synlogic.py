import ast
import inspect
import math
import operator
import re
import sys
from collections import Counter
from functools import lru_cache

from registry import VENDOR

VERIFIERS = VENDOR / "SynLogic"
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def arithmetic(expression):
    """Evaluate puzzle arithmetic with bounded literals and operators."""
    if len(expression) > 2000:
        raise ValueError("Expression too long")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 12 or abs(left) > 10**6):
                raise ValueError("Exponent out of range")
            value = OPS[type(node.op)](left, right)
        else:
            raise ValueError("Unsupported expression")
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or abs(value) > 10**16
        ):
            raise ValueError("Number out of range")
        return value

    node = ast.parse(expression, mode="eval").body
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq)
    ):
        return math.isclose(
            visit(node.left), visit(node.comparators[0]), rel_tol=0, abs_tol=1e-10
        )
    return visit(node)


def mathador_score(game, response, verifier):
    expression = verifier.extract_answer(response)
    if not expression or not re.fullmatch(r"[0-9\s()+*/%-]+", expression):
        return False
    if "**" in expression or "//" in expression:
        return False
    allowed = set(game.metadata["operators"]) | set("()")
    if any(
        character not in allowed for character in re.sub(r"[0-9\s]", "", expression)
    ):
        return False
    if Counter(re.findall(r"[0-9]+", expression)) != Counter(
        map(str, game.metadata["numbers"])
    ):
        return False
    try:
        result = arithmetic(expression)
        return math.isclose(result, game.metadata["result"], rel_tol=0, abs_tol=1e-10)
    except (ValueError, TypeError, SyntaxError, ArithmeticError, RecursionError):
        return False


@lru_cache(maxsize=1)
def verifier_map():
    sys.path.insert(0, str(VERIFIERS))
    from base.data import Data
    from task2verifier import verifier_classes

    for task in ("arrow_maze", "cipher", "goods_exchange", "arc_agi", "zebra_puzzle"):
        inspect.getmodule(verifier_classes[task]).eval = ast.literal_eval
    for task in ("math_path", "mathador"):
        inspect.getmodule(verifier_classes[task]).eval = arithmetic
    for cls in set(verifier_classes.values()):
        inspect.getmodule(cls).print = lambda *args, **kwargs: None
    return Data, verifier_classes


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    Data, classes = verifier_map()
    text = solution_str.rsplit("</think>", 1)[-1].strip()
    tagged = re.search(r"<answer>(.*?)</answer>\s*$", text, re.DOTALL)
    if tagged:
        text = tagged.group(1).strip()
    game = Data.from_json_str(ground_truth)
    verifier = classes[data_source.removeprefix("synlogic_hard/")]()
    try:
        valid = (
            mathador_score(game, text, verifier)
            if data_source.endswith("/mathador")
            else verifier.verify(game, text)
        )
        correct = float(bool(valid))
    except (
        ArithmeticError,
        ValueError,
        TypeError,
        SyntaxError,
        IndexError,
        KeyError,
        AttributeError,
        RecursionError,
    ):
        correct = 0.0
    return {"score": correct, "acc": correct}


REVISION = "bb4297b82b9c28ef39249f48386cefd5e856618a"
