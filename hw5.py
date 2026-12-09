#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report. Use the table and the text."
)

ANSWER_FORMAT = """
Return one JSON object with a "formula" string containing the numeric expression.
For a direct lookup use a numeric literal. Use original table values and verify
that each operand comes from the requested row and year. Check signs, units and
column alignment, including headers split over multiple lines. Use only numeric
literals, parentheses, +, -, *, /, ** and abs(). Use no commas. Preserve full
precision throughout. If you cannot express the calculation, return a JSON
object with a single numeric "answer" field instead.
"""


def _completion(llm: Any, system: str, user: str, *, optimize: bool = False) -> str:
    """Use the provided model with bounded generation and request time."""
    try:
        reply = llm.invoke(
            [("system", system), ("user", user)],
            timeout=18,
            max_tokens=4000 if optimize else 192,
            extra_body={"thinking": {"type": "enabled" if optimize else "disabled"}},
            **({"reasoning_effort": "low"} if optimize else {}),
        )
    except Exception:
        return ""
    return str(getattr(reply, "content", reply) or "")


def _decode_answer(reply: str) -> float | None:
    data = parse_json(reply)
    if "formula" in data:
        formula = data["formula"]
        # Bound AST size and arithmetic cost before calling the official calculator.
        if not isinstance(formula, str) or len(formula) > 240:
            return None
        if not re.fullmatch(r"[0-9eEabs+*/().\s-]+", formula):
            return None
        if formula.count("**") > 1:
            return None
        value = calc(formula)
    else:
        try:
            value = to_float(data.get("answer", reply.strip()))
        except (ValueError, OverflowError):
            return None
    return value if value is not None and math.isfinite(value) else None


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Ask for a formula and retry once when the reply cannot be evaluated."""
    question = item["report"] + "\n\nQUESTION: " + item["question"]
    prompt = instructions + "\n" + ANSWER_FORMAT
    value = _decode_answer(_completion(llm, prompt, question))
    if value is not None:
        return value
    return _decode_answer(_completion(
        llm, prompt, question + "\nReturn a valid JSON formula using the operands "
        "from this report, or provide a finite numeric answer if necessary."
    ))


_QUESTION_TYPES = (
    ("by how much", r"^by how much\b"),
    ("share", r"\bas a share of\b"),
    ("growth", r"\bthe growth\b"),
    ("change", r"\bthe change\b"),
    ("average", r"\bthe average\b"),
    ("ratio", r"\bthe ratio\b"),
)

_OPTIMIZER = """
Infer the equity desk's calculation convention for one question type from
labeled reports. Work out the operands from the tables and compare competing
formulas numerically with the desk answers across reports. Check the order of
years, sign, scaling, normalization, year intervals and zero or negative bases
when the evidence distinguishes them. A wrong analyst answer can also be a
cell lookup error. Do not infer a house rule to explain an isolated lookup error.
Use the correct analyst examples as controls. Preserve supported parts of the
current rule. Prefer the simplest convention supported across reports.
Return one JSON object {"rule": "..."} containing a short analyst-facing rule
with exact symbolic operations, operand definitions and output units. Use no
training identifiers, report-specific numbers or rounding requirements.
If the evidence does not justify a revision, return {"rule": ""}.
"""


def question_type(question: str) -> str:
    for kind, pattern in _QUESTION_TYPES:
        if re.search(pattern, question.lower()):
            return kind
    return "other"


def _by_type(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(question_type(row["question"]), []).append(row)
    return groups


def _unique_reports(rows: list[dict], limit: int, rng: random.Random) -> list[dict]:
    sampled = []
    reports = set()
    for row in rng.sample(rows, len(rows)):
        if row["report"] in reports:
            continue
        sampled.append(row)
        reports.add(row["report"])
        if len(sampled) == limit:
            break
    return sampled


def _propose_rule(llm_creative: Any, kind: str, rows: list[dict], old_rule: str,
                  round_number: int) -> str:
    rng = random.Random(f"{round_number}/{kind}")
    errors = [row for row in rows if not row["correct"] and row["model_answer"] is not None]
    if not errors:
        return old_rule
    evidence = _unique_reports(errors, 4, rng)
    control = [row for row in rows if row["correct"]]
    evidence += _unique_reports(control, 2, rng)
    prompt = (f"QUESTION TYPE: {kind}\nCURRENT RULE: {old_rule or '(none)'}\n\n"
              + "\n\n".join(mistake_text(row) for row in evidence))
    rule = parse_json(_completion(llm_creative, _OPTIMIZER, prompt, optimize=True)).get("rule")
    if isinstance(rule, str) and 0 < len(rule.strip()) <= 1200:
        return rule.strip()
    return old_rule


def _error_counts(rows: list[dict]) -> str:
    return json.dumps({kind: sum(not row["correct"] for row in group)
                       for kind, group in sorted(_by_type(rows).items())})


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Induce rules from learn and keep rewrites only after check improvement."""
    ### YOUR CODE HERE
    best = INITIAL_INSTRUCTIONS
    history: list[dict] = []
    rules: dict[str, str] = {}
    start = time.monotonic()
    round_cost = 2 * (len(learn) + len(check)) + len(_QUESTION_TYPES) + 1
    budget = min(MAX_CALLS, getattr(llm, "limit", MAX_CALLS))
    used = 2 * len(check)
    if not learn or not check or max_rounds < 1 or used + round_cost > budget:
        return best, history

    best_score, rows = score(llm, best, check)
    history.append({"round": 0, "check_score": best_score, "best_check_score": best_score,
                    "check_errors": _error_counts(rows), "kept": True,
                    "calls": llm.calls(), "seconds": round(time.monotonic() - start, 2),
                    "instructions": best})
    print(f"Initial check: {best_score:.1f}%", flush=True)
    learn_rows = None
    stalled = 0

    for round_number in range(1, min(max_rounds, MAX_ROUNDS) + 1):
        used = llm.calls()
        if best_score >= 98 or stalled >= 2 or used + round_cost > budget:
            break
        if time.monotonic() - start > 15 * 60:
            break
        if learn_rows is None:
            learn_score, learn_rows = score(llm, best, learn)
        groups = _by_type(learn_rows)
        with ThreadPoolExecutor(min(WORKERS, len(groups))) as pool:
            proposals = dict(zip(groups, pool.map(
                lambda kind: _propose_rule(
                    llm_creative, kind, groups[kind], rules.get(kind, ""), round_number),
                groups,
            )))

        updated = {kind: rule for kind, rule in proposals.items() if rule}
        candidate_score = None
        check_errors = ""
        candidate = best
        if updated != rules:
            lines = [f"- {kind}: {rule}" for kind, rule in sorted(updated.items())]
            candidate = INITIAL_INSTRUCTIONS + "\n\nDesk conventions:\n" + "\n".join(lines)
            candidate_score, candidate_rows = score(llm, candidate, check)
            check_errors = _error_counts(candidate_rows)

        kept = candidate_score is not None and candidate_score > best_score
        history.append({"round": round_number, "check_score": candidate_score,
                        "best_check_score": candidate_score if kept else best_score,
                        "check_errors": check_errors, "learn_score": learn_score,
                        "learn_errors": _error_counts(learn_rows), "kept": kept,
                        "calls": llm.calls(), "seconds": round(time.monotonic() - start, 2),
                        "instructions": candidate})
        print(f"Round {round_number}: learn {learn_score:.1f}%, "
              f"candidate check {candidate_score}, kept {kept}", flush=True)
        if kept:
            best, best_score, rules = candidate, candidate_score, updated
            learn_rows = None
            stalled = 0
        else:
            stalled += 1

    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
