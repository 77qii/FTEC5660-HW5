# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Workflow

![Agent workflow from learn and check through final test](figures/workflow.svg)

The runner first scores the initial instructions on check. The analyst uses the supplied DeepSeek model to write a numeric expression from the report, evaluates it with `calc()`, and retries once if the response cannot be evaluated. Each round scores the retained instructions on learn and groups errors by question type. For each type with a numeric mistake, the optimizer sees up to four errors from distinct reports and up to two correct controls. It compares competing formulas against the desk’s numbers and writes a general rule. The loop assembles the rules into a candidate and keeps it only if check accuracy rises. It reuses the learn scores when a candidate is rejected. The loop stops at 98% check accuracy, after two rounds without improvement, or when it reaches the round, call or elapsed-time guard. The runner then evaluates the retained instructions on test.

### Results

![Check accuracy by optimization round](figures/check-accuracy.svg)

The unmodified starter scored **55/100 (55%)** on public test in 100 model calls and about 18 seconds. Round 0 in the chart uses the new analyst's calculator-based answer path with the original instructions. Its check score is measured on a different split from the starter's test score.

| Round | Candidate check | Retained check | Accepted | Cumulative optimization calls |
| --- | ---: | ---: | --- | ---: |
| 0 (initial) | 34% | 34% | Starting point | 102 |
| 1 | 85% | 85% | Yes | 286 |
| 2 | 98% | 98% | Yes | 468 |

The retained instructions scored **100/100 (100%)** on public test. The full run used 468 model calls for optimization and 100 for testing and took 48.14 seconds in a clean local clone. Using provider-reported input, cached-input and output tokens at published off-peak rates, the final run cost an estimated **US$0.055**. The unmodified starter cost approximately **US$0.027**. These figures are estimates from token usage. The runner requested the required legacy model identifier, `deepseek-v4-flash`. DeepSeek reports that it serves this identifier through its current Flash model. [DeepSeek model naming and pricing](https://api-docs.deepseek.com/quick_start/pricing/)

An independent learn/check development run scored 33%, 87% and 99% over the same three checkpoints. For the submitted run, round 1 resolved all check errors in change, growth and share, while the “by how much” group fell from 13/15 to 0/15. Round 2 recovered to 14/15 in that group, with the other remaining check error in share. This is one reason to inspect per-type errors alongside the aggregate acceptance score. [Round history](history.csv)

### What the optimizer learned

| Question type | Convention in the retained instructions |
| --- | --- |
| Change | Signed percentage change, with the starting value as the denominator |
| Growth | Compound annual growth, with the fiscal-year difference in the exponent and the rate expressed as a percent |
| Share | Ending share minus starting share, multiplied by 100 to give percentage points |
| By how much | A directional difference expressed as a positive magnitude in the original table units |

The optimizer left average and ratio to the analyst's default interpretation. The explicit year order and signs in the learned formulas are consistent with the inferred conventions. The CAGR rule incorrectly uses “percentage points” as a synonym for percent, while its formula gives the intended numeric percent. The directional magnitude rule assumes the question's stated direction agrees with the table. If it disagrees, the subtraction and the instruction to return a positive magnitude can conflict. The growth rule also leaves zero or negative bases unspecified. The retained rules contain no rounding directive, and the calculator path uses full precision. [Retained instructions](best_instructions.txt)

### Error analysis

All 100 questions in the original public test were answered correctly under the official tolerance, so there is no test-set error to analyze. [Per-question test results](results.csv)

A separate supplemental check-set evaluation used the saved instructions and the final analyst without running the optimizer. It scored **100/100 (100%)** in 100 model calls and 5.32 seconds, so it yielded no substitute error case. The original round 2 score remains **98/100**, with one error in “by how much” and one in share. That run recorded counts by question type, so the original failed question IDs and predictions cannot be recovered from its artifacts. The supplemental predictions were saved for inspection and were not used to update the instructions. [Supplemental check predictions](supplemental_check_results.csv) · [Original round history](history.csv)

The change from 98/100 to 100/100 on the same check set shows that errors were not reproducible across these runs. The records cannot identify whether either original error came from a row or year lookup, an interpretation of the desk rule, or another cause. A future run could retain the selected operands and formula alongside each prediction. This would help identify when to verify table cells before applying a desk-specific rule. The same verification could be used on an unseen desk while leaving its conventions to be learned from its own examples.

### Reflection — Best Practices for Human-AI Collaboration

I would give an AI agent room to choose how it works while keeping the purpose and the evidence for success under human control. In this assignment, the optimizer can propose a formula that I would not have thought to try. The human still decides what counts as a fair comparison, which data the optimizer can see, and what level of uncertainty is acceptable. A held-out check set makes that division concrete. A proposal can be clear, confident and mathematically plausible, yet it earns a place in the instructions only through measured improvement.

There is also a difference between learning a convention and getting a number right. A question about growth can have several defensible interpretations, and different desks can use different ones. A model that learns the local convention should be able to state it clearly enough for someone else to recompute the result. The same person should also be able to ask whether that convention serves the reader. For example, an analyst may need to tell a colleague that a reported growth figure is annualized, even if everyone at the desk already knows the convention. The agent can learn the convention from examples. Deciding when it needs to be disclosed requires judgment about the audience.

I would use AI to widen the set of ideas I consider. If an optimizer suggests several interpretations of a question, I can write them out and calculate how they behave when the starting value is negative, when the ending value is close to zero, or when the period spans several years. Those examples can show where superficially similar rules diverge. Working out one case by hand before reading the model's explanation is a habit I would keep. It gives me a point of comparison and makes it easier to notice when a fluent explanation skips the hardest step.

The separation between generating a formula and calculating it also changes what I can inspect. A bare number leaves me guessing whether the model chose the wrong row or did the right arithmetic on the wrong input. An explicit expression gives me something I can trace. Even an expression that evaluates cleanly can misread a column, so the original report still matters. For a consequential result, I would ask another reader to reproduce it from the source before relying on it.

I would judge this partnership partly by what I can do after the agent has finished. If I can explain the chosen rule, identify where it might fail and design a stronger evaluation, the agent has helped me build a skill I can use again. I want the time saved on repeated calculations to go toward those decisions, especially toward questions the original evaluation did not anticipate.
