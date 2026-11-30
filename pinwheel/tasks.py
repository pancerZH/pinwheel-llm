"""Program-generated reasoning problems with a difficulty knob, a worked solution, and a checker (stage 6).

track  variable tracking: a list of assignments and the value of one variable. Difficulty d: its value depends on a
       chain of d statements; d distractor statements are mixed in. The solution copies the chain backwards from the
       asked variable, then computes forwards.
mult   long multiplication of an n-digit by an m-digit number: one partial product per nonzero digit of the second
       number, then their running sum.
count  Countdown: reach the target from k numbers, each used exactly once, with + - * / (exact division, positive
       results). The solution is the steps, each combining two numbers on hand into one.

An item is a reading-QA item (pinwheel.qa) with a few more keys: task, target (the worked solution the SFT trains on),
and for count the numbers and the goal. check(item, text) says whether a model's text solves the item: for track
and mult only the final "Answer: N" counts, for count every step must be legal and end at the goal.

with_state(item) writes the solution with what is left after each step, so that when to stop can be read off the last
line instead of counted: for count the numbers on hand ("Left 3 8 2."), for mult the part of the second number not yet
multiplied ("Left 73000.", down to "Left 0."); the next partial product's multiplier is the lowest nonzero digit of it,
with its place.
"""

import random
import re
from collections import Counter
from string import ascii_lowercase

COUNT_RULE = "Use each number exactly once with + - * / to reach the target."


def track(d, rng):
    names = iter(rng.sample(ascii_lowercase, 2 * d))
    slots = ["chain"] * d + ["extra"] * d
    rng.shuffle(slots)
    value, text, order, program = {}, {}, [], []  # order: the chain's variables; program: all, as written
    for slot in slots:
        var = next(names)
        if slot == "chain":  # the chain starts with a number, then each link uses the one before
            src = order[-1] if order else None
            order.append(var)
        else:  # a distractor: a number, or any variable defined so far
            src = rng.choice(program) if program and rng.random() < 0.6 else None
        if src is None:
            value[var] = rng.randint(0, 9)
            text[var] = f"{var} = {value[var]}"
        else:
            op = "-" if value[src] > 0 and rng.random() < 0.5 else "+"
            k = rng.randint(1, min(9, value[src])) if op == "-" else rng.randint(1, 9)
            value[var] = value[src] + k if op == "+" else value[src] - k
            text[var] = f"{var} = {src} {op} {k}"
        program.append(var)
    back = " ".join(f"{text[v]}." for v in reversed(order))
    fwd = []
    for prev, var in zip(order, order[1:]):
        _, op, k = text[var].split(" = ")[1].split()
        fwd.append(f"{var} = {value[prev]} {op} {k} = {value[var]}.")
    target = " ".join([back, *fwd, f"Answer: {value[order[-1]]}"])
    return {"context": " ".join(f"{text[v]}." for v in program), "question": f"What is {order[-1]}?",
            "answers": [str(value[order[-1]])], "target": target}


def mult(n, m, rng):
    a = rng.randint(10 ** (n - 1), 10**n - 1)
    b = rng.randint(10 ** (m - 1), 10**m - 1)
    parts = [int(digit) * 10**i for i, digit in enumerate(reversed(str(b))) if digit != "0"]
    lines = [f"{a} * {p} = {a * p}." for p in parts]
    total = a * parts[0]
    for p in parts[1:]:
        lines.append(f"{total} + {a * p} = {total + a * p}.")
        total += a * p
    lines.append(f"Answer: {a * b}")
    return {"context": "", "question": f"What is {a} * {b}?", "answers": [str(a * b)], "target": " ".join(lines)}


def moves(nums):
    """Every legal step from a list of numbers: (i, j, step text, result), with nums[i] >= nums[j]."""
    out = []
    for i in range(len(nums)):
        for j in range(len(nums)):
            if i == j or nums[i] < nums[j] or (nums[i] == nums[j] and i > j):
                continue
            a, b = nums[i], nums[j]
            results = [("+", a + b), ("*", a * b)]
            if a > b:
                results.append(("-", a - b))
            if a % b == 0:
                results.append(("/", a // b))
            out += [(i, j, f"{a} {op} {b} = {c}.", c) for op, c in results]
    return out


def play(nums, rng):
    """Random legal steps until one number is left: (steps, that number)."""
    nums, steps = list(nums), []
    while len(nums) > 1:
        i, j, step, c = rng.choice(moves(nums))
        steps.append(step)
        nums = [x for t, x in enumerate(nums) if t not in (i, j)] + [c]
    return steps, nums[0]


def count(k, rng, lo=10, hi=200):
    while True:
        nums = [rng.randint(1, 25) for _ in range(k)]
        steps, goal = play(nums, rng)
        if lo <= goal <= hi:
            break
    return {"context": f"Numbers: {' '.join(map(str, nums))}. Target: {goal}.", "question": COUNT_RULE,
            "answers": [str(goal)], "target": " ".join(steps), "numbers": nums, "goal": goal}


def make(task, level, rng):
    """One item of `task` at difficulty `level` (track: d; mult: (n, m); count: k)."""
    if task == "track":
        it, subset = track(level, rng), f"track-{level:02d}"
    elif task == "mult":
        it, subset = mult(*level, rng), f"mult-{level[0]}x{level[1]}"
    else:
        it, subset = count(level, rng), f"count-{level}"
    return {"task": task, "subset": subset, **it}


ANSWER = re.compile(r"Answer: (\d+)\s*$")
STEP = re.compile(r"(\d+) ([-+*/]) (\d+) = (\d+)\.")
LEFT = re.compile(r"\s*Left( \d+)+\.")


def mult_solution(a, b, reverse=False):
    """a * b in the state format; with reverse, every number the solution computes (partial products, sums) is written
    lowest digit first, so each digit is written after the carry it needs. The answer is always in the usual order."""
    r = (lambda x: str(x)[::-1]) if reverse else str
    parts = [int(d) * 10**i for i, d in enumerate(reversed(str(b))) if d != "0"]
    lines, left = [], b
    for p in parts:
        left -= p
        lines.append(f"{a} * {p} = {r(a * p)}. Left {left}.")
    total = a * parts[0]
    for p in parts[1:]:
        lines.append(f"{r(total)} + {r(a * p)} = {r(total + a * p)}.")
        total += a * p
    return " ".join([*lines, f"Answer: {a * b}"])


def with_state(item, reverse=False):
    """The item with its solution written in the state format (see the module docstring); track is unchanged.
    reverse: mult's computed numbers lowest digit first (mult_solution)."""
    if item["task"] == "count":
        hand, lines = list(item["numbers"]), []
        for a, op, b, c in STEP.findall(item["target"]):
            hand.remove(int(a))
            hand.remove(int(b))
            hand.append(int(c))
            lines.append(f"{a} {op} {b} = {c}. Left {' '.join(map(str, hand))}.")
        return {**item, "target": " ".join(lines)}
    if item["task"] == "mult":
        a, b = map(int, item["question"].removeprefix("What is ").rstrip("?").split(" * "))
        return {**item, "target": mult_solution(a, b, reverse)}
    return item


def check(item, text):
    if item["task"] != "count":
        m = ANSWER.search(text)
        return bool(m) and m.group(1) == item["answers"][0]
    text = LEFT.sub("", text).strip()  # the state format's lists are notes: only the steps are checked
    steps = STEP.findall(text)
    if " ".join(f"{a} {op} {b} = {c}." for a, op, b, c in steps) != " ".join(text.split()):
        return False  # anything besides steps
    hand = Counter(item["numbers"])
    for a, op, b, c in steps:
        a, b, c = int(a), int(b), int(c)
        hand[a] -= 1
        hand[b] -= 1
        if hand[a] < 0 or hand[b] < 0:
            return False
        exact = {"+": a + b, "*": a * b, "-": a - b, "/": a // b if b and a % b == 0 else -1}[op]
        if exact <= 0 or exact != c:
            return False
        hand[c] += 1
    return +hand == Counter([item["goal"]])


def random_rate(item, n=2000, seed=0):
    """Share of n games of random legal steps that reach the goal: the chance a guesser solves it in one try."""
    rng = random.Random(seed)
    return sum(play(item["numbers"], rng)[1] == item["goal"] for _ in range(n)) / n
