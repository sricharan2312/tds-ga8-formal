"""Formal constraint & optimization model for Meridian Logistics (instance FG-F6E8F9F716).

Reconciles the brief against the stale snapshot:
- Section A: Line capacity <= 4 jobs per packing line
- Section B + G: Clearances (Section F waived by Section G, so J5 IS cleared for M3)
- Section C: Separations / conflicts (paired jobs cannot share a line)
- Section D: Tier precedence (tier(a) < tier(b))
- Section E: Guidance only (NOT encoded as a hard rule)
- Section E2: Exact staffing hard rule (line M1 runs EXACTLY 3 jobs)
"""
import json
from z3 import And, Int, Not, Optimize, Or, Sum, sat

INSTANCE = "FG-F6E8F9F716"
JOBS = [
    "J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8", "J9",
    "J10", "J11", "J12", "J13", "J14", "J15", "J16", "J17", "J18",
]
MACHINES = ["M1", "M2", "M3", "M4", "M5", "M6"]
TIERS = {"M1": 1, "M2": 2, "M3": 3, "M4": 4, "M5": 5, "M6": 6}
CAPACITY = 4
EXACT_M1_COUNT = 3
OBJECTIVE_TARGET = 32

COST = {
    "J1":  {"M1": 1,  "M2": 13, "M3": 8,  "M4": 7,  "M5": 8,  "M6": 8},
    "J2":  {"M1": 12, "M2": 12, "M3": 1,  "M4": 11, "M5": 9,  "M6": 10},
    "J3":  {"M1": 11, "M2": 1,  "M3": 7,  "M4": 9,  "M5": 12, "M6": 13},
    "J4":  {"M1": 3,  "M2": 7,  "M3": 11, "M4": 9,  "M5": 8,  "M6": 8},
    "J5":  {"M1": 9,  "M2": 8,  "M3": 1,  "M4": 11, "M5": 8,  "M6": 10},
    "J6":  {"M1": 11, "M2": 8,  "M3": 1,  "M4": 7,  "M5": 10, "M6": 8},
    "J7":  {"M1": 12, "M2": 11, "M3": 1,  "M4": 2,  "M5": 9,  "M6": 8},
    "J8":  {"M1": 10, "M2": 7,  "M3": 12, "M4": 10, "M5": 8,  "M6": 1},
    "J9":  {"M1": 8,  "M2": 8,  "M3": 13, "M4": 3,  "M5": 11, "M6": 13},
    "J10": {"M1": 9,  "M2": 3,  "M3": 9,  "M4": 12, "M5": 7,  "M6": 8},
    "J11": {"M1": 12, "M2": 10, "M3": 1,  "M4": 8,  "M5": 9,  "M6": 13},
    "J12": {"M1": 9,  "M2": 9,  "M3": 9,  "M4": 10, "M5": 8,  "M6": 1},
    "J13": {"M1": 1,  "M2": 12, "M3": 8,  "M4": 8,  "M5": 7,  "M6": 12},
    "J14": {"M1": 10, "M2": 13, "M3": 9,  "M4": 13, "M5": 3,  "M6": 13},
    "J15": {"M1": 12, "M2": 9,  "M3": 10, "M4": 12, "M5": 2,  "M6": 7},
    "J16": {"M1": 8,  "M2": 12, "M3": 13, "M4": 9,  "M5": 3,  "M6": 9},
    "J17": {"M1": 13, "M2": 3,  "M3": 7,  "M4": 13, "M5": 11, "M6": 13},
    "J18": {"M1": 8,  "M2": 13, "M3": 8,  "M4": 1,  "M5": 9,  "M6": 8},
}

# Reconciled Section B + Section G (waiver restores M3 for J5)
CLEARANCES = {
    "J1":  ["M1", "M6"],
    "J2":  ["M3", "M6"],
    "J3":  ["M1", "M2", "M3", "M5"],
    "J4":  ["M1", "M2", "M6"],
    "J5":  ["M2", "M3", "M5", "M6"],
    "J6":  ["M1", "M3", "M5", "M6"],
    "J7":  ["M3", "M4"],
    "J8":  ["M2", "M5", "M6"],
    "J9":  ["M2", "M4"],
    "J10": ["M2", "M3", "M4"],
    "J11": ["M3", "M4", "M6"],
    "J12": ["M3", "M4", "M5", "M6"],
    "J13": ["M1", "M2", "M6"],
    "J14": ["M1", "M5"],
    "J15": ["M4", "M5"],
    "J16": ["M4", "M5"],
    "J17": ["M1", "M2", "M3"],
    "J18": ["M1", "M3", "M4", "M5"],
}

# Section C: Separations / conflicts
SEPARATIONS = [("J17", "J18"), ("J12", "J7"), ("J12", "J18"), ("J18", "J2"), ("J1", "J7")]

# Section D: Tier precedence (tier(a) < tier(b))
PRECEDENCES = [("J5", "J15"), ("J18", "J12"), ("J3", "J16"), ("J6", "J18")]


def solve():
    opt = Optimize()
    # Binary decision variables x[j, m] in {0, 1}
    x = {(j, m): Int(f"x_{j}_{m}") for j in JOBS for m in MACHINES}
    for j in JOBS:
        for m in MACHINES:
            opt.add(x[(j, m)] >= 0, x[(j, m)] <= 1)

    # Every job is assigned to exactly one line
    for j in JOBS:
        opt.add(Sum([x[(j, m)] for m in MACHINES]) == 1)

    # Section B + G: Clearances / eligibility
    for j in JOBS:
        for m in MACHINES:
            if m not in CLEARANCES[j]:
                opt.add(x[(j, m)] == 0)

    # Section A: Line capacity <= 4; Section E2: M1 == 3 exactly
    for m in MACHINES:
        load = Sum([x[(j, m)] for j in JOBS])
        opt.add(load <= CAPACITY)
        if m == "M1":
            opt.add(load == EXACT_M1_COUNT)

    # Section C: Separations / conflicts
    for j1, j2 in SEPARATIONS:
        for m in MACHINES:
            opt.add(x[(j1, m)] + x[(j2, m)] <= 1)

    # Section D: Tier precedence
    for a, b in PRECEDENCES:
        tier_a = Sum([TIERS[m] * x[(a, m)] for m in MACHINES])
        tier_b = Sum([TIERS[m] * x[(b, m)] for m in MACHINES])
        opt.add(tier_a < tier_b)

    # Objective: minimize total running cost
    total_cost = Sum([COST[j][m] * x[(j, m)] for j in JOBS for m in MACHINES])
    opt.minimize(total_cost)

    assert opt.check() == sat, "Model is unsatisfiable"
    model = opt.model()
    assignment = {}
    for j in JOBS:
        for m in MACHINES:
            if model.evaluate(x[(j, m)]).as_long() == 1:
                assignment[j] = m
    obj = model.evaluate(total_cost).as_long()
    assert obj <= OBJECTIVE_TARGET, f"Objective {obj} exceeds target {OBJECTIVE_TARGET}"
    print(f"Instance: {INSTANCE}")
    print("Objective:", obj)
    print("Assignment:", json.dumps(assignment))
    return assignment, obj


if __name__ == "__main__":
    solve()
