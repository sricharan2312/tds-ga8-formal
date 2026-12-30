import json
import numpy as np
from scipy.optimize import LinearConstraint, milp, Bounds

# Instance: FG-F6E8F9F716
JOBS = [f"J{i}" for i in range(1, 19)]
MACHINES = [f"M{i}" for i in range(1, 7)]
TIERS = {m: i + 1 for i, m in enumerate(MACHINES)}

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

# Reconciled Section B + Section G (J5 includes M3)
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

SEPARATIONS = [("J17", "J18"), ("J12", "J7"), ("J12", "J18"), ("J18", "J2"), ("J1", "J7")]
PRECEDENCES = [("J5", "J15"), ("J18", "J12"), ("J3", "J16"), ("J6", "J18")]

n_j, n_m = len(JOBS), len(MACHINES)
idx = {(j, m): ji * n_m + mi for ji, j in enumerate(JOBS) for mi, m in enumerate(MACHINES)}
c = np.array([COST[j][m] for j in JOBS for m in MACHINES], dtype=float)

lb = np.zeros(n_j * n_m)
ub = np.array([1.0 if m in CLEARANCES[j] else 0.0 for j in JOBS for m in MACHINES])

rows = []
lhs = []
rhs = []

# Each job assigned to exactly 1 machine
for j in JOBS:
    r = np.zeros(n_j * n_m)
    for m in MACHINES:
        r[idx[(j, m)]] = 1.0
    rows.append(r); lhs.append(1.0); rhs.append(1.0)

# Machine capacity <= 4, and M1 == 3 (Section E2)
for m in MACHINES:
    r = np.zeros(n_j * n_m)
    for j in JOBS:
        r[idx[(j, m)]] = 1.0
    rows.append(r)
    if m == "M1":
        lhs.append(3.0); rhs.append(3.0)
    else:
        lhs.append(0.0); rhs.append(4.0)

# Separations
for j1, j2 in SEPARATIONS:
    for m in MACHINES:
        r = np.zeros(n_j * n_m)
        r[idx[(j1, m)]] = 1.0
        r[idx[(j2, m)]] = 1.0
        rows.append(r); lhs.append(0.0); rhs.append(1.0)

# Precedences: tier(a) < tier(b) => sum(t * x_a,m) - sum(t * x_b,m) <= -1
for a, b in PRECEDENCES:
    r = np.zeros(n_j * n_m)
    for m in MACHINES:
        r[idx[(a, m)]] = float(TIERS[m])
        r[idx[(b, m)]] = -float(TIERS[m])
    rows.append(r); lhs.append(-np.inf); rhs.append(-1.0)

res = milp(
    c=c,
    integrality=np.ones(n_j * n_m),
    bounds=Bounds(lb, ub),
    constraints=LinearConstraint(np.array(rows), lhs, rhs),
)
assert res.success, res.message
assignment = {}
for j in JOBS:
    for m in MACHINES:
        if res.x[idx[(j, m)]] > 0.5:
            assignment[j] = m
obj = int(round(res.fun))
print("Q4 Objective:", obj)
print("Q4 Assignment:", json.dumps(assignment))
