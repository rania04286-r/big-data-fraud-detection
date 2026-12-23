"""
build_tables.py  -  turns the result CSV files into LaTeX tables for the Phase 2 report.

Needs only Python 3 (no Spark). Run from the project root AFTER the Spark scripts have written results/*.csv:
    python tools/build_tables.py
It reads  results/*.csv  and writes  report/tables/*.tex  (the report folder is the Overleaf project).
Nothing is typed by hand, so the numbers in the report are exactly the numbers the scripts measured.

Tables made (each only if its input file exists):
    sql_s1.tex          from results/sql_s1_fraud_by_type.csv
    sql_s5.tex          from results/sql_s5_followed_by_cash_out.csv and results/sql_join_comparison.csv
    gold_experiment.tex from results/baseline_benchmark.csv and results/gold_experiment.csv
    tests.tex           from results/pipeline_tests.csv
"""
import argparse
import csv
import os

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results")
parser.add_argument("--out", default="report/tables")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)


def tex(s):
    """Escape the characters LaTeX does not accept in normal text."""
    return str(s).replace("\\", " ").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def num(x, decimals=0):
    """1234567 -> 1,234,567 ; 12.5 -> 12.50 (with decimals=2)"""
    v = float(x)
    return f"{v:,.{decimals}f}"


def read(name):
    path = os.path.join(args.results, name)
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(name, text):
    path = os.path.join(args.out, name)
    with open(path, "w") as f:
        f.write(text)
    print("wrote", path)


# ---------------------------------------------------------------------------------------------- S1
rows = read("sql_s1_fraud_by_type.csv")
if rows:
    body = "".join(
        f"\\col{{{tex(r['type'])}}} & {num(r['transactions'])} & {num(r['frauds'])} & {r['fraud_pct']} & {num(r['avg_amount'], 2)}\\\\\n"
        for r in rows)
    write("sql_s1.tex",
          "\\textbf{S1, fraud by transaction type} (full data, \\file{07\\_sql\\_analyses}):\n\n"
          "{\\tbl\n\\begin{tabularx}{\\textwidth}{@{}L{30mm}ZZZZ@{}}\n\\toprule\n"
          "\\textbf{Type} & \\textbf{Transactions} & \\textbf{Frauds} & \\textbf{Fraud (\\%)} & \\textbf{Average amount}\\\\\n\\midrule\n"
          + body + "\\bottomrule\n\\end{tabularx}}\n")

# ---------------------------------------------------------------------------------------------- S5
s5 = read("sql_s5_followed_by_cash_out.csv")
jc = read("sql_join_comparison.csv")
if s5 and jc:
    b1 = "".join(
        f"{'fraud' if r['isFraud'] == '1' else 'normal'} transfers & {num(r['transfers'])} & {num(r['followed_by_cash_out'])} & {r['followed_pct']}\\\\\n"
        for r in s5)
    b2 = "".join(
        f"{'forced shuffle join' if r['variant'] == 'shuffle_forced' else 'broadcast hint'} & \\texttt{{{tex(r['join_strategy'])}}} & {num(r['small_side_rows'])} & {r['seconds_one_run']} & {num(r['matched_rows'])}\\\\\n"
        for r in jc)
    write("sql_s5.tex",
          "\\textbf{S5, receivers of transfers that cash out later} (a transfer counts if its receiving account makes a cash-out in the same step or later):\n\n"
          "{\\tbl\n\\begin{tabularx}{\\textwidth}{@{}L{40mm}ZZZ@{}}\n\\toprule\n"
          "\\textbf{Group} & \\textbf{Transfers} & \\textbf{Followed by a cash-out} & \\textbf{Share (\\%)}\\\\\n\\midrule\n"
          + b1 + "\\bottomrule\n\\end{tabularx}}\n\n\\vspace{3pt}\n"
          "The same join for the fraud transfers only (the small side), run once as a forced shuffle join and once with a broadcast hint (one run each, so the times only show the plan changing):\n\n"
          "{\\tbl\n\\begin{tabularx}{\\textwidth}{@{}L{36mm}L{40mm}ZZZ@{}}\n\\toprule\n"
          "\\textbf{Variant} & \\textbf{Join in the plan} & \\textbf{Small side rows} & \\textbf{Seconds} & \\textbf{Matches}\\\\\n\\midrule\n"
          + b2 + "\\bottomrule\n\\end{tabularx}}\n")

# ---------------------------------------------------------------------------------------------- Gold experiment
base = read("baseline_benchmark.csv")
exp = read("gold_experiment.csv")
if base and exp:
    def last_by_cores(rows):
        d = {}
        for r in rows:
            d[int(r["cores"])] = r              # a later run of the same core count replaces an earlier one
        return d
    B, E = last_by_cores(base), last_by_cores(exp)
    lines = ""
    for c in sorted(set(B) & set(E), reverse=False):
        b, e = B[c], E[c]
        gb, ge = float(b["t_gold_s"]), float(e["t_gold_s"])
        lines += (f"{c} & {gb:.2f} & {ge:.2f} & {gb / ge:.2f} & {b['gold_files']} / {e['gold_files']} "
                  f"& {float(b['t_e2e_s']):.2f} / {float(e['t_e2e_s']):.2f}\\\\\n")
    if lines:
        write("gold_experiment.tex",
              "{\\tbl\n\\begin{tabularx}{\\textwidth}{@{}L{14mm}ZZZZZ@{}}\n\\toprule\n"
              "\\textbf{Cores} & \\textbf{Gold, split (s)} & \\textbf{Gold, round-robin (s)} & \\textbf{Gold speedup} & \\textbf{Gold files} & \\textbf{End to end (s)}\\\\\n\\midrule\n"
              + lines + "\\bottomrule\n\\end{tabularx}}\n\n"
              "Gold speedup is the split time divided by the round-robin time (above 1 means round-robin is faster). "
              "Gold files and end to end show split / round-robin. One run per setting.\n")

# ---------------------------------------------------------------------------------------------- Tests
tests = read("pipeline_tests.csv")
PLAIN = {   # id: (what we check, expected in plain words). Numbers that are digits are taken from the CSV instead.
    "A1": ("Bronze keeps every line of the dirty file", None),
    "A2": ("Each bad row is quarantined with the right reason", "6 reasons, 8 rows"),
    "A3": ("Only good rows reach Silver, duplicate removed", "2 rows"),
    "A4": ("Bronze = Silver + quarantine + duplicates", None),
    "A5": ("Duplicates removed", None),
    "A6": ("hour and day at the 24-step borders", "5 of 5 correct"),
    "B1": ("24-step window, including both borders", "6 of 6 correct"),
    "B2": ("SQL window equals DataFrame window", "6 of 6 correct"),
    "C1": ("Split borders (500/501, 620/621)", "6 of 6 correct"),
    "D1": ("Missing input file", "clear error"),
    "D2": ("File with only a header", "0, 0, 0"),
    "E1": ("Silver rows equal the PaySim file", None),
    "E1b": ("Fraud rows equal the PaySim documentation", None),
    "E2": ("Gold rows equal Silver rows", None),
    "E3": ("Bronze = Silver + quarantine + duplicates (script 10)", None),
    "E4": ("No negative amounts or unknown types", "0, 0"),
    "E5": ("Split sizes equal script 03", "3 of 3 equal"),
    "E6": ("Both classes in every split", "3 of 3 splits"),
    "E7": ("Splits in time order, no overlap", "yes"),
    "E8": ("No negative window features", "0"),
}
if tests:
    def fmt(v):
        return num(v) if v.isdigit() else v

    body = ""
    for r in tests:
        what, plain = PLAIN.get(r["id"], (r["test"], None))
        exp_txt = fmt(r["expected"]) if plain is None else plain
        act = r["actual"]
        if r["status"] == "PASS":
            act_txt = fmt(act) if len(act) <= 24 and plain is None else ("as expected" if plain else fmt(act))
        elif r["status"] == "SKIPPED":
            act_txt = "not run"
        else:
            act_txt = "differs (see CSV)"
        body += f"{r['id']} & {tex(what)} & {tex(exp_txt)} & {tex(act_txt)} & {r['status']}\\\\\n"
    n_pass = sum(r["status"] == "PASS" for r in tests)
    n_fail = sum(r["status"] == "FAIL" for r in tests)
    n_skip = sum(r["status"] == "SKIPPED" for r in tests)
    write("tests.tex",
          "{\\tbl\n\\begin{tabularx}{\\textwidth}{@{}L{9mm}YL{34mm}L{26mm}L{13mm}@{}}\n\\toprule\n"
          "\\textbf{ID} & \\textbf{What we check} & \\textbf{Expected} & \\textbf{Actual} & \\textbf{Result}\\\\\n\\midrule\n"
          + body + "\\bottomrule\n\\end{tabularx}}\n\n"
          f"Result of the run: {n_pass} passed, {n_fail} failed, {n_skip} skipped. "
          "The full table, with the exact expected and actual values, is \\file{results/pipeline\\_tests.csv}.\n")
