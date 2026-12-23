# Phase 2: what to run, what to screenshot, what to send me

Phase 2 is due **Wednesday 23 December 2026, end of day** (Moodle, Team Leader submits).
The report draft is ready. Its tables and findings are empty on purpose: they must come from **your own runs**, not from me.
Everything below takes roughly 1 to 1.5 hours of laptop time (my estimate, not measured on your laptop).

All commands run in PowerShell from the project root, with Docker Desktop running.

---

## Step 0. Put the new files in your repo

Copy the contents of the `phase2_package` folder into your project folder, keeping the paths:

| File | Where |
|---|---|
| `src/07_sql_analyses.py`, `src/08_export_samples.py`, `src/11_pipeline_tests.py` | new, into `src/` |
| `src/10_medallion_benchmark.py` | **replaces** your old one (one small, backward-compatible change: an optional second argument `roundrobin`) |
| `tools/build_tables.py` | new folder `tools/` |
| `README.md`, `README.txt`, `DATASET_INFO.md` | replace / add in the project root |
| `report/` | the Overleaf project for the Phase 2 report |

Quick check that the Silver and Gold layers from your November run are still on disk:

```powershell
dir data\processed\medallion
```

You should see `bronze`, `quarantine`, `silver`, `gold`. If not, run script 10 once with the command in the README (the `local[4]` one), then continue.

---

## Step 1. Run the tests (about 1 to 2 minutes)

```powershell
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/11_pipeline_tests.py
```

At the end you should see `N passed, 0 failed, 0 skipped`. It writes `results/pipeline_tests.csv`.
**If a test fails, do not edit the test.** Copy the failing lines to me. A failing test is a real finding.

## Step 2. Run the SQL analyses, with the Spark UI open (about 3 to 6 minutes)

This is the run where you take the Spark UI screenshot, so it keeps the UI open for 5 minutes at the end:

```powershell
docker run --rm -p 4040:4040 --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/07_sql_analyses.py --hold 300
```

While it waits at the end ("Spark UI is open at http://localhost:4040"), open that address in your browser and take screenshot 4 (below).
It writes `results/sql_*.csv` and `results/sql_s5_join_plans.txt`.

## Step 3. Export the data samples (about 1 minute)

```powershell
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/08_export_samples.py
```

It writes `sample_output/silver_sample_1000.csv` and `gold_sample_1000.csv`.

## Step 4. The Gold partitioning experiment (3 runs, each about 2 to 3 minutes)

Phase 1 promised this as our first Phase 2 experiment. Same script as the baseline, plus the word `roundrobin`. It writes only to its own folder and log:

```powershell
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[4]" --driver-memory 5g src/10_medallion_benchmark.py data/raw/PS_20174392719_1491204439457_log.csv roundrobin
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/10_medallion_benchmark.py data/raw/PS_20174392719_1491204439457_log.csv roundrobin
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[1]" --driver-memory 5g src/10_medallion_benchmark.py data/raw/PS_20174392719_1491204439457_log.csv roundrobin
```

Close heavy programs (browser tabs, games) while these run, and do not touch the laptop, as in November. It writes `results/gold_experiment.csv`.
**The result may be that round-robin does not help.** That is fine: the report will say what was measured.

## Step 5. Build the report tables

```powershell
python tools\build_tables.py
```

This plain Python script (no Spark) turns the CSV files into the files in `report\tables\`.

---

## The 4 screenshots (save as PNG into `report\screens\` with exactly these names)

| File name | What it must show |
|---|---|
| `s1_session_and_load.png` | Terminal of step 2, the part from `Spark 4.1.3 \| master: local[2]` down to `Rows in Silver ... input partitions` (version, master, schema, count, partitions) |
| `s2_cleaning.png` | Terminal of the first Gold experiment run (`local[4]`), the SILVER part with `Bronze ... = Silver ... + quarantined 0 + duplicates removed 0` and `reconciliation: OK`. Alternatively the group A lines of step 1. |
| `s3_analytics.png` | Terminal of step 2: the S1 table and the lines `shuffle join (forced) ... SortMergeJoin` and `broadcast join (hint) ... BroadcastHashJoin` |
| `s4_spark_ui.png` | Browser at `http://localhost:4040`, tab **SQL / DataFrame** (the join plan picture) or **Stages** (shuffle read and write), taken during the 5-minute wait of step 2 |

Make the terminal text large enough to read (zoom in first). A screenshot nobody can read is worth nothing.

---

## What to send me (drop these in the chat)

1. The whole `results` folder as a zip (or at least `sql_*.csv`, `pipeline_tests.csv`, `gold_experiment.csv`, `sql_s5_join_plans.txt`).
2. The 4 screenshots.
3. The GitHub link of the project repository (the Phase 2 guide asks for code).
4. Output of `git status` and `git log --oneline -10`.
5. Alma: whatever she **really** did, or a note that she has not started. I will write exactly that, nothing more.

I will then write the findings for S2 to S5 and the Gold conclusion in plain words from your real numbers, compile the final PDF, check it against the guide, and give you the final package.

## Commit when the runs are done

```powershell
git add src tools README.md README.txt DATASET_INFO.md results sample_output report
git commit -m "Phase 2: SQL analyses, tests, samples, Gold experiment, report"
git push
```

(`data/processed/` stays out of Git because of `.gitignore`.)

---

## If something fails

Copy the **last 30 lines** of the terminal and send them to me. Common causes:
Docker not running; the CSV path wrong (it must be `data/raw/PS_20174392719_1491204439457_log.csv`); not enough memory (close other programs, keep `--memory=8g`); typing `python` instead of `docker run` for a Spark script (that gives `No module named 'pyspark'`, because Spark lives in the container).

---

## What each new script does, in plain words (you must be able to explain these)

**`11_pipeline_tests.py`**
- The real PaySim file has no bad rows, so the quarantine code never runs on it. The script writes a tiny CSV that is dirty on purpose (a duplicate, a negative amount, a fake type, a missing value, a broken line) and checks that every bad row ends up in quarantine with the right reason.
- It also tests the "previous 24 steps" window exactly at its borders (step 25 sees step 1, step 26 does not), and the split at steps 500/501 and 620/621.
- It ends with checks on the real layers (row counts, both classes in every split, time order). Exit code 1 if anything fails.

**`07_sql_analyses.py`**
- S1 to S3 are group-by queries. S4 is the same 24-step window as in script 10 but written in SQL, and the script checks that its totals equal the Gold layer's.
- S5 is our first **join**: it asks whether the receiver of a transfer later cashes out. The cash-out table is first reduced to one row per account (last cash-out step), so the join cannot multiply rows.
- The second part of S5 runs the same join twice: forced shuffle join, then a broadcast hint. A broadcast sends a copy of the small table (about 4,000 fraud transfers) to every core, so the big table does not have to be shuffled. `explain()` shows the two plans: `SortMergeJoin` against `BroadcastHashJoin`. The times are single runs, so they only show that the plan changed.

**`08_export_samples.py`**
- Takes 100 fraud and 900 normal rows (fixed random seed) from Silver and Gold, so the professor can see the processed data without the 250 MB layers. The sample does not show the real fraud rate, on purpose.

**`10_medallion_benchmark.py ... roundrobin`**
- Phase 1 said Gold probably does not speed up with more cores because `repartition("split")` has only three values and 95 percent of the rows are `train`. The experiment writes Gold from 8 equal partitions instead and measures the Gold stage again at 1, 2 and 4 cores. It is a hypothesis test: either answer is a result.
