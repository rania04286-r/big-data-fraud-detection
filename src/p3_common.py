"""
p3_common.py  -  small helpers shared by the Phase 3 experiment scripts (12, 13, 14, 15).

Not a script you run. It is imported by the other scripts, which live in the same folder (src/).

What it offers
    measure(spark, fn)     run fn(), return wall-clock seconds, the change in shuffle / task numbers and what the
                           file scans read (files, size of the files opened, rows). All of it comes from Spark's own
                           web-UI REST API, i.e. the same numbers you see in the Stages and SQL tabs of the Spark UI
    storage_info(spark)    what the Storage tab shows: size in memory and on disk of every cached table
    append_rows(path, rows) append dictionaries to a CSV file (a new file gets a header)
    median, spread         statistics for the repeated runs
    hold_ui(spark, secs)   keep the Spark UI open for screenshots

Everything here only READS Spark's statistics. Nothing here changes how a query is executed.
"""
import csv
import json
import os
import statistics
import time
import urllib.request

MIB = 2 ** 20


def _api(spark):
    """(base url of the REST API, application id) for the running SparkSession, or None."""
    try:
        sc = spark.sparkContext
        port = sc.uiWebUrl.rsplit(":", 1)[1]
        base = f"http://127.0.0.1:{port}/api/v1/applications"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never use a proxy
        app_id = json.load(opener.open(base, timeout=10))[0]["id"]
        return opener, base, app_id
    except Exception:
        return None


def _num(text):
    """'1,200,000' -> 1200000.0 ; '48.8 MiB' -> bytes ; '2' -> 2.0 (Spark prints its SQL metrics as text)."""
    text = str(text).replace(",", "").strip()
    units = {"B": 1, "KiB": 2 ** 10, "MiB": 2 ** 20, "GiB": 2 ** 30, "TiB": 2 ** 40}
    parts = text.split()
    try:
        value = float(parts[0])
    except (ValueError, IndexError):
        return 0.0
    return value * units.get(parts[1], 1) if len(parts) > 1 else value


def sql_mark(spark):
    """Highest SQL execution id so far (-1 if none). Take it BEFORE a query to measure only the later ones."""
    api = _api(spark)
    if api is None:
        return None
    opener, base, app_id = api
    try:
        ex = json.load(opener.open(f"{base}/{app_id}/sql?details=true&planDescription=false&length=2000", timeout=30))
        return max([e["id"] for e in ex], default=-1)
    except Exception:
        return None


def scan_totals(spark, since_id):
    """What the file scans (nodes called 'Scan parquet ...') of all SQL executions after since_id read:
    files opened, size of those files (not only the columns used), partition folders, and rows produced.
    Reading from a cached table (InMemoryTableScan) is not a file scan and is not counted here."""
    api = _api(spark)
    if api is None or since_id is None:
        return None
    opener, base, app_id = api
    try:
        ex = json.load(opener.open(f"{base}/{app_id}/sql?details=true&planDescription=false&length=2000", timeout=30))
    except Exception:
        return None
    tot = {"files": 0.0, "bytes": 0.0, "partitions": 0.0, "rows": 0.0, "scans": 0}
    for e in ex:
        if e["id"] <= since_id:
            continue
        for n in e.get("nodes", []):
            if not n.get("nodeName", "").startswith("Scan "):
                continue
            tot["scans"] += 1
            for m in n.get("metrics", []):
                name = m["name"]
                if name == "number of files read":
                    tot["files"] += _num(m["value"])
                elif name == "size of files read":
                    tot["bytes"] += _num(m["value"])
                elif name == "number of partitions read":
                    tot["partitions"] += _num(m["value"])
                elif name == "number of output rows":
                    tot["rows"] += _num(m["value"])
    return tot


def ui_totals(spark):
    """Sum of shuffle / input / task numbers over all finished stages so far (None if the UI is not reachable)."""
    api = _api(spark)
    if api is None:
        return None
    opener, base, app_id = api
    try:
        stages = json.load(opener.open(f"{base}/{app_id}/stages?status=complete", timeout=30))
        keys = ["shuffleReadBytes", "shuffleWriteBytes", "inputBytes", "outputBytes", "numCompleteTasks"]
        return {k: sum(s.get(k, 0) for s in stages) for k in keys}
    except Exception:
        return None


def measure(spark, fn):
    """Run fn() once. Returns (result, info) with seconds and the change in the Spark UI totals."""
    before = ui_totals(spark)
    mark = sql_mark(spark)
    t0 = time.time()
    result = fn()
    seconds = time.time() - t0
    time.sleep(1)                                    # let the UI statistics catch up
    after = ui_totals(spark)
    info = {"seconds": round(seconds, 3), "shuffle_write_mib": None, "shuffle_read_mib": None,
            "tasks": None, "scan_files": None, "scan_mib": None, "scan_rows": None}
    if before and after:
        info["shuffle_write_mib"] = round((after["shuffleWriteBytes"] - before["shuffleWriteBytes"]) / MIB, 1)
        info["shuffle_read_mib"] = round((after["shuffleReadBytes"] - before["shuffleReadBytes"]) / MIB, 1)
        info["tasks"] = after["numCompleteTasks"] - before["numCompleteTasks"]
    scans = scan_totals(spark, mark)
    if scans is not None:
        info["scan_files"] = int(scans["files"])
        info["scan_mib"] = round(scans["bytes"] / MIB, 1)
        info["scan_rows"] = int(scans["rows"])
    return result, info


def storage_info(spark):
    """List of {name, memory_mib, disk_mib, cached_partitions, total_partitions} for every cached table."""
    api = _api(spark)
    if api is None:
        return []
    opener, base, app_id = api
    try:
        rdds = json.load(opener.open(f"{base}/{app_id}/storage/rdd", timeout=30))
        return [{"name": r.get("name", "")[:60], "memory_mib": round(r.get("memoryUsed", 0) / MIB, 1),
                 "disk_mib": round(r.get("diskUsed", 0) / MIB, 1),
                 "cached_partitions": r.get("numCachedPartitions"), "total_partitions": r.get("numPartitions")}
                for r in rdds]
    except Exception:
        return []


def append_rows(path, rows):
    """Append dictionaries to a CSV file. A new file gets a header. If an old file has a different header it
    is renamed (never overwritten), so earlier results are not lost."""
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = list(rows[0].keys())
    new_file = not os.path.exists(path)
    if not new_file:
        with open(path, newline="") as f:
            old = next(csv.reader(f), [])
        if old != fields:
            stamp = time.strftime("%H%M%S")
            os.replace(path, path.replace(".csv", f"_old_{stamp}.csv"))
            new_file = True
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        w.writerows(rows)


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def spread(values):
    values = [v for v in values if v is not None]
    return (min(values), max(values)) if values else (None, None)


def hold_ui(spark, seconds):
    """Keep the Spark UI alive so you can take screenshots (Jobs, Stages, Storage, SQL)."""
    if seconds and seconds > 0:
        print(f"\nSpark UI is open at http://localhost:4040 for {seconds} seconds. Take your screenshots now.")
        time.sleep(seconds)
