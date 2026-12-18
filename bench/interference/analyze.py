"""Audit one six-launch set and print paired changes. No GPU required."""
import json
import sys
from pathlib import Path
import numpy as np

orders = ("icm", "mci", "cmi", "imc", "mic", "cim")
paths = [Path(p) for p in sys.argv[1:]] or list((Path(__file__).parent / "raw").glob("*.json"))
if sys.flags.optimize:
    sys.exit("Run without -O for validation")
assert len(paths) == 6, "Supply exactly six files"
results = {}
for path in paths:
    run = json.loads(path.read_text())
    assert set(run) == {"device", "python", "numpy", "rows"}
    assert "780M" in run["device"]
    rows = run["rows"]
    order = "".join(r["mode"][0] for r in rows)
    assert order in orders and order not in results
    values = {}
    for r in rows:
        assert set(r) == {"block", "mode", "passes", "ms_loss"}
        mode = r["mode"]
        assert mode in ("idle", "compute", "memory")
        assert r["passes"] == 0 if mode == "idle" else r["passes"] > 1
        a = np.asarray(r["ms_loss"], dtype=float)
        assert a.shape == (1000, 2) and np.isfinite(a).all()
        ms, loss = a.T
        assert min(ms) > 0 and min(loss) >= 0 and loss[-1] < loss[0]
        values[mode[0]] = np.percentile(ms, [50, 95])
    results[order] = [values[k] for k in "icm"]
    print(order, np.round(np.ravel(results[order]), 5), rows[0]["ms_loss"][0][1],
          rows[-1]["ms_loss"][-1][1])
assert set(results) == set(orders)
data = np.array([results[k] for k in orders])
for i, label in enumerate(["idle", "compute"]):
    delta = 100 * (data[:, 2] / data[:, i] - 1)
    print(label, "p50 p95 by launch", delta.round(3))
    print("median", np.median(delta, axis=0), "positive", (delta > 0).sum(axis=0))
