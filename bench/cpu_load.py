"""Run with PYTHONHASHSEED=0 for stable parameter initialization."""
import os
import sys
import json
import hashlib
import multiprocessing as mp
from pathlib import Path
from time import perf_counter as clock, strftime, gmtime


def worker(pipe):
    src = bytes([7]) * (64 << 20)
    dst = bytearray(len(src))
    small = src[:16384]
    while True:
        mode = pipe.recv()
        if mode == "quit":
            return
        if mode == "idle":
            pipe.send(True)
            pipe.recv()
            pipe.send(0)
            continue
        count = 0
        deadline = clock() + 5
        while clock() < deadline:
            if mode == "memory":
                dst[:] = src
            else:
                for _ in range(64):
                    hashlib.sha256(small).digest()
            count += 1
            if count == 1:
                pipe.send(True)
            if pipe.poll():
                pipe.recv()
                pipe.send(count)
                break
        else:
            raise TimeoutError()


def main():
    if os.getenv("PYTHONHASHSEED") != "0":
        sys.exit("Set PYTHONHASHSEED=0 before starting Python")
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vk import Device
    from autograd import AdamW, Ctx, MLP, TrainStep
    orders = ("icm", "cmi", "mic")
    repeats = len(sys.argv) > 1
    if repeats:
        if len(sys.argv) != 2 or sorted(sys.argv[1]) != list("cim"):
            sys.exit("Expected one permutation of icm")
        orders = [sys.argv[1]]
    dev = Device()
    if "780M" not in dev.name:
        sys.exit(str(dev))
    ctx = Ctx(dev, tune=False)
    model = MLP(ctx, 256, [1024, 256], 10, pad_classes=16)
    opt = AdamW(ctx, model.params(), lr=1e-5)
    x = ctx.buf(256 * 1024 * 2, "shared")
    y = ctx.buf(256 * 4, "shared")
    rng = np.random.default_rng(7)
    x.array(np.float16, (256, 1024))[:] = rng.standard_normal((256, 1024))
    y.array(np.uint32, (256,))[:] = rng.integers(10, size=256)
    step = TrainStep(model, opt, x, y)
    pipe, child = mp.Pipe()
    proc = mp.Process(target=worker, args=(child,), daemon=True)
    proc.start()
    child.close()
    rows = []
    if repeats:
        for _ in range(400):
            step()
    for block, order in enumerate(orders, 1):
        for key in order:
            mode = dict(i="idle", c="compute", m="memory")[key]
            pipe.send(mode)
            pipe.recv()
            for _ in range(100 if repeats else 20):
                step()
            samples = []
            for _ in range(1000 if repeats else 100):
                start = clock()
                loss, _ = step()
                samples.append([(clock() - start) * 1000, float(loss)])
            pipe.send("stop")
            passes = pipe.recv()
            ms, losses = np.array(samples).T
            assert np.isfinite(losses).all() and (losses >= 0).all()
            assert mode == "idle" or passes > 1
            print(block, mode, passes, np.percentile(ms, [50, 95]), losses[[0,-1]])
            rows.append(dict(block=block, mode=mode, passes=passes, ms_loss=samples))
    pipe.send("quit")
    proc.join(2)
    assert proc.exitcode == 0
    assert rows[-1]["ms_loss"][-1][1] < rows[0]["ms_loss"][0][1]
    stamp = strftime("%Y%m%dT%H%M%SZ", gmtime())
    path = Path(__file__).with_name("cpu_" + stamp + ".json")
    if repeats:
        path = path.parent / "interference" / (orders[0] + "_" + stamp + ".json")
    with path.open("x") as f:
        json.dump(dict(device=str(dev), python=sys.version, numpy=np.__version__, rows=rows), f, separators=(",", ":"))
    print(path)


if __name__ == "__main__":
    main()
