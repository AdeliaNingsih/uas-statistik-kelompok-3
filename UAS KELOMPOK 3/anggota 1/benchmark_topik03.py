"""
Benchmark Topik 03: For-Loop vs List Comprehension vs NumPy Vectorization
Operasi : jarak Euclidean 2D tiap titik terhadap titik referensi (1.000.000 titik)
Output  : data_benchmark_replikasi.csv (kolom sama dengan data_mentah_topik03.csv)
          lingkungan_uji.json (spesifikasi hardware/software otomatis)
Jalankan: python benchmark_topik03.py            (N=1.000.000, n=30)
          python benchmark_topik03.py --n-elem 10000 --repeats 5   (uji cepat)
"""
import argparse, gc, json, math, os, platform, sys, time
import numpy as np
import pandas as pd

SEED = 42
REF_X, REF_Y = 0.5, 0.5

def euclid_loop(xs, ys):
    out = []
    for i in range(len(xs)):
        out.append(math.sqrt((xs[i] - REF_X) ** 2 + (ys[i] - REF_Y) ** 2))
    return out

def euclid_comprehension(xs, ys):
    return [math.sqrt((x - REF_X) ** 2 + (y - REF_Y) ** 2) for x, y in zip(xs, ys)]

def euclid_numpy(x, y):
    return np.sqrt((x - REF_X) ** 2 + (y - REF_Y) ** 2)

def timeit_ms(fn, *args):
    gc.collect(); gc.disable()          # kontrol noise: matikan GC saat ukur
    t0 = time.perf_counter()
    fn(*args)
    t1 = time.perf_counter()
    gc.enable()
    return (t1 - t0) * 1000.0

def env_info():
    info = {"os": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "python": sys.version.split()[0], "numpy": np.__version__,
            "pandas": pd.__version__, "cpu_count_logical": os.cpu_count()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        info["ram_gb"] = "ISI MANUAL"
    info["storage_type"] = "ISI MANUAL (SSD/HDD)"
    info["cpu_model_manual"] = "ISI MANUAL (mis. Intel Core i5-1135G7)"
    return info

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-elem", type=int, default=1_000_000)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    a = ap.parse_args()

    rng = np.random.default_rng(SEED)           # seed tetap -> input identik tiap iterasi
    x = rng.random(a.n_elem); y = rng.random(a.n_elem)
    xs, ys = x.tolist(), y.tolist()

    # validasi: ketiga metode harus menghasilkan nilai sama
    assert np.allclose(euclid_loop(xs, ys), euclid_numpy(x, y))
    assert np.allclose(euclid_comprehension(xs, ys), euclid_numpy(x, y))

    for _ in range(a.warmup):                   # fase warm-up (tidak dicatat)
        euclid_loop(xs, ys); euclid_comprehension(xs, ys); euclid_numpy(x, y)

    rows = []
    for run in range(1, a.repeats + 1):
        rows.append({"Run": run,
                     "For_Loop_ms": round(timeit_ms(euclid_loop, xs, ys), 2),
                     "List_Comprehension_ms": round(timeit_ms(euclid_comprehension, xs, ys), 2),
                     "NumPy_Vectorized_ms": round(timeit_ms(euclid_numpy, x, y), 2)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv("data_benchmark_replikasi.csv", index=False)
    json.dump({**env_info(), "n_elem": a.n_elem, "repeats": a.repeats,
               "warmup": a.warmup, "seed": SEED}, open("lingkungan_uji.json", "w"), indent=2)
    print("Selesai: data_benchmark_replikasi.csv & lingkungan_uji.json")

if __name__ == "__main__":
    main()
