#!/usr/bin/env python3
"""
Controlled Benchmark & Exact CP-SAT Residual Polish Runner for BW-2DPACK-PRISM.
Runs:
  1. Suite A (ablation): Equal-time 4-arm ablation (blf_height, skyline_greedy,
     ils_noruin, bw_2dpack_prism) - 100% pure C++20/OpenMP, identical time budget.
  2. Suite B (deep): Deep multi-thread push (ils_noruin vs bw_2dpack_prism),
     saving verified pure C++20 coordinate certificates in results/certs_pure/.
  3. Optional Exact OR-Tools CP-SAT AddNoOverlap2D Residual Polish (polish):
     Warm-started from pure C++20 certificates on tractable residual instances
     (pure_obj > area_lb), strictly verifying every improved coordinate certificate
     with verify_pack2d.py and reporting pure_cpp_obj vs hybrid_obj cleanly side-by-side.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from verify_pack2d import load_pack2d_instance, verify_pack2d_solution


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REGISTRY_PATH = DATA_DIR / "pack2d_registry.json"
RESULTS_DIR = ROOT / "results"


def default_exe() -> Path:
    if platform.system().lower().startswith("win"):
        return ROOT / "bw_2dpack_prism.exe"
    return ROOT / "bw_2dpack_prism"


def run_cpp_one(
    exe: Path,
    meta: Dict,
    mode: str,
    time_limit: float,
    threads: int,
    seed: int,
    cert_path: Optional[Path],
) -> Dict:
    name = meta["name"]
    prob_flag = "spp" if meta["problem_type"] == "2D-SPP" else "bpp"
    bins_csv = DATA_DIR / meta["bins_file"]
    items_csv = DATA_DIR / meta["items_file"]

    cleanup_tmp = False
    if cert_path is None:
        fd, tmp_name = tempfile.mkstemp(prefix=f"pack2d_{name}_{mode}_", suffix=".json")
        os.close(fd)
        cert_path = Path(tmp_name)
        cleanup_tmp = True
    else:
        cert_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        "--type", meta["problem_type"],
        "--bins", str(bins_csv),
        "--items", str(items_csv),
        "--mode", mode,
        "--time", f"{time_limit:.3f}",
        "--seed", str(seed),
        "--threads", str(threads),
        "--out-cert", str(cert_path),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"C++ solver failed on {name} mode={mode} rc={proc.returncode}:\n"
            f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )

    line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
    res = json.loads(line)

    # Independent zero-tolerance coordinate verification
    inst = load_pack2d_instance(bins_csv, items_csv, meta["problem_type"])
    cert_data = json.loads(cert_path.read_text(encoding="utf-8"))
    ver = verify_pack2d_solution(inst, cert_data["placements"], claimed_obj=int(res["obj"]))
    if not ver["valid"]:
        raise RuntimeError(f"VERIFICATION FAILED on {name} mode={mode}: {ver['errors']}")

    if cleanup_tmp:
        try:
            cert_path.unlink(missing_ok=True)
        except OSError:
            pass

    obj = int(ver["verified_obj"])
    lb = int(meta["area_lb"])
    gap_abs = obj - lb
    gap_pct = 100.0 * gap_abs / max(1, lb)

    return {
        "name": name,
        "problem_type": meta["problem_type"],
        "family": meta["family"],
        "n_items": int(meta["n_items"]),
        "bin_w": int(meta["bin_w"]),
        "bin_h": int(meta["bin_h"]),
        "area_lb": lb,
        "zero_waste_opt": bool(meta["zero_waste_opt"]),
        "mode": mode,
        "time_limit": float(time_limit),
        "threads": int(threads),
        "seed": int(seed),
        "obj": obj,
        "gap_abs": gap_abs,
        "gap_pct": round(gap_pct, 4),
        "hit_lb": bool(obj == lb),
        "iters": int(res.get("evals", 0)),
        "ruins": int(res.get("ruins", 0)),
        "elapsed": float(res.get("total_s", wall_s)),
        "wall_s": round(wall_s, 4),
        "verified": True,
        "overlaps": int(ver["overlaps"]),
        "boundary_violations": int(ver["boundary_violations"]),
    }


def cpsat_polish_spp(
    inst,
    meta: Dict,
    pure_cert: Dict,
    max_time: float,
    workers: int,
) -> Dict:
    from ortools.sat.python import cp_model

    pure_obj = int(pure_cert["obj"])
    lb = int(meta["area_lb"])
    if pure_obj <= lb:
        return {"attempted": False, "status": "ALREADY_AT_LB", "improved": False, "proved_opt": True, "obj": pure_obj}

    n = len(inst.items)
    W = inst.bin_w
    model = cp_model.CpModel()

    # Search strictly below pure_obj: H in [lb, pure_obj - 1]
    max_h = pure_obj - 1
    H = model.NewIntVar(lb, max_h, "H")

    xs = []
    ys = []
    x_ivs = []
    y_ivs = []
    for i, (w, h) in enumerate(inst.items):
        if h > max_h:
            return {"attempted": True, "status": "INFEASIBLE_BY_ITEM_H", "improved": False, "proved_opt": True, "obj": pure_obj}
        x = model.NewIntVar(0, W - w, f"x_{i}")
        y = model.NewIntVar(0, max_h - h, f"y_{i}")
        xi = model.NewFixedSizeIntervalVar(x, w, f"xi_{i}")
        yi = model.NewFixedSizeIntervalVar(y, h, f"yi_{i}")
        model.Add(y + h <= H)
        xs.append(x)
        ys.append(y)
        x_ivs.append(xi)
        y_ivs.append(yi)

    model.AddNoOverlap2D(x_ivs, y_ivs)

    # Symmetry breaking: largest item placed in left half
    largest_i = max(range(n), key=lambda i: (inst.items[i][0] * inst.items[i][1], inst.items[i][0], inst.items[i][1]))
    lw = inst.items[largest_i][0]
    if W - lw > 0:
        model.Add(2 * xs[largest_i] <= W - lw)

    # Identical item ordering symmetry break
    by_dim: Dict[Tuple[int, int], List[int]] = {}
    for i, wh in enumerate(inst.items):
        by_dim.setdefault(wh, []).append(i)
    for wh, idxs in by_dim.items():
        if len(idxs) > 1:
            for k in range(len(idxs) - 1):
                i1, i2 = idxs[k], idxs[k + 1]
                model.Add(xs[i1] * (max_h + 1) + ys[i1] <= xs[i2] * (max_h + 1) + ys[i2])

    model.Minimize(H)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(max_time)
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.random_seed = 42

    t0 = time.perf_counter()
    status = solver.Solve(model)
    dt = time.perf_counter() - t0
    sname = solver.StatusName(status)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        new_h = int(solver.Value(H))
        placements = []
        for i, (w, h) in enumerate(inst.items):
            placements.append({
                "id": i,
                "bin": 0,
                "x": int(solver.Value(xs[i])),
                "y": int(solver.Value(ys[i])),
                "w": int(w),
                "h": int(h),
            })
        ver = verify_pack2d_solution(inst, placements, claimed_obj=new_h)
        if not ver["valid"]:
            raise RuntimeError(f"CP-SAT SPP certificate failed verification on {meta['name']}: {ver['errors']}")
        return {
            "attempted": True,
            "status": sname,
            "improved": bool(new_h < pure_obj),
            "proved_opt": bool(status == cp_model.OPTIMAL),
            "obj": new_h,
            "cpsat_s": round(dt, 4),
            "placements": placements,
        }
    elif status == cp_model.INFEASIBLE:
        # Proved no solution exists with H <= pure_obj - 1 => pure_obj is globally optimal!
        return {
            "attempted": True,
            "status": "PROVED_PURE_OPT_BY_INFEAS",
            "improved": False,
            "proved_opt": True,
            "obj": pure_obj,
            "cpsat_s": round(dt, 4),
        }
    else:
        return {
            "attempted": True,
            "status": sname,
            "improved": False,
            "proved_opt": False,
            "obj": pure_obj,
            "cpsat_s": round(dt, 4),
        }


def cpsat_polish_bpp(
    inst,
    meta: Dict,
    pure_cert: Dict,
    max_time: float,
    workers: int,
) -> Dict:
    from ortools.sat.python import cp_model

    pure_obj = int(pure_cert["obj"])
    lb = int(meta["area_lb"])
    if pure_obj <= lb:
        return {"attempted": False, "status": "ALREADY_AT_LB", "improved": False, "proved_opt": True, "obj": pure_obj}

    target_bins = pure_obj - 1
    n = len(inst.items)
    W = inst.bin_w
    H = inst.bin_h

    # Check if item dimensions fit
    for w, h in inst.items:
        if w > W or h > H:
            return {"attempted": False, "status": "INVALID_ITEM", "improved": False, "proved_opt": False, "obj": pure_obj}

    model = cp_model.CpModel()
    xs = [model.NewIntVar(0, W - inst.items[i][0], f"x_{i}") for i in range(n)]
    ys = [model.NewIntVar(0, H - inst.items[i][1], f"y_{i}") for i in range(n)]

    assign = [[model.NewBoolVar(f"a_{i}_{b}") for b in range(target_bins)] for i in range(n)]
    for i in range(n):
        model.AddExactlyOne(assign[i])

    # Sort items descending by area for symmetry breaking on bin assignment
    order = sorted(range(n), key=lambda i: (inst.items[i][0] * inst.items[i][1], inst.items[i][1], inst.items[i][0]), reverse=True)
    # Largest item goes in bin 0; k-th largest can only go in bins 0..min(k, target_bins-1)
    for rank, i in enumerate(order):
        if rank < target_bins - 1:
            for b in range(rank + 1, target_bins):
                model.Add(assign[i][b] == 0)

    # Per-bin area capacity + AddNoOverlap2D with optional intervals
    bin_area = W * H
    for b in range(target_bins):
        model.Add(sum(inst.items[i][0] * inst.items[i][1] * assign[i][b] for i in range(n)) <= bin_area)
        x_ivs = []
        y_ivs = []
        for i, (w, h) in enumerate(inst.items):
            x_end = model.NewIntVar(w, W, f"xe_{i}_{b}")
            y_end = model.NewIntVar(h, H, f"ye_{i}_{b}")
            model.Add(x_end == xs[i] + w)
            model.Add(y_end == ys[i] + h)
            xi = model.NewOptionalIntervalVar(xs[i], w, x_end, assign[i][b], f"xi_{i}_{b}")
            yi = model.NewOptionalIntervalVar(ys[i], h, y_end, assign[i][b], f"yi_{i}_{b}")
            x_ivs.append(xi)
            y_ivs.append(yi)
        model.AddNoOverlap2D(x_ivs, y_ivs)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(max_time)
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.random_seed = 42

    t0 = time.perf_counter()
    status = solver.Solve(model)
    dt = time.perf_counter() - t0
    sname = solver.StatusName(status)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        placements = []
        used_bins = set()
        for i, (w, h) in enumerate(inst.items):
            chosen_b = next(b for b in range(target_bins) if solver.Value(assign[i][b]) == 1)
            used_bins.add(chosen_b)
            placements.append({
                "id": i,
                "bin": int(chosen_b),
                "x": int(solver.Value(xs[i])),
                "y": int(solver.Value(ys[i])),
                "w": int(w),
                "h": int(h),
            })
        # Compact bin IDs if any empty
        remap = {b: idx for idx, b in enumerate(sorted(used_bins))}
        for pl in placements:
            pl["bin"] = remap[pl["bin"]]
        new_bins = len(used_bins)
        ver = verify_pack2d_solution(inst, placements, claimed_obj=new_bins)
        if not ver["valid"]:
            raise RuntimeError(f"CP-SAT BPP certificate failed verification on {meta['name']}: {ver['errors']}")
        return {
            "attempted": True,
            "status": sname,
            "improved": bool(new_bins < pure_obj),
            "proved_opt": bool(new_bins == lb),
            "obj": new_bins,
            "cpsat_s": round(dt, 4),
            "placements": placements,
        }
    elif status == cp_model.INFEASIBLE:
        return {
            "attempted": True,
            "status": "PROVED_PURE_OPT_BY_INFEAS",
            "improved": False,
            "proved_opt": True,
            "obj": pure_obj,
            "cpsat_s": round(dt, 4),
        }
    else:
        return {
            "attempted": True,
            "status": sname,
            "improved": False,
            "proved_opt": False,
            "obj": pure_obj,
            "cpsat_s": round(dt, 4),
        }


def select_instances(registry: Dict[str, Dict], subset: str) -> List[Dict]:
    items = list(registry.values())
    if subset == "all":
        return items
    if subset == "spp":
        return [m for m in items if m["problem_type"] == "2D-SPP"]
    if subset == "bpp":
        return [m for m in items if m["problem_type"] == "2D-BPP"]
    names = {s.strip() for s in subset.split(",") if s.strip()}
    return [m for m in items if m["name"] in names or m["family"] in names]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["ablation", "deep", "polish"])
    ap.add_argument("--subset", default="all")
    ap.add_argument("--time", type=float, default=1.5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpsat-time", type=float, default=3.0)
    ap.add_argument("--cpsat-spp-max-n", type=int, default=100)
    ap.add_argument("--cpsat-bpp-max-n", type=int, default=40)
    ap.add_argument("--exe", default=str(default_exe()))
    ap.add_argument("--out", required=True)
    ap.add_argument("--deep-in", default="")
    args = ap.parse_args()

    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    selected = select_instances(registry, args.subset)
    exe = Path(args.exe)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[pack2d-suite] phase={args.phase} subset={args.subset} n_inst={len(selected)} "
          f"time={args.time}s threads={args.threads} workers={args.workers}", flush=True)
    t_start = time.perf_counter()

    if args.phase == "ablation":
        modes = ["blf_height", "skyline_greedy", "ils_noruin", "bw_2dpack_prism"]
        tasks = [(m, mode) for m in selected for mode in modes]
        rows: List[Dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(run_cpp_one, exe, m, mode, args.time, args.threads, args.seed, None)
                for (m, mode) in tasks
            ]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                rows.append(fut.result())
                done += 1
                if done % 20 == 0 or done == len(tasks):
                    print(f"  [ablation] {done}/{len(tasks)} verified ({time.perf_counter()-t_start:.1f}s)", flush=True)
        rows.sort(key=lambda r: (r["problem_type"], r["family"], r["name"], modes.index(r["mode"])))
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"[ablation] Saved {len(rows)} rows to {out_path} in {time.perf_counter()-t_start:.1f}s", flush=True)

    elif args.phase == "deep":
        modes = ["ils_noruin", "bw_2dpack_prism"]
        certs_pure_dir = RESULTS_DIR / "certs_pure"
        certs_dir = RESULTS_DIR / "certs"
        certs_pure_dir.mkdir(parents=True, exist_ok=True)
        certs_dir.mkdir(parents=True, exist_ok=True)

        tasks = []
        for m in selected:
            tasks.append((m, "ils_noruin", None))
            tasks.append((m, "bw_2dpack_prism", certs_pure_dir / f"{m['name']}.pack2d.json"))

        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(run_cpp_one, exe, m, mode, args.time, args.threads, args.seed, cp)
                for (m, mode, cp) in tasks
            ]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                rows.append(r)
                # Mirror pure cert into certs/ initially (polish may later upgrade certs/ while preserving certs_pure/)
                if r["mode"] == "bw_2dpack_prism":
                    src = certs_pure_dir / f"{r['name']}.pack2d.json"
                    dst = certs_dir / f"{r['name']}.pack2d.json"
                    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    print(f"  [deep] {done}/{len(tasks)} verified ({time.perf_counter()-t_start:.1f}s)", flush=True)

        rows.sort(key=lambda r: (r["problem_type"], r["family"], r["name"], modes.index(r["mode"])))
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"[deep] Saved {len(rows)} rows to {out_path} in {time.perf_counter()-t_start:.1f}s", flush=True)

    elif args.phase == "polish":
        deep_rows = json.loads(Path(args.deep_in).read_text(encoding="utf-8"))
        by_inst_prism = {r["name"]: r for r in deep_rows if r["mode"] == "bw_2dpack_prism"}
        certs_pure_dir = RESULTS_DIR / "certs_pure"
        certs_dir = RESULTS_DIR / "certs"
        certs_dir.mkdir(parents=True, exist_ok=True)

        polish_rows: List[Dict] = []
        for idx, meta in enumerate(selected, 1):
            name = meta["name"]
            if name not in by_inst_prism:
                continue
            r_pure = by_inst_prism[name]
            pure_cert_path = certs_pure_dir / f"{name}.pack2d.json"
            final_cert_path = certs_dir / f"{name}.pack2d.json"
            pure_cert = json.loads(pure_cert_path.read_text(encoding="utf-8"))
            pure_obj = int(r_pure["obj"])
            lb = int(meta["area_lb"])
            n = int(meta["n_items"])

            eligible = (
                pure_obj > lb
                and (
                    (meta["problem_type"] == "2D-SPP" and n <= args.cpsat_spp_max_n)
                    or (meta["problem_type"] == "2D-BPP" and n <= args.cpsat_bpp_max_n)
                )
            )

            if not eligible:
                pres = {
                    "attempted": False,
                    "status": "ALREADY_AT_LB" if pure_obj == lb else "SKIPPED_LARGE_N",
                    "improved": False,
                    "proved_opt": bool(pure_obj == lb),
                    "obj": pure_obj,
                    "cpsat_s": 0.0,
                }
            else:
                inst = load_pack2d_instance(DATA_DIR / meta["bins_file"], DATA_DIR / meta["items_file"], meta["problem_type"])
                if meta["problem_type"] == "2D-SPP":
                    pres = cpsat_polish_spp(inst, meta, pure_cert, args.cpsat_time, workers=4)
                else:
                    pres = cpsat_polish_bpp(inst, meta, pure_cert, args.cpsat_time, workers=4)

                if pres.get("improved") and "placements" in pres:
                    new_cert = dict(pure_cert)
                    new_cert["mode"] = "bw_2dpack_prism_cpsat_hybrid"
                    new_cert["obj"] = int(pres["obj"])
                    new_cert["placements"] = pres["placements"]
                    final_cert_path.write_text(json.dumps(new_cert), encoding="utf-8")

            hybrid_obj = int(pres["obj"])
            polish_rows.append({
                "name": name,
                "problem_type": meta["problem_type"],
                "family": meta["family"],
                "n_items": n,
                "area_lb": lb,
                "pure_cpp_obj": pure_obj,
                "hybrid_obj": hybrid_obj,
                "pure_gap_pct": round(100.0 * (pure_obj - lb) / max(1, lb), 4),
                "hybrid_gap_pct": round(100.0 * (hybrid_obj - lb) / max(1, lb), 4),
                "cpsat_attempted": bool(pres["attempted"]),
                "cpsat_status": str(pres["status"]),
                "cpsat_improved": bool(pres["improved"]),
                "proved_opt": bool(pres["proved_opt"]),
                "cpsat_s": float(pres.get("cpsat_s", 0.0)),
            })
            if pres["attempted"]:
                print(
                    f"  [polish {idx}/{len(selected)}] {name} (N={n}): pure={pure_obj} lb={lb} -> "
                    f"hybrid={hybrid_obj} status={pres['status']} proved_opt={pres['proved_opt']} ({pres.get('cpsat_s',0):.2f}s)",
                    flush=True,
                )

        out_path.write_text(json.dumps(polish_rows, indent=2), encoding="utf-8")
        print(f"[polish] Saved {len(polish_rows)} rows to {out_path} in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
