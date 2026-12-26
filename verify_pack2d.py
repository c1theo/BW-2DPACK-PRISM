#!/usr/bin/env python3
"""
Independent Zero-Tolerance Verifier for Official 2D Strip Packing (2D-SPP) and
2D Bin Packing (2D-BPP) Certificates (Hopper-Turton C1..C7, Burke-Kendall N1..N13,
Bengtsson BENG1..BENG10, Berkey-Wang Classes 01..06, Martello-Vigo Classes 07..10).

Oriented (non-rotated, OF) exact integer coordinate verification:
  1. Every input item 0..N-1 placed exactly ONCE with exact (width, height) match.
  2. Strict boundary constraints:
       - 2D-SPP: bin == 0, 0 <= x, 0 <= y, x + w <= W, y + h <= H_used
       - 2D-BPP: 0 <= bin < B_used, 0 <= x, 0 <= y, x + w <= W, y + h <= bin_H
  3. Zero pairwise interior overlaps across ALL placed items within every bin:
       not (x1 < x2 + w2 and x2 < x1 + w1 and y1 < y2 + h2 and y2 < y1 + h1)
  4. Exact objective parity (H_used for 2D-SPP, B_used for 2D-BPP) with 0 drift vs claimed_obj.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class Pack2DInstance:
    name: str
    problem_type: str  # "2D-SPP" or "2D-BPP"
    bin_w: int
    bin_h: int
    items: List[Tuple[int, int]]  # (w, h) for item 0..N-1


def load_pack2d_instance(bins_csv: Path, items_csv: Path, problem_type: str) -> Pack2DInstance:
    b_rows = list(csv.DictReader(bins_csv.read_text(encoding="utf-8").splitlines()))
    i_rows = list(csv.DictReader(items_csv.read_text(encoding="utf-8").splitlines()))
    bin_w = int(float(b_rows[0]["WIDTH"]))
    bin_h = int(float(b_rows[0]["HEIGHT"]))
    items: List[Tuple[int, int]] = []
    for r in i_rows:
        w = int(float(r["WIDTH"]))
        h = int(float(r["HEIGHT"]))
        copies = int(float(r["COPIES"])) if r.get("COPIES") else 1
        for _ in range(copies):
            items.append((w, h))
    name = bins_csv.name.replace("_bins.csv", "")
    return Pack2DInstance(name=name, problem_type=problem_type, bin_w=bin_w, bin_h=bin_h, items=items)


def verify_pack2d_solution(
    inst: Pack2DInstance,
    placements: List[Dict[str, int]],
    claimed_obj: Optional[int] = None,
) -> Dict[str, object]:
    """
    Each placement dict has keys: id, bin, x, y, w, h (exact integers).
    """
    errors: List[str] = []
    n = len(inst.items)
    seen = bytearray(n)
    by_bin: Dict[int, List[Tuple[int, int, int, int, int]]] = {}

    boundary_violations = 0
    dim_mismatches = 0
    dup_items = 0
    oob_items = 0
    max_y = 0

    for pl in placements:
        iid = int(pl["id"])
        b = int(pl["bin"])
        x = int(pl["x"])
        y = int(pl["y"])
        w = int(pl["w"])
        h = int(pl["h"])

        if iid < 0 or iid >= n:
            oob_items += 1
            if oob_items <= 5:
                errors.append(f"Item ID {iid} out of range 0..{n-1}")
            continue
        if seen[iid]:
            dup_items += 1
            if dup_items <= 5:
                errors.append(f"Duplicate placement of item {iid}")
            continue
        seen[iid] = 1

        exp_w, exp_h = inst.items[iid]
        if w != exp_w or h != exp_h:
            dim_mismatches += 1
            if dim_mismatches <= 5:
                errors.append(f"Item {iid} dimension mismatch: got ({w},{h}), expected ({exp_w},{exp_h})")

        if inst.problem_type == "2D-SPP":
            if b != 0 or x < 0 or y < 0 or x + w > inst.bin_w:
                boundary_violations += 1
                if boundary_violations <= 5:
                    errors.append(f"2D-SPP boundary violation on item {iid}: bin={b} ({x},{y},{w},{h}) W={inst.bin_w}")
            if y + h > max_y:
                max_y = y + h
        else:
            if b < 0 or x < 0 or y < 0 or x + w > inst.bin_w or y + h > inst.bin_h:
                boundary_violations += 1
                if boundary_violations <= 5:
                    errors.append(
                        f"2D-BPP boundary violation on item {iid}: bin={b} ({x},{y},{w},{h}) W={inst.bin_w} H={inst.bin_h}"
                    )

        by_bin.setdefault(b, []).append((x, y, x + w, y + h, iid))

    missing_items = n - sum(seen)
    if missing_items > 0:
        errors.append(f"Missing {missing_items} unplaced items out of {n}")

    # Sweep-line exact pairwise non-overlap check per bin (O(k log k + overlaps), fast even for N=3,152!)
    overlaps = 0
    for b, rects in by_bin.items():
        rects.sort(key=lambda r: (r[0], r[1]))
        k = len(rects)
        for i in range(k):
            x1, y1, r1, t1, id1 = rects[i]
            for j in range(i + 1, k):
                x2, y2, r2, t2, id2 = rects[j]
                if x2 >= r1:
                    break
                if y1 < t2 and y2 < t1:
                    overlaps += 1
                    if overlaps <= 5:
                        errors.append(
                            f"Overlap in bin {b} between item {id1} ({x1},{y1},{r1-x1},{t1-y1}) "
                            f"and item {id2} ({x2},{y2},{r2-x2},{t2-y2})"
                        )

    if overlaps > 5:
        errors.append(f"... total {overlaps} overlapping item pairs")

    bins_used = len(by_bin)
    verified_obj = max_y if inst.problem_type == "2D-SPP" else bins_used
    if claimed_obj is not None and verified_obj != claimed_obj:
        errors.append(f"Objective drift: verified={verified_obj}, claimed={claimed_obj}")

    return {
        "valid": len(errors) == 0,
        "instance": inst.name,
        "problem_type": inst.problem_type,
        "n_items": n,
        "placed_items": sum(seen),
        "verified_obj": verified_obj,
        "overlaps": overlaps,
        "boundary_violations": boundary_violations,
        "dim_mismatches": dim_mismatches,
        "missing_items": missing_items,
        "dup_items": dup_items,
        "oob_items": oob_items,
        "errors": errors,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent 2D-SPP / 2D-BPP Certificate Verifier")
    ap.add_argument("--bins-csv", required=True, type=Path)
    ap.add_argument("--items-csv", required=True, type=Path)
    ap.add_argument("--cert", required=True, type=Path)
    args = ap.parse_args()

    cdata = json.loads(args.cert.read_text(encoding="utf-8"))
    inst = load_pack2d_instance(args.bins_csv, args.items_csv, str(cdata["problem_type"]))
    res = verify_pack2d_solution(inst, cdata["placements"], claimed_obj=int(cdata["obj"]))
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
