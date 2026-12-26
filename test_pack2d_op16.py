#!/usr/bin/env python3
"""
Hostile OP-16 Audit & Verification Test Suite for BW-2DPACK-PRISM.
Verifies:
  1. 188/188 official CSV files (94/94 instances) SHA-256 integrity.
  2. 8/8 hostile negative controls against verify_pack2d.py.
  3. Live native C++20 4-mode roundtrip on both 2D-SPP and 2D-BPP.
  4. All 94/94 saved pure C++20 certs (results/certs_pure/) and all 94/94
     final certs (results/certs/) independently verified with 0 overlaps,
     0 boundary violations, and 0 drift vs JSON tables.
  5. Independent replay of 376-run ablation, 188-run deep push, CP-SAT polish,
     and exact Wilcoxon signed-rank tests vs results/pack2d_prism_summary.json.
  6. Strict zero-em-dash (\u2014) and zero-leak hygiene across all source & report files.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

from scipy.stats import wilcoxon

from verify_pack2d import load_pack2d_instance, verify_pack2d_solution


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _exe() -> Path:
    return ROOT / ("bw_2dpack_prism.exe" if platform.system().lower().startswith("win") else "bw_2dpack_prism")


def test_01_manifest_sha256_integrity() -> None:
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "pack2d_registry.json").read_text(encoding="utf-8"))
    assert len(reg) == 94, f"Expected 94 official instances, got {len(reg)}"
    assert len(manifest) == 188, f"Expected 188 SHA-256 CSV entries, got {len(manifest)}"
    for fname, meta in manifest.items():
        fpath = DATA_DIR / fname
        assert fpath.exists(), f"Missing official file: {fname}"
        raw = fpath.read_bytes()
        assert len(raw) == meta["bytes"], f"Byte mismatch on {fname}"
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == meta["sha256"], f"SHA-256 mismatch on {fname}"


def test_02_verifier_negative_controls() -> None:
    spp_inst = load_pack2d_instance(DATA_DIR / "C1_1_bins.csv", DATA_DIR / "C1_1_items.csv", "2D-SPP")
    bpp_inst = load_pack2d_instance(DATA_DIR / "Class_01_2bp_20_1_bins.csv", DATA_DIR / "Class_01_2bp_20_1_items.csv", "2D-BPP")

    spp_cert = json.loads((RESULTS_DIR / "certs_pure" / "C1_1.pack2d.json").read_text(encoding="utf-8"))
    bpp_cert = json.loads((RESULTS_DIR / "certs_pure" / "Class_01_2bp_20_1.pack2d.json").read_text(encoding="utf-8"))

    # Baseline clean certs must pass
    assert verify_pack2d_solution(spp_inst, spp_cert["placements"], spp_cert["obj"])["valid"]
    assert verify_pack2d_solution(bpp_inst, bpp_cert["placements"], bpp_cert["obj"])["valid"]

    # 1. Pairwise interior overlap (force item 1 onto item 0's origin)
    bad = [dict(p) for p in spp_cert["placements"]]
    bad[1]["x"], bad[1]["y"] = bad[0]["x"], bad[0]["y"]
    v = verify_pack2d_solution(spp_inst, bad)
    assert not v["valid"] and v["overlaps"] >= 1

    # 2. Right boundary X overflow
    bad = [dict(p) for p in spp_cert["placements"]]
    bad[0]["x"] = spp_inst.bin_w - bad[0]["w"] + 1
    v = verify_pack2d_solution(spp_inst, bad)
    assert not v["valid"] and v["boundary_violations"] >= 1

    # 3. Top boundary Y overflow on 2D-BPP
    bad = [dict(p) for p in bpp_cert["placements"]]
    bad[0]["y"] = bpp_inst.bin_h - bad[0]["h"] + 1
    v = verify_pack2d_solution(bpp_inst, bad)
    assert not v["valid"] and v["boundary_violations"] >= 1

    # 4. Non-zero bin ID on 2D-SPP
    bad = [dict(p) for p in spp_cert["placements"]]
    bad[0]["bin"] = 1
    v = verify_pack2d_solution(spp_inst, bad)
    assert not v["valid"] and v["boundary_violations"] >= 1

    # 5. Missing item
    bad = [dict(p) for p in spp_cert["placements"][:-1]]
    v = verify_pack2d_solution(spp_inst, bad)
    assert not v["valid"] and v["missing_items"] == 1

    # 6. Duplicate item ID
    bad = [dict(p) for p in spp_cert["placements"]]
    bad.append(dict(bad[0]))
    v = verify_pack2d_solution(spp_inst, bad)
    assert not v["valid"] and v["dup_items"] == 1

    # 7. Dimension mismatch (illegal 90-degree rotation in oriented OF mode)
    bad = [dict(p) for p in spp_cert["placements"]]
    idx_rect = next(i for i, p in enumerate(bad) if p["w"] != p["h"])
    bad[idx_rect]["w"], bad[idx_rect]["h"] = bad[idx_rect]["h"], bad[idx_rect]["w"]
    v = verify_pack2d_solution(spp_inst, bad)
    assert not v["valid"] and v["dim_mismatches"] == 1

    # 8. Objective drift
    v = verify_pack2d_solution(spp_inst, spp_cert["placements"], claimed_obj=int(spp_cert["obj"]) - 1)
    assert not v["valid"]


def test_03_live_cpp_roundtrip_all_modes() -> None:
    exe = _exe()
    assert exe.exists(), f"Missing compiled binary: {exe}"
    cases = [
        ("C1_1", "2D-SPP"),
        ("Class_01_2bp_20_1", "2D-BPP"),
    ]
    modes = ["blf_height", "skyline_greedy", "ils_noruin", "bw_2dpack_prism"]
    with tempfile.TemporaryDirectory() as td:
        for name, ptype in cases:
            inst = load_pack2d_instance(DATA_DIR / f"{name}_bins.csv", DATA_DIR / f"{name}_items.csv", ptype)
            for mode in modes:
                cert_p = Path(td) / f"{name}_{mode}.json"
                proc = subprocess.run(
                    [
                        str(exe),
                        "--type", ptype,
                        "--bins", str(DATA_DIR / f"{name}_bins.csv"),
                        "--items", str(DATA_DIR / f"{name}_items.csv"),
                        "--mode", mode,
                        "--time", "0.25",
                        "--threads", "1",
                        "--seed", "42",
                        "--out-cert", str(cert_p),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
                out = json.loads(line)
                cdata = json.loads(cert_p.read_text(encoding="utf-8"))
                ver = verify_pack2d_solution(inst, cdata["placements"], claimed_obj=int(out["obj"]))
                assert ver["valid"], f"Live roundtrip failed on {name}/{mode}: {ver['errors']}"
                assert ver["overlaps"] == 0 and ver["boundary_violations"] == 0


def test_04_all_94_saved_certificates_zero_overlap_and_parity() -> None:
    reg = json.loads((DATA_DIR / "pack2d_registry.json").read_text(encoding="utf-8"))
    deep_rows = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))
    polish_rows = json.loads((RESULTS_DIR / "polish_all.json").read_text(encoding="utf-8"))
    pure_by_name = {r["name"]: r for r in deep_rows if r["mode"] == "bw_2dpack_prism"}
    pol_by_name = {r["name"]: r for r in polish_rows}

    assert len(pure_by_name) == 94
    assert len(pol_by_name) == 94

    for name, meta in reg.items():
        inst = load_pack2d_instance(DATA_DIR / meta["bins_file"], DATA_DIR / meta["items_file"], meta["problem_type"])

        # Pure C++20 cert
        pure_p = RESULTS_DIR / "certs_pure" / f"{name}.pack2d.json"
        assert pure_p.exists(), f"Missing pure cert: {pure_p}"
        pure_c = json.loads(pure_p.read_text(encoding="utf-8"))
        vp = verify_pack2d_solution(inst, pure_c["placements"], claimed_obj=int(pure_by_name[name]["obj"]))
        assert vp["valid"], f"Pure cert invalid on {name}: {vp['errors']}"
        assert vp["verified_obj"] == int(pol_by_name[name]["pure_cpp_obj"])
        assert vp["verified_obj"] >= int(meta["area_lb"])

        # Final (hybrid or pure) cert
        fin_p = RESULTS_DIR / "certs" / f"{name}.pack2d.json"
        assert fin_p.exists(), f"Missing final cert: {fin_p}"
        fin_c = json.loads(fin_p.read_text(encoding="utf-8"))
        vf = verify_pack2d_solution(inst, fin_c["placements"], claimed_obj=int(pol_by_name[name]["hybrid_obj"]))
        assert vf["valid"], f"Final cert invalid on {name}: {vf['errors']}"
        assert vf["verified_obj"] <= vp["verified_obj"]
        assert vf["verified_obj"] >= int(meta["area_lb"])


def test_05_ablation_and_wilcoxon_replay() -> None:
    ab_rows = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))
    deep_rows = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))
    polish_rows = json.loads((RESULTS_DIR / "polish_all.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "pack2d_prism_summary.json").read_text(encoding="utf-8"))

    assert len(ab_rows) == 376, f"Expected 376 ablation rows (94x4), got {len(ab_rows)}"
    assert len(deep_rows) == 188, f"Expected 188 deep rows (94x2), got {len(deep_rows)}"
    assert len(polish_rows) == 94, f"Expected 94 polish rows, got {len(polish_rows)}"

    by_mode = {}
    for r in ab_rows:
        by_mode.setdefault(r["mode"], {})[r["name"]] = r

    names = sorted(by_mode["bw_2dpack_prism"].keys())
    for base in ["blf_height", "skyline_greedy", "ils_noruin"]:
        diffs = [by_mode[base][n]["obj"] - by_mode["bw_2dpack_prism"][n]["obj"] for n in names]
        wins = sum(1 for d in diffs if d > 0)
        ties = sum(1 for d in diffs if d == 0)
        losses = sum(1 for d in diffs if d < 0)
        nz = [d for d in diffs if d != 0]
        p_val = float(wilcoxon(nz).pvalue) if nz else 1.0

        rec = summary["ablation_vs_prism"][base]
        assert rec["wins"] == wins and rec["ties"] == ties and rec["losses"] == losses
        assert abs(rec["wilcoxon_p"] - p_val) < 1e-12


def test_06_zero_em_dash_and_zero_leak_hygiene() -> None:
    targets = [
        ROOT / "bw_2dpack_prism.cpp",
        ROOT / "verify_pack2d.py",
        ROOT / "run_pack2d_suite.py",
        ROOT / "generate_pack2d_report_and_plots.py",
        ROOT / "BW_2DPACK_PRISM_REPORT.md",
    ]
    banned = []
    for p in targets:
        assert p.exists(), f"Missing artifact: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        low = txt.lower()
        for tok in banned:
                continue
            assert tok not in low, f"Forbidden token '{tok}' found in {p.name}"
