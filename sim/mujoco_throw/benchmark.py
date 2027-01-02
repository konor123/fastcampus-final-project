"""MJX batched throughput benchmark CLI (SPEC-410 REQ-SIM-004)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata as md
import json
from pathlib import Path
import platform
import socket
import sys
import time
from typing import Any

import jax
import mujoco
import numpy as np

from sim.mujoco_throw.constants import DEFAULT_DT_S, OUTCOME_NAMES
from sim.mujoco_throw.env import ThrowSimMJX
from sim.mujoco_throw.scene import SpecimenGeometry


def _pkg_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def _block_tree(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def run_benchmark(
    batches: list[int],
    *,
    duration_s: float = 1.2,
    dt_s: float = DEFAULT_DT_S,
    integrator: str = "RK4",
    repeats: int = 3,
    shape: str = "capsule",
    max_batch_seconds: float = 60.0,
) -> dict[str, Any]:
    devs = jax.devices()
    backend = jax.default_backend()
    device_list = [
        {"repr": str(d), "platform": d.platform, "device_kind": getattr(d, "device_kind", "")}
        for d in devs
    ]

    specimen = SpecimenGeometry(shape=shape)  # type: ignore[arg-type]
    sim = ThrowSimMJX(specimen=specimen, dt_s=dt_s, integrator=integrator, duration_s=duration_s)

    results: list[dict[str, Any]] = []
    skipped_reason: str | None = None

    for b in batches:
        if skipped_reason is not None:
            results.append({"batch_size": b, "skipped": True, "reason": skipped_reason})
            continue

        batch_inputs = sim.make_batch_inputs(b, seed=42)
        _block_tree(batch_inputs)

        before_compiles = sim.recompile_count
        t0 = time.perf_counter()
        out0 = sim.rollout_batch(batch_inputs)
        _block_tree(out0)
        compile_plus_first_s = time.perf_counter() - t0
        first_compiles = sim.recompile_count - before_compiles

        steady_times: list[float] = []
        steady_compiles_before = sim.recompile_count
        outcomes_np = np.asarray(out0["outcome"])
        tunnels = int(np.sum(np.asarray(out0["wall_tunnel_count"])))
        finite_ok = bool(np.all(np.isfinite(np.asarray(out0["final_qpos"]))) and np.all(np.isfinite(np.asarray(out0["final_qvel"]))))

        for _ in range(repeats):
            ts = time.perf_counter()
            out_r = sim.rollout_batch(batch_inputs)
            _block_tree(out_r)
            steady_times.append(time.perf_counter() - ts)
        steady_compiles = sim.recompile_count - steady_compiles_before

        mean_s = float(np.mean(steady_times))
        throws_per_s = float(b / mean_s) if mean_s > 0.0 else 0.0
        env_steps_per_s = float((b * sim.n_steps) / mean_s) if mean_s > 0.0 else 0.0
        counts = {OUTCOME_NAMES[k]: int(np.sum(outcomes_np == k)) for k in sorted(OUTCOME_NAMES)}

        results.append(
            {
                "batch_size": int(b),
                "skipped": False,
                "compile_plus_first_s": round(compile_plus_first_s, 4),
                "steady_mean_s": round(mean_s, 5),
                "steady_times_s": [round(x, 5) for x in steady_times],
                "throws_per_s": round(throws_per_s, 2),
                "env_steps_per_s": round(env_steps_per_s, 1),
                "first_recompile_delta": int(first_compiles),
                "steady_recompile_delta": int(steady_compiles),
                "wall_tunnel_count": tunnels,
                "finite_ok": finite_ok,
                "outcomes": counts,
            }
        )

        if mean_s > max_batch_seconds:
            skipped_reason = f"previous batch {b} steady time {mean_s:.1f}s exceeded cap {max_batch_seconds:.1f}s"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "versions": {
            "mujoco": mujoco.__version__,
            "mujoco-mjx": _pkg_version("mujoco-mjx"),
            "jax": jax.__version__,
            "jaxlib": _pkg_version("jaxlib"),
            "jax-rocm10-plugin": _pkg_version("jax-rocm10-plugin"),
            "jax-rocm10-pjrt": _pkg_version("jax-rocm10-pjrt"),
            "flax": _pkg_version("flax"),
            "optax": _pkg_version("optax"),
            "onnxruntime": _pkg_version("onnxruntime"),
        },
        "jax_backend": backend,
        "jax_devices": device_list,
        "dt_s": dt_s,
        "integrator": integrator,
        "duration_s": duration_s,
        "n_steps": sim.n_steps,
        "shape": shape,
        "repeats": repeats,
        "results": results,
    }


def format_markdown(report: dict[str, Any]) -> str:
    devs = ", ".join(f"{d['repr']} ({d['device_kind']})" for d in report["jax_devices"])
    lines = [
        f"# MJX Throwing Benchmark ({report['host']}, backend={report['jax_backend']})",
        "",
        f"- Timestamp (UTC): `{report['timestamp_utc']}`",
        f"- Host: `{report['host']}` (`{report['platform']}`)",
        f"- Python: `{report['python']}`",
        f"- Backend: `{report['jax_backend']}` / Devices: `{devs}`",
        f"- Config: `shape={report['shape']}`, `dt={report['dt_s']} s`, `integrator={report['integrator']}`, `duration={report['duration_s']} s`, `n_steps={report['n_steps']}`, `repeats={report['repeats']}`",
        "",
        "| Batch | Compile+1st (s) | Steady mean (s) | Throws/s | Env-steps/s | Recompiles (1st/steady) | Tunnels | Finite |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["results"]:
        if row.get("skipped"):
            lines.append(f"| {row['batch_size']} | skipped | skipped | – | – | – | – | {row['reason']} |")
            continue
        lines.append(
            f"| {row['batch_size']} | {row['compile_plus_first_s']:.4f} | {row['steady_mean_s']:.5f} "
            f"| {row['throws_per_s']:.2f} | {row['env_steps_per_s']:.1f} "
            f"| {row['first_recompile_delta']}/{row['steady_recompile_delta']} "
            f"| {row['wall_tunnel_count']} | {row['finite_ok']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark batched MJX throwing rollouts.")
    ap.add_argument("--batches", default="64,128,256,512,1024,2048")
    ap.add_argument("--duration", type=float, default=1.2)
    ap.add_argument("--dt", type=float, default=DEFAULT_DT_S)
    ap.add_argument("--integrator", choices=("Euler", "RK4"), default="RK4")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--shape", choices=("capsule", "box", "sphere", "compound_pet"), default="capsule")
    ap.add_argument("--max-batch-seconds", type=float, default=60.0)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    report = run_benchmark(
        batches,
        duration_s=args.duration,
        dt_s=args.dt,
        integrator=args.integrator,
        repeats=args.repeats,
        shape=args.shape,
        max_batch_seconds=args.max_batch_seconds,
    )
    md_text = format_markdown(report)
    print(md_text)

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md_text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
