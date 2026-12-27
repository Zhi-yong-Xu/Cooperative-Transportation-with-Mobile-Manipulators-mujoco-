"""Build the three publication figures from two complete, time-aligned simulation runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


COMPONENTS = ("X", "Y", "Z", "Roll", "Pitch", "Yaw")
SCHEMES = (
    ("parameter_estimation", "Parameter estimation"),
    ("observer_admittance_pe", "Observer + admittance + energy tank"),
)


def read_run(directory: Path, expected: str) -> dict[str, np.ndarray]:
    config = yaml.safe_load((directory / "config_used.yaml").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if config["algorithm"]["type"] != expected or summary["status"] != "completed":
        raise ValueError(f"{directory}: expected a completed {expected} simulation")

    with np.load(directory / "transport.npz", allow_pickle=False) as archive:
        keys = ('time', 'pose', 'reference', 'desired_observer_error')
        log = {key: archive[key] for key in keys if key in archive}
    with np.load(directory / "internal_wrench_full_rate.npz", allow_pickle=False) as archive:
        force_time = archive["time"]
        internal_wrench = archive["internal_wrench"]

    time, pose, reference = (log[key] for key in ("time", "pose", "reference"))
    if (time.ndim != 1 or not len(time) or pose.shape != (len(time), 6)
            or reference.shape != pose.shape or not np.isfinite(time).all()
            or not np.isfinite(pose).all() or not np.isfinite(reference).all()
            or not (np.diff(time) > 0).all()):
        raise ValueError(f"{directory}: invalid six-dimensional board-pose history")
    if (len(force_time) != summary["physics_steps"]
            or internal_wrench.shape != (len(force_time), 4, 6)
            or not np.isfinite(force_time).all() or not np.isfinite(internal_wrench).all()
            or not (np.diff(force_time) > 0).all()):
        raise ValueError(f"{directory}: invalid full-rate internal-wrench history")
    return {**log, "force_time": force_time, "wrench_full_rate": internal_wrench}


def pose_error(actual: np.ndarray, reference: np.ndarray) -> np.ndarray:
    error = actual - reference
    error[..., 3:] = np.arctan2(np.sin(error[..., 3:]), np.cos(error[..., 3:]))
    return error


def build_figures(parameter_run: Path, hybrid_run: Path, output_dir: Path, *,
                  start_s: float = 0.) -> tuple[Path, Path, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = (read_run(parameter_run, "parameter_estimation"),
            read_run(hybrid_run, "observer_admittance_pe"))
    t0, t1 = runs[0]["time"], runs[1]["time"]
    if t0.shape != t1.shape or not np.allclose(t0, t1, rtol=0, atol=1.e-9):
        raise ValueError("the two runs must use the same logged time grid")
    if not np.allclose(runs[0]['reference'], runs[1]['reference'], rtol=0, atol=1.e-9):
        raise ValueError("the two runs must use the same board reference")
    if not 0. <= start_s < t0[-1]:
        raise ValueError("start time must lie within the simulated interval")
    for run in runs:
        start = np.searchsorted(run['time'], start_s)
        force_start = np.searchsorted(run['force_time'], start_s)
        for key in run:
            run[key] = run[key][force_start if key in ('force_time', 'wrench_full_rate') else start:]
    t1 = runs[1]['time']
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.titlesize": 13})

    # Desired observer: estimate minus the common board reference, four agents per axis.
    error = runs[1].get("desired_observer_error")
    if error is None or error.ndim != 4 or error.shape[0] != len(t1) or error.shape[1:] != (4, 3, 6):
        raise ValueError("hybrid run does not contain the expected (time, robot, state, pose) observer log")
    observer_pose_error = error[:, :, 0, :]
    observer_pose_error = pose_error(observer_pose_error, np.zeros_like(observer_pose_error))
    observer_pose_error[..., :3] *= 100.0
    observer_pose_error[..., 3:] = np.rad2deg(observer_pose_error[..., 3:])
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.6), sharex=True, layout="constrained")
    for component, ax in enumerate(axes.flat):
        for robot in range(4):
            ax.plot(t1, observer_pose_error[:, robot, component], lw=1.0, label=f"Robot {robot + 1}")
        unit = "cm" if component < 3 else "deg"
        ax.set(title=COMPONENTS[component], ylabel=f"Observer error [{unit}]")
        ax.grid(alpha=0.25)
        ax.set_xlabel("Time [s]")
    axes[0, 0].legend(ncols=2, frameon=False)
    fig.suptitle("Desired-trajectory observer pose error (estimate − reference)")
    observer_path = output_dir / "desired_observer_error.png"
    fig.savefig(observer_path, dpi=180)
    plt.close(fig)

    # Board tracking: actual minus the common reference, both schemes in each component panel.
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.6), sharex=True, layout="constrained")
    colors = ("#176b87", "#dc7b26")
    for component, ax in enumerate(axes.flat):
        for run, (_, label), color in zip(runs, SCHEMES, colors, strict=True):
            value = pose_error(run["pose"], run["reference"])[:, component]
            value = 100.0 * value if component < 3 else np.rad2deg(value)
            ax.plot(run["time"], value, color=color, lw=1.15, label=label)
        unit = "cm" if component < 3 else "deg"
        ax.set(title=COMPONENTS[component], ylabel=f"Tracking error [{unit}]")
        ax.grid(alpha=0.25)
        ax.set_xlabel("Time [s]")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Board pose tracking error (actual − reference)")
    transport_path = output_dir / "transport_error.png"
    fig.savefig(transport_path, dpi=180)
    plt.close(fig)

    # Internal wrench: six components × two algorithms, four signed robot traces in every panel.
    fig, axes = plt.subplots(6, 2, figsize=(14.2, 15.6), sharex=True, sharey="row", layout="constrained")
    for column, (run, (_, label)) in enumerate(zip(runs, SCHEMES, strict=True)):
        wrench_time = run["force_time"]
        wrench = run["wrench_full_rate"]
        axes[0, column].set_title(label)
        for component, name in enumerate(("Fx", "Fy", "Fz", "Mx", "My", "Mz")):
            ax = axes[component, column]
            for robot in range(4):
                ax.plot(wrench_time, wrench[:, robot, component], lw=0.65, label=f"Robot {robot + 1}")
            ax.grid(alpha=0.25)
            ax.set_ylabel(f"{name} [{ 'N' if component < 3 else 'N·m' }]")
            if component == 5:
                ax.set_xlabel("Time [s]")
    axes[0, 0].legend(ncols=2, fontsize=8, frameon=False)
    fig.suptitle("Signed internal wrench at the board centre (all four robots)")
    wrench_path = output_dir / "internal_wrench_comparison.png"
    fig.savefig(wrench_path, dpi=180)
    plt.close(fig)
    return observer_path, transport_path, wrench_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameter_run", type=Path)
    parser.add_argument("hybrid_run", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--start-s", type=float, default=0., help="plot only the time window from this second")
    args = parser.parse_args()
    for path in build_figures(args.parameter_run, args.hybrid_run, args.output_dir, start_s=args.start_s):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
