"""Plot four arms' signed internal wrench components from two completed MRCT runs."""
import argparse
import json
from pathlib import Path

import numpy as np


def read_run(directory, expected):
    import yaml

    config = yaml.safe_load((directory / 'config_used.yaml').read_text(encoding='utf-8'))
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    if config['algorithm']['type'] != expected or summary['status'] != 'completed':
        raise ValueError(f'{directory}: expected a completed {expected} run')
    with np.load(directory / 'internal_wrench_full_rate.npz', allow_pickle=False) as data:
        time, wrench = data['time'], data['internal_wrench']
    if (time.ndim != 1 or not len(time) or len(time) != summary['physics_steps']
            or wrench.shape != (len(time), 4, 6) or not np.isfinite(time).all()
            or not np.isfinite(wrench).all() or not (np.diff(time) > 0).all()):
        raise ValueError(f'{directory}: expected full-rate, finite data for four arms and six components')
    return time, wrench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pe', type=Path, help='parameter_estimation run directory')
    parser.add_argument('hybrid', type=Path, help='observer_admittance_pe run directory')
    parser.add_argument('--output', type=Path, default=Path('results/internal_wrench_comparison.png'))
    args = parser.parse_args()
    if args.output.suffix.lower() != '.png':
        parser.error('--output must be a .png file')
    runs = (read_run(args.pe, 'parameter_estimation'), read_run(args.hybrid, 'observer_admittance_pe'))
    t0, t1 = runs[0][0], runs[1][0]
    if t0.shape != t1.shape or not np.allclose(t0, t1, rtol=0, atol=1e-9):
        parser.error('runs must cover the same physical steps')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(6, 2, figsize=(13, 15), sharex=True, sharey='row', layout='constrained')
    for col, ((time, wrench), title) in enumerate(zip(runs, ('Parameter estimation', 'Observer + admittance + PE torque control'))):
        axes[0, col].set_title(title)
        axes[-1, col].set_xlabel('Time [s]')
        for row, component in enumerate(('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')):
            ax = axes[row, col]
            for arm in range(4):
                ax.plot(time, wrench[:, arm, row], lw=0.8, label=f'Arm {arm + 1}')
            if col == 0:
                ax.set_ylabel(f"{component} [{'N' if row < 3 else 'N·m'}]")
            ax.grid(alpha=0.25)
    axes[0, 0].legend(ncols=2)
    fig.suptitle('Signed internal wrench at the board centre')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(args.output)


if __name__ == '__main__':
    main()
