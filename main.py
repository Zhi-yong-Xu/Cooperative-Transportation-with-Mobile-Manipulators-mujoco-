"""MRCT 协同搬运仿真：用 --config 选择搬运方案。"""
import argparse
from pathlib import Path
from typing import Sequence

from src.config import ROOT, load_config
from src.registry import algorithm_registry
from src.simulation import Simulator


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config', type=Path, default=ROOT / 'config' / 'Parameter_Estimation.yaml',
        help='方案配置（默认 Parameter_Estimation.yaml）',
    )
    parser.add_argument('--check-config', action='store_true', help='装配模型与控制节点，不步进或写结果')
    parser.add_argument('--duration', type=float, help='覆盖仿真时长，单位为秒，不改变轨迹参数')
    parser.add_argument('--output', type=Path, help='结果父目录，相对路径从当前工作目录解析')
    parser.add_argument('--viewer', action=argparse.BooleanOptionalAction, help='打开或关闭 MuJoCo 窗口')
    parser.add_argument('--plots', action=argparse.BooleanOptionalAction, help='生成或跳过诊断图与场景快照')
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(
        args.config, viewer=args.viewer, plots=args.plots, duration=args.duration, output=args.output,
    )
    sim = Simulator(cfg)
    print(
        f"{cfg['name']} | {cfg['algorithm']['type']} | 可用算法族: {', '.join(algorithm_registry.available)} | "
        f"{sim.steps} steps × {sim.dt:g} s", flush=True,
    )
    if args.check_config:
        print('配置、模型和控制节点装配通过。')
        return 0

    result, status = sim.run()
    if result is not None:
        print(f'结果: {result}')
    return {'interrupted': 130, 'invalid_physics': 1}.get(status, 0)


if __name__ == '__main__':
    raise SystemExit(main())
