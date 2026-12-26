"""从正式仿真采样 qpos，再用独立 MjData 回放，生成同步对照视频。"""
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402 (standalone tool in tools/)
from src.simulation import Simulator  # noqa: E402

SCHEMES = ('parameter_estimation', 'observer_admittance_pe')
FPS = 20


def capture(name, cache):
    cfg = load_config(ROOT / 'config' / f'{name}.yaml', viewer=False, plots=False, output=cache)
    sim = Simulator(cfg)
    frames = []
    times = []

    def sample(data):
        if data.time + sim.dt * 0.5 >= len(frames) / FPS:
            frames.append(data.qpos.copy())
            times.append(float(data.time))

    result_directory, status = sim.run(on_state=sample)
    if status != 'completed' or len(frames) < 2 or result_directory is None:
        raise RuntimeError(f'{name}: incomplete capture ({status})')
    np.savez_compressed(cache / f'{name}.npz', time=times, qpos=frames)
    return result_directory


def encode(cache, output, names=SCHEMES, *, labels=None):
    """两路使用同一参考跟随相机；板位姿和轨迹小图来自实际记录。"""
    from contextlib import ExitStack
    import subprocess

    import mujoco
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('视频编码需要 PATH 中的 FFmpeg（含 libx264）。')
    width, height = 640, 368  # each panel; fits MuJoCo's default offscreen framebuffer
    top, bottom = 54, 100
    size = (2 * width, top + height + bottom)
    base = (18, 32, 46)
    accents = ('#64ded1', '#ffba7e')
    labels = ('Parameter estimation', 'Observer + admittance + energy tank') if labels is None else labels
    light = '#e7f0f6'
    muted = '#b5c9d4'
    font_path = font_manager.findfont('DejaVu Sans')
    small, medium, large = (ImageFont.truetype(font_path, n) for n in (15, 17, 24))
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 128., -32., 5.1
    output.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        models, poses, renderers, board_ids, paths, clocks, references = [], [], [], [], [], [], []
        for name in names:
            sim = Simulator(load_config(ROOT / 'config' / f'{name}.yaml', viewer=False, plots=False))
            model = sim.model
            data = mujoco.MjData(model)  # rendering never changes control or solver state
            with np.load(cache / f'{name}.npz') as history:
                path, clock = history['qpos'], history['time']
            if not np.allclose(clock, np.arange(len(path)) / FPS, atol=sim.dt * .51, rtol=0):
                raise ValueError(f'{name}: frame times do not match configured rate')
            models.append((model, data))
            board_ids.append(model.body('grasped_object').id)
            poses.append(path)
            clocks.append(clock)
            renderers.append(stack.enter_context(mujoco.Renderer(model, width=width, height=height)))
            paths.append([])
            references.append(np.array([sim.algorithm.trajectory.sample(t).x_W[:3] for t in clock]))
        np.testing.assert_allclose(clocks[0], clocks[1], atol=1.e-8, rtol=0)
        np.testing.assert_allclose(references[0], references[1], atol=1.e-6, rtol=0)
        ref = references[0]
        lo, hi = ref[:, :2].min(axis=0) - .15, ref[:, :2].max(axis=0) + .15
        scale = min(192 / (hi[0] - lo[0]), 69 / (hi[1] - lo[1]))

        def map_xy(offset, xy):
            return (offset + 428 + (xy[0] - lo[0]) * scale, top + height + 83 - (xy[1] - lo[1]) * scale)

        # Half-open [0,T): 600 frames at 20 fps encode exactly 30 seconds.
        n = len(ref) - 1
        command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
                   '-pixel_format', 'rgb24', '-video_size', f'{size[0]}x{size[1]}', '-framerate', str(FPS),
                   '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '20', '-preset', 'fast',
                   '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
            try:
                for j in range(n):
                    image = Image.new('RGB', size, base)
                    draw = ImageDraw.Draw(image)
                    camera.lookat[:] = [*ref[j, :2], .49]
                    for i, name in enumerate(names):
                        off, y = width * i, top + height
                        model, data = models[i]
                        data.qpos[:] = poses[i][j]
                        mujoco.mj_kinematics(model, data)
                        mujoco.mj_camlight(model, data)
                        pos = data.xipos[board_ids[i]]
                        renderers[i].update_scene(data, camera=camera)
                        image.paste(Image.fromarray(renderers[i].render()), (off, top))
                        draw.rectangle((off, 0, off + 5, top - 1), fill=accents[i])
                        draw.text((off + 17, 10), name if labels is None else labels[i], font=large, fill=light)
                        draw.text((off + 520, 17), f'{clocks[i][j]:05.2f} s', font=medium, fill=muted)
                        draw.text((off + 18, y + 9), 'BOARD HEIGHT', font=small, fill=muted)
                        draw.text((off + 18, y + 32), f'{pos[2]:.3f} m', font=large, fill=light)
                        draw.text((off + 18, y + 67), f'Reference   {ref[j, 2]:.3f} m', font=small, fill=muted)
                        draw.text((off + 241, y + 10), 'XY PATH', font=small, fill=muted)
                        draw.text((off + 241, y + 35), 'Planned', font=medium, fill=muted)
                        draw.text((off + 241, y + 61), 'Travelled', font=medium, fill=accents[i])
                        track = paths[i]
                        track.append(map_xy(off, pos))
                        draw.line([map_xy(off, xy) for xy in ref[::3]], fill=muted, width=2)
                        if len(track) > 1:
                            draw.line(track, fill=accents[i], width=2)
                        x, yy = track[-1]
                        draw.ellipse((x-3, yy-3, x+3, yy+3), fill=accents[i])
                    draw.line((width, 0, width, size[1]), fill='#446071', width=2)
                    if j == n // 2:
                        image.save(output.with_suffix('.jpg'), quality=91)
                    writer.stdin.write(image.tobytes())
            finally:
                writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError('FFmpeg 未能完整编码视频')


if __name__ == '__main__':
    import argparse
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--figure-dir', type=Path, default=ROOT / 'docs' / 'figures',
                        help='directory for the observer, transport, and internal-wrench figures')
    args = parser.parse_args()
    names = SCHEMES
    filename = 'transport_comparison.mp4'
    if args.output is None:
        args.output = ROOT / 'docs/videos' / filename
    if not shutil.which('ffmpeg'):
        parser.error('找不到 FFmpeg；请先将支持 libx264 的 FFmpeg 加入 PATH。')
    if args.output.suffix.lower() != '.mp4':
        parser.error('--output 必须是 .mp4 文件')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, TemporaryDirectory(dir=args.output.parent) as staging:
        run_directories = [capture(scheme, Path(tmp)) for scheme in names]
        movie = Path(staging) / args.output.name
        encode(Path(tmp), movie, names)
        from build_readme_figures import build_figures

        for path in build_figures(*run_directories, args.figure_dir):
            print(f'Figure: {path}')
        movie.replace(args.output)
        movie.with_suffix('.jpg').replace(args.output.with_suffix('.jpg'))
