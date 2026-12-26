# 验证与结果解读

## 复查方法

在仓库根目录执行 `python -m unittest discover -s tests`。测试覆盖两个 YAML 入口、共同轨迹与导数、底盘平面约束、避障任务优先级、动力学回归、共同取矩点的内力分解，以及混合方案的导纳时序与能量罐。输出图片的测试使用 MuJoCo 离屏渲染。

要核对完整工况，请按 [README](../README.md) 分别运行两个正式配置，不要设置 `--duration`。先看 `summary.json` 的 `status` 和 `physics_steps`：默认工况应为 `completed`、30,000 步；短跑或提前退出不能作为全程结果。再看 `contacts` 各类别的初始接触与异常接触步数，以及板跟踪误差和各腕内力。零异常接触仅指本次仿真中被审计的接触，不是连续空间的安全证明。

`internal_wrench_full_rate.npz` 中 `internal_wrench` 的形状是 `(物理步数, 4, 6)`，顺序为三个世界轴力、三个关于板质心的力矩。混合方案的 `internal_used[1:]` 应等于 `internal_wrench[:-1]`，起步使用初态求解的载荷。用 [compare_wrenches.py](../tools/compare_wrenches.py) 读取两次正式运行可重画六行两列的对比，不对单臂信号取 RMS。

## 发布版本的全时长检查

2026-12-26 使用当前发布文件在独立副本中复跑，两个配置各完成 30,000 个物理步。`self_collision`、`robot_robot`、`payload_bypass`、`unexpected_ground`、`other` 五项均为 0 个异常接触步。

| 配置 | 结束状态 | 步数 | 仿真结束时板的位置误差 |
| --- | --- | ---: | ---: |
| `Parameter_Estimation` | `completed` | 30,000 | 2.30 cm |
| `Observer_Admittance_PE` | `completed` | 30,000 | 2.06 cm |

这组数据只核对入口、仿真完整结束和接触审计；不构成论文收敛性或实机安全证明。板的高度参考与初始抓取高度相差 32.5 cm，因此勿将包含初始化阶段的全程指标读成稳态误差。

## 演示来源

[视频](videos/transport-comparison.mp4) 回放同一初态和参考下的 PE 与混合 MK40 仿真（0–30 s，20 fps），不是实机录像。视频与封面作为发布素材保留；生成它们的旧调参目录不属于运行依赖。[录制工具](../tools/record_comparison.py) 可从正式配置重新仿真和渲染。
