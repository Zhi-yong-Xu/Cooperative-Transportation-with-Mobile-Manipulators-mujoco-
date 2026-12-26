# 模型、图片与演示素材

| 路径 | 内容 |
|---|---|
| [`model/`](../model/) | 四台移动机械臂、麦克纳姆底盘、被搬运板的 MuJoCo MJCF。 |
| [`model/meshes/`](../model/meshes/) | MJCF 运行所需的可视和碰撞网格。模型资产文件名按 MJCF 引用保留，没有为了 Python 命名风格而重命名。 |
| [`figures/control_architecture.svg`](figures/control_architecture.svg) | 两类参考生成路径、共同任务优先级、共同力矩内环和反馈关系。 |
| [`figures/desired_observer_error.png`](figures/desired_observer_error.png) | 混合方案的六轴分布式期望轨迹观测器位姿误差。 |
| [`figures/transport_error.png`](figures/transport_error.png) | 两方案的六轴板位姿跟踪误差。 |
| [`figures/internal_wrench_comparison.png`](figures/internal_wrench_comparison.png) | 两方案各机械臂六个带符号内力分量，六行两列对照。 |
| [`videos/transport_comparison.mp4`](videos/transport_comparison.mp4) 与 `.jpg` | 同初态、同板参考的 MuJoCo 同步回放和视频封面。 |

代码采用 [`LICENSE`](../LICENSE) 中的 MIT 条款。现有交接材料没有提供模型网格的完整上游来源/授权清单；不能从网格随代码出现或文件名推定其可按 MIT 再分发。发布者仍需核实第三方模型资产及演示画面的授权；代码许可证不替代网格许可。
