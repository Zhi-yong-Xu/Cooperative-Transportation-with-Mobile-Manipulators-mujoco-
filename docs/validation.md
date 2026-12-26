# 运行验证与结果解读

## 可复现检查

在仓库根目录运行：

```powershell
python -m unittest discover -s tests
python main.py --config config/parameter_estimation.yaml --check-config
python main.py --config config/observer_admittance_pe.yaml --check-config
```

本次文档与命名整理后，41 项单元/集成测试通过，两套配置装配检查通过。完整对照视频和三张发布图可由同一命令重新生成：

```powershell
python tools/record_comparison.py
```

该工具须在图形环境支持 MuJoCo 离屏渲染，并在 `PATH` 提供支持 `libx264` 的 FFmpeg。它会对两套公开配置各完成一次全时长仿真，核对共享时间网格，再生成对照视频、封面和三张 PNG；运行过程的 NPZ 留在临时目录，不作为仓库数据。

## 当前配置的全时长运行

本次两套正式配置各完成 30 s、30,000 个 1 ms 物理步。表中只核对运行完成、步数和接触审计；误差与内力请查看六轴全时序图。

| 配置 | 状态 | 物理步数 | 五类异常接触步数 |
|---|---|---:|---:|
| `parameter_estimation` | `completed` | 30,000 | 均为 0 |
| `observer_admittance_pe` | `completed` | 30,000 | 均为 0 |

接触类别为 `self_collision`、`robot_robot`、`payload_bypass`、`unexpected_ground` 和 `other`。该审计表示本次数值仿真未记录这些分类下的异常接触，不构成连续空间避碰或实机安全证明。

## 结果变量定义

单独执行 `main.py` 时，正式仿真结果按 `results/<配置名>/<时间戳>/` 保存。阅读时先确认 `summary.json` 的 `status` 为 `completed` 且 `physics_steps` 与配置时长/时间步长相符；提前终止或只跑 `--duration` 的短测不能替代全时长结果。

| 文件 | 核对内容 |
|---|---|
| `summary.json` | 完成状态、物理步数、接触审计、误差汇总和能量罐审计（混合方案）。 |
| `config_used.yaml` | 本次实际加载的合并配置，而不只是最外层 YAML。 |
| `transport.npz` | 降采样的板位姿/参考、腕部任务、底盘任务和方案特有信号。混合方案的 `desired_observer_error` 顺序是 `(样本, 机器人, 状态阶次, 六维分量)`，状态阶次依次为位姿、速度、加速度。 |
| `internal_wrench_full_rate.npz` | 每个物理步的 `internal_wrench`，形状 `(步数, 4, 6)`；末维是三轴世界力和相对板心的三轴力矩，均带符号。 |
| `trajectory_error_6d.png` | 板六维实际位姿减参考；角度为包裹后的最短角度差。 |
| `internal_wrench_6d.png` | 单次运行中四台机械臂各自的六分量内力。 |

混合方案的 `internal_used[1:]` 对应上一求解步的 `internal_wrench[:-1]`；第一个样本来自初态控制求解。两方案的六分量对照图按相同分量对齐，每格叠加四台机械臂的带符号完整时序。

## 解释边界

当前共享轨迹的参考板高度为 0.975 m，模型抓取初始板高度约为 0.650 m。因而启动阶段约 0.325 m 的初始高度差是本工况设定的一部分；全时程误差图会保留这段初始瞬态，不能把启动误差直接解释成稳态误差。

接触审计只报告本次 MuJoCo 数值求解中被归类的接触事件。四机内力代数和为零是分解定义性质，不代表每个机器人承受的内力都趋零；需要同时查看各臂六分量时序。
