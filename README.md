# MRCT · 四台麦克纳姆轮移动机械臂协同搬运

四台 Summit XLS / Panda 移动机械臂在 MuJoCo 中共同搬运一块 12 kg 的板。这里比较的是一个具体问题：**动力学内环不变，只用内力修正腕部参考，搬运会有什么不同？** 两套方案使用相同的三自由度平面底盘（$x,y,\psi$）、七轴臂、抓点、板轨迹和参数辨识力矩控制器。

[![左：参数辨识；右：观测器、导纳与能量罐接入同一参数辨识内环。点击观看同步视频。](docs/videos/transport-comparison.jpg)](docs/videos/transport-comparison.mp4)

[观看 30 秒同步视频](docs/videos/transport-comparison.mp4) · [六分量内力对比](docs/figures/internal-wrench-6x2.png) · [验证范围](docs/VALIDATION.md)

## 选择方案

| 运行配置 | 腕部参考如何生成 | 底盘跟踪什么 |
| --- | --- | --- |
| [Parameter_Estimation](config/Parameter_Estimation.yaml) | Ren 的分布式轨迹分配器生成名义抓点参考；实测内力只用于诊断 | 名义抓点对应的平面参考 |
| [Observer_Admittance_PE](config/Observer_Admittance_PE.yaml) | Zeng 的分布式期望轨迹观测器生成名义参考；各腕部依据上一求解步的六维内力误差，通过变刚度导纳和各自的能量罐修正参考 | **修正前**的名义平面参考 |

第二套是混合方案，不使用 Zeng 的神经力矩律。视频中的 **MK40** 指混合方案的导纳虚拟惯量、初始刚度均为原试验设定的 40 倍，不是把底盘或力矩增益放大 40 倍。

## 快速启动

在包含 `main.py` 的仓库根目录运行。以下以 Windows PowerShell、Python 3.10 为例；MuJoCo 版本固定在 [requirements.txt](requirements.txt)。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 先确认模型、网格和两个控制器能装配；不步进，不保存文件
python main.py --config config/Parameter_Estimation.yaml --check-config
python main.py --config config/Observer_Admittance_PE.yaml --check-config

# 运行完整搬运，二选一；不带 --viewer 则不打开交互窗口
python main.py --config config/Parameter_Estimation.yaml --viewer
python main.py --config config/Observer_Admittance_PE.yaml --viewer
```

`python main.py` 默认运行参数辨识方案。两套配置都是 **30 s 仿真时间、1 ms 物理步长**；板从约 0.650 m 的抓取初态跟踪 0.975 m 的高度参考，偏航谐波幅值为 0.2 rad。轨迹在 [shared_transport.yaml](config/shared_transport.yaml) 中只定义一次。因为板的初态高度是约 0.650 m、参考从 0.975 m 开始，全程误差会包含 **32.5 cm 的初始高度差**；用时序误差图查看搬运过程，不要把包含初值的全程汇总误读成稳态精度。`--duration` 只截取运行时长，不压缩轨迹。

查看器和场景快照需要 OpenGL。没有图形环境时可以只保存数值：

```powershell
python main.py --config config/Observer_Admittance_PE.yaml --no-viewer --no-plots --duration 0.1
```

## 控制与动力学辨识

![控制架构：两条参考生成路径进入同一套腕部、避障、底盘任务分配和 PE 力矩内环](docs/figures/control-architecture.svg)

- **任务分配。** 腕部协同搬运优先，避障在腕部任务的零空间中执行，底盘平面跟踪排在其后。底盘不是六自由度；六维的是板和腕部的位姿，以及在板心表示的力与力矩。
- **在线辨识。** 每台机器人的 $Y_{d,i}$ 有 10 行（底盘 3 + 关节 7）、90 列（聚合底盘、七个连杆和负载各 10 个惯参）。质量、一阶矩和惯量参与更新；轮、手及电机转子惯量按已知项处理。更新由运动误差驱动，不能据此断言 90 个参数可独立收敛到真值。
- **内力。** 四腕的力与力矩先换算到同一板心、同一坐标轴，再扣除各自的搬运载荷。当前四机等分，按 Ren 记为 $F_{I,i}=F_{ce,i}-\tfrac14\sum_{j=1}^{4}F_{ce,j}$，按 Zeng 记为 $\boldsymbol F_{i,I}=\boldsymbol F_{i,r}-\tfrac14\sum_{j=1}^{4}\boldsymbol F_{j,r}$。四臂内力之和为零是分解恒等式，**不等于每条臂的内力为零**。

逐式核对请读 [Parameter_Estimation：公式与源码](Parameter_Estimation.md) 和 [Observer_Admittance_PE：公式与源码](Observer_Admittance_PE.md)。[实现边界](docs/PAPER_IMPLEMENTATION.md) 单列了原论文与麦轮模型、任务优先级之间的差异。本仓库是仿真，不是可部署的真机控制器。

## 如何读结果

每次运行新建 `results/<方案名>/<时间戳>/`，不会覆盖已有试验。`--output <目录>` 可指定其他结果父目录。运行数据不随仓库分发。

| 文件 | 核对内容 |
| --- | --- |
| `summary.json`、`config_used.yaml` | 是否完整结束、异常接触、实际步数和本次生效的完整配置 |
| `transport.npz`、`trajectory_error_6d.png` | 板的实际/参考位姿及误差；误差是实际减参考，位置图用 cm，姿态图用 ° |
| `internal_wrench_full_rate.npz`、`internal_wrench_6d.png` | 每个物理步、每条臂的三个力分量（N）和三个力矩分量（N·m），保留正负号 |
| `energy_tank.png` | 仅混合方案：四个腕部的能量罐状态 |

[两方案内力对照图（6×2）](docs/figures/internal-wrench-6x2.png)：左列 PE，右列混合方案；每行是同一个分量，每幅叠加四条臂。比较同一行即可，不需要用 RMS 替代分量。要用自己的两次运行重画，分别传入程序打印的结果目录。以下 PowerShell 示例取两套方案各自最近一次运行（应为相同时长、完整结束）：

```powershell
$pe = (Get-ChildItem results/Parameter_Estimation -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
$hybrid = (Get-ChildItem results/Observer_Admittance_PE -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
python tools/compare_wrenches.py "$pe" "$hybrid" --output results/internal-wrench-6x2.png
```

重新录制视频需要可离屏渲染的 OpenGL 环境，以及在 `PATH` 中、支持 `libx264` 的 FFmpeg。此命令会重跑两套仿真并生成 MP4 和同名 JPG，不需要旧日志：

```powershell
python tools/record_comparison.py --output results/transport-comparison.mp4
python -m unittest discover -s tests
```

## 仓库导航

| 目录 | 内容 |
| --- | --- |
| [config/](config/) | 两个方案入口；`base.yaml`、`shared_transport.yaml` 仅供继承 |
| [model/](model/) | MJCF 场景、机器人、板和网格 |
| [src/algorithms/](src/algorithms/) | PE 内环与观测器、混合参考层；[src/](src/) 另含仿真循环、任务优先级和结果记录 |
| [tests/](tests/) · [tools/](tools/) | 回归测试、对照图和录屏工具 |
| [docs/](docs/) | 理论说明、验证方法、架构图与精选演示 |

**论文**：[Ren、Sosnowski、Hirche，IEEE T-RO (2020)](https://doi.org/10.1109/TRO.2020.2971416)；[Zeng 等，IEEE TNNLS (2025)](https://doi.org/10.1109/TNNLS.2024.3478215)。仓库不附论文 PDF。

**授权**：本仓库的项目代码采用 [MIT 许可证](LICENSE)。第三方模型网格不因随仓库提供而自动获得同一授权；网格与演示素材的来源及再分发状态见[资源说明](docs/ASSETS.md)。
