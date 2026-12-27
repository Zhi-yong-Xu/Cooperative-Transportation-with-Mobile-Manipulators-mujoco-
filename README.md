# 四台麦克纳姆轮移动机械臂协同搬运（MRCT）

本仓库在 MuJoCo 中研究四台移动机械臂共同搬运刚性板：每台平台保留麦克纳姆轮的平面三自由度运动，机械臂为七关节 Panda。重点不是把两个控制器包装成不同名称，而是把**协同参考怎样生成、六维内力怎样分解、惯性参数怎样进入回归矩阵，以及这些量怎样走到轮和关节**完整说明。

左侧为参数辨识方案；右侧为分布式期望轨迹观测器加变刚度导纳/能量罐，并共用参数辨识方案的运动分配和力矩内环。视频为调参前基线（`674911b`）的 MuJoCo 回放，用于展示构形与搬运过程；当前参数的定量结果见下方三图。

[![两套控制方案的同步仿真画面；点击观看完整视频](docs/videos/transport_comparison.jpg)](docs/videos/transport_comparison.mp4)

## 仿真结果图

以下三图来自调参后的两次 30 s 仿真。调参前后采用相同模型、参考轨迹和初态，两套方案使用同一条参考，允许各自调整反馈增益。见[搬运与平滑停车验收](docs/validation.md#smooth-parking)。两套默认配置是分别调参后的表现，不是固定所有增益的消融实验。位姿误差定义为“实际值 − 参考值”，旋转误差按最短角度包裹。

| 期望轨迹观测器误差 | 被搬运板位姿跟踪误差 | 六维内力分量 |
|---|---|---|
| [![导纳方案的分布式期望轨迹观测器六维位姿误差](docs/figures/desired_observer_error.png)](docs/figures/desired_observer_error.png) | [![两方案被搬运板六维位姿跟踪误差](docs/figures/transport_error.png)](docs/figures/transport_error.png) | [![两方案内力六分量对照，6 行乘 2 列](docs/figures/internal_wrench_comparison.png)](docs/figures/internal_wrench_comparison.png) |

- **观测器误差**：只对含期望轨迹观测器的混合方案绘制，四台机器人的估计板位姿减公共期望位姿；六格依次为 $x,y,z,\phi,\theta,\psi$。参数辨识方案采用 Ren 的轨迹分配器，不存在同一状态量的期望轨迹观测器，因此不伪造第二组曲线。
- **搬运误差**：被搬运板实际位姿减共同参考；两方案叠加比较。当前板初始高度约为 $0.650\,\mathrm m$，而参考从 $0.975\,\mathrm m$ 开始，因此初始高度瞬态本来就有约 $0.325\,\mathrm m$，不能把整段误差直接解释成稳态误差。
- **内力**：每列一种方案，每行一个相同的力/力矩分量，每个子图叠加四条机械臂的**带符号**曲线。单位分别是 N 和 N·m。满足 $\sum_i F_{i,I}=0$ 是分解性质，不表示每台机器人的 $F_{i,I}$ 都等于零。

### 单独验证停车精度

默认配置仍运行原始 30 s 轨迹，30 s 终点速度不为零。不要用延长 `--duration` 的方式代替平滑停车。下面两条命令使用同一条几何路径：28 s 开始制动，32 s 到原终点并静止，52 s 结束。仅改变参考时间，不切换控制器或重置估计状态。

```powershell
python main.py --config config/parking/parameter_estimation.yaml --no-viewer --no-plots
python main.py --config config/parking/observer_admittance_pe.yaml --no-viewer --no-plots
```

这两次 52 s 仿真中，停车末 5 s 板心误差平均值分别为 **0.763 mm**（参数辨识）和 **0.328 mm**（观测器＋导纳）。这不是原轨迹的运动段误差，亦非零静差证明。

打开结果目录的 `summary.json`：`braking_and_hold` 给出减速及保持期间的单臂内力峰值；`board_pose_residual.fixed_reference_last_5s` 给出最后 5 s 的板心误差、各轴带符号均值及漂移斜率。两种指标都要看，不能用平均误差掩盖冲击。

## 控制框架

![两套参考生成支路、同一任务优先级控制器、参数辨识力矩内环、麦轮与机械臂执行器之间的信号流](docs/figures/control_architecture.svg)

简化信号路径：

1. 被搬运板的共同期望轨迹进入两种参考生成器之一。
2. **参数辨识方案**用分布式轨迹系数更新生成每台机器人的名义抓点参考；**混合方案**用分布式期望轨迹观测器生成板状态，再经几何抓点映射得到名义参考，最后由内力驱动的导纳修正腕部参考。
3. 两方案共用同一套腕部主任务、避障零空间、底盘跟踪子任务，和同一个参数辨识力矩控制器。
4. 十维约化广义力经麦克纳姆轮对偶映射送至四轮力矩，后七个分量送至 Panda 关节。
5. 混合方案把上一物理步求解出的内力误差送入下一步导纳；参数辨识方案中的内力用于诊断与力矩公式，不作为参考修正量。

## 系统、坐标与任务量

共有 $N=4$ 台机器人。第 $i$ 台机器人的**控制用速度坐标**写作

$$
\dot\zeta_i=\begin{bmatrix}v_{x,i}^{b}&v_{y,i}^{b}&\omega_i^{b}&\dot q_{i,1}&\cdots&\dot q_{i,7}\end{bmatrix}^{T}\in\mathbb R^{10}.
$$

前三项是麦克纳姆底盘车体系内的平面速度 $x,y,\psi$，不是非完整约束底盘的“前进速度加偏航速度”；后七项是七个关节速度。单臂腕部任务是六维位姿/速度任务，因此其解析雅可比为 $J_{e,i}\in\mathbb R^{6\times10}$。板的期望/实际位姿均为六维量；这里的“六维板位姿”不表示底盘有六个自由度。

命令按**任务优先级**分配：

$$
\boxed{\text{四腕协同搬运} \;>\; \text{碰撞回避} \;>\; \text{底盘平面参考跟踪}}.
$$

底盘参考跟踪是腕部主任务零空间中的辅助目标，用于让底盘保持在分配给它的平面参考附近并减少机械臂不必要的构形补偿；它不是协同搬运的主要目标，也不能覆盖腕部跟踪或避障。

## 方案一：分布式参数辨识（Parameter Estimation）

理论基线为 Ren、Sosnowski、Hirche 的论文 [*Fully Distributed Cooperation for Networked Uncertain Mobile Manipulators*（IEEE T-RO, 2020）](https://doi.org/10.1109/TRO.2020.2971416)。以下按“期望板轨迹 → 抓点分配 → 闭环任务 → 动力学回归 → 力矩”的顺序说明本仓库实际实现。

### 1. 从一条板轨迹得到四条抓点参考

论文将公共作业轨迹写成已知基函数与未知/待分配系数的乘积：

$$
x_{td}(t)=(I_6\otimes\mathcal F_{tr}(t))\theta_{tr}.
$$

每个节点维护板对齐辅助坐标中的抓点参考 $\hat{\bar x}_{d,i}$。由通信图、根节点指示 $b_i$ 和相邻抓点的几何偏置构造分布式编队误差：

$$
\gamma_i=\sum_{j\in\mathcal N_i}\!\left[\hat{\bar x}_{d,i}-\hat{\bar x}_{d,j}-b_i\bar{\mathcal T}_{ji}-(1-b_i)\hat{\bar{\mathcal T}}_{ji}\right]
+b_i\left(\hat{\bar x}_{d,i}-\bar{\mathcal T}_{ti}-x_{td}\right).
$$

非根节点用该误差调整轨迹系数：

$$
\dot{\hat\theta}_{tr,i}=-\Gamma_{tr,i}(I_6\otimes\mathcal F_{tr})^T\gamma_i,\qquad b_i=0.
$$

对应 Ren 式 (21)、(23)、(24)。其中 $\mathcal N_i$ 为节点 $i$ 的有向邻居集合，$b_i=1$ 仅对参考锚点成立，$\bar{\mathcal T}_{ji}$ 和 $\bar{\mathcal T}_{ti}$ 是由抓点几何与板姿态给出的六维偏移（非根节点的估计偏移带帽号）。$\Gamma_{tr,i}$ 为正定更新增益。节点间的几何偏移随物体姿态变化，不能把“参考位置相减”误当作完整抓点分配。实现与源码逐段解释见[参数辨识方案推导](docs/theory_parameter_estimation.md)。

### 2. 腕部协同误差与底盘子任务

真实腕位姿由腕部运动观测器 $x_{o,i}$ 与参考 $\hat x_{d,i}$ 比较，并积分邻机跟踪误差差值。对应论文误差结构为

$$
e_i=\underbrace{x_{o,i}-\hat x_{d,i}}_{\Delta x_{o,i}}
+\sum_{j\in\mathcal N_i}\int_0^t\varepsilon_i\big(\Delta x_{o,i}-\Delta x_{o,j}\big)\,d\nu,
\qquad S_{x,i}=\dot e_i+\Lambda_i e_i.
$$

机器人速度命令由参考速度、协同耦合和误差反馈生成，再经雅可比逆映射成为十维约化速度。加速度命令包含时变伪逆与零空间投影的导数项，而不是只对速度伪逆乘一次参考加速度。

定义腕部主任务逆映射 $J_{e,i}^{\#}$ 及其零空间投影 $N_{e,i}=I_{10}-J_{e,i}^{\#}J_{e,i}$。底盘的三维任务雅可比记为 $J_{b,i}$。程序先分配腕部主任务，再在其零空间中形成底盘次任务；碰撞回避的距离梯度再投影到主任务零空间，并优先于底盘次任务。投影和它的时间导数均进入参考加速度。当前使用阻尼广义逆的参考任务与避障层所用精确 Moore–Penrose 零空间须区别阅读：**这是本项目的可执行实现，不等同于所有任务在数值上严格正交的理想投影器**。源码见 [`allocate_pe_motion`](src/task_priority.py)。

### 3. 十行、九十列的惯性参数回归矩阵

刚体动力学对惯性参数线性参数化：

$$
\tau_i=Y_{d,i}(\zeta_i,\dot\zeta_i,\dot\zeta_{r,i},\ddot\zeta_{r,i})\,\hat\theta_{d,i}+\text{已知动力学项}+\text{反馈项}.
$$

每个刚体参数块为十个惯性参数
$[m,h_x,h_y,h_z,I_{xx},I_{yy},I_{zz},I_{xy},I_{xz},I_{yz}]^T$，其中 $h=mc$ 是质量一阶矩。当前每台机器人的未知块由**一个聚合底盘、七个 Panda 连杆、被搬运板**构成；轮、手指与电机转子惯量等保留为模型已知项。因此

$$
Y_{d,i}\in\mathbb R^{10\times90}
=\big[\;Y_{\mathrm{chassis},i}\;Y_{1,i}\;\cdots\;Y_{7,i}\;\beta_iY_{\mathrm{board},i}\;\big],\qquad \beta_i=\tfrac14.
\qquad \hat\theta_{d,i}\in\mathbb R^{90}.
$$

行数 10 来自三维底盘控制速度加七个关节；列数 $90=9\times10$ 来自九个待估刚体参数块。程序的机器人自身回归先产生 $10\times80$（底盘和七个连杆），再追加板的 $10$ 列参数块。论文中出现的 $5\times74$ 对应原文另一实验机构/参数划分，**不是可直接套到当前三自由度麦轮加七关节加板模型上的固定维数**。在线更新为

$$
\dot{\hat\theta}_{d,i}=-\Gamma_{d,i}Y_{d,i}^T s_i,
\qquad s_i=\dot\zeta_i-\dot\zeta_{r,i}.
$$

参数随跟踪误差在线调整，但 90 个分量是否各自收敛到真实值仍取决于激励和可辨识性；轨迹误差小不等于每个惯性参数都已辨识正确。

### 4. 内力、鲁棒补偿与执行力矩

Ren 的对象扳手分解记号为 $F_{ce,i}=F_{E,i}+F_{I,i}$。四个腕部测力先旋转到统一世界轴，并将各自力矩移到被搬运板参考点（当前取板心）：

$$
F_{ce,i}=\begin{bmatrix}
f_i\\m_i+(p_{e_i}-p_r)\times f_i
\end{bmatrix},
\qquad
F_{I,i}=F_{ce,i}-\frac14\sum_{j=1}^{4}F_{ce,j}.
$$

这里 $f_i,m_i$ 是腕部测得的力和力矩，$p_{e_i}$ 是腕点，$p_r$ 是板心；第二式是当前四机等分载荷下扣除共同搬运分量的论文内力定义。它具有 $\sum_iF_{I,i}=0$ 的代数性质，却允许每台机器人各自承受非零内力。图中的六个分量是这个板心扳手，不是关节力矩 $\tau_{I,i}$。

执行器命令对应 Ren 式 (28)、(29)、(41)：

$$
\begin{aligned}
\tau_{I,i}&=\hat J_{\phi,i}^T F_{Id,i}-k_{r,i}\hat J_{e,i}^T\hat J_{e,i}s_i,\\
\tau_i&=\tau_{I,i}+Y_{d,i}\hat\theta_{d,i}
-\big(\hat J_{e,i}^{T}K_{s,i}\hat J_{e,i}+K_{\vartheta_i}\big)s_i
+\tau_{\mathrm{known},i},\\
\dot{\hat\theta}_{d,i}&=-\Gamma_{d,i}Y_{d,i}^{T}s_i.
\end{aligned}
$$

本仓库默认期望内力 $F_{Id,i}=0$，所以对应前馈和那组目标内力参数梯度在默认工况下为零；鲁棒项和惯性参数更新仍在执行。$\tau_{\mathrm{known},i}$ 是所选 MuJoCo 模型中的已知动力学/执行器贡献，不是论文额外命名的控制项。

## 方案二：期望轨迹观测器 + 导纳 + 能量罐 + 同一参数辨识内环

理论参考为 Zeng 等的 [*Distributed Neural Adaptive Impedance Control for Cooperative Manipulation With Unknown Objects*（IEEE TNNLS）](https://doi.org/10.1109/TNNLS.2024.3478215)。**本方案只取其期望轨迹观测、变刚度、能量罐和导纳参考层；力矩执行仍沿用上面的 Ren 参数辨识控制器。它不是 Zeng 论文完整控制器复现。**

### 1. 分布式期望轨迹观测器

每台机器人维护期望板位姿、速度、加速度估计 $\hat x_{i,d},\hat v_{i,d},\hat a_{i,d}$。邻接误差（锚点为公共期望轨迹）是

$$
\begin{aligned}
\delta_{\hat x,id}&=\sum_{j\in\mathcal N_i}(\hat x_{i,d}-\hat x_{j,d})+b_i(\hat x_{i,d}-x_d),\\
\delta_{\hat v,id}&=\sum_{j\in\mathcal N_i}(\hat v_{i,d}-\hat v_{j,d})+b_i(\hat v_{i,d}-\dot x_d),\\
\delta_{\hat a,id}&=\sum_{j\in\mathcal N_i}(\hat a_{i,d}-\hat a_{j,d})+b_i(\hat a_{i,d}-\ddot x_d).
\end{aligned}
$$

观测器更新为

$$
\begin{aligned}
\dot{\hat x}_{i,d}&=\hat v_{i,d}-k_{x,i}\operatorname{sig}^{\alpha_i}(\delta_{\hat x,id}),\\
\dot{\hat v}_{i,d}&=\hat a_{i,d}-k_{v,i}\operatorname{sig}^{\beta_i}(\delta_{\hat v,id}),\\
\dot{\hat a}_{i,d}&=-k_{a,i}\operatorname{sign}(\delta_{\hat a,id})-k_{a,i}\operatorname{sig}^{\gamma_i}(\delta_{\hat a,id}),\\
\dot k_{x,i}&=\operatorname{Proj}\!\left(\delta_{\hat x,id}^{T}\Gamma_{1,i}\delta_{\hat x,id}\right),\\
\dot k_{v,i}&=\operatorname{Proj}\!\left(\delta_{\hat v,id}^{T}\Gamma_{2,i}\delta_{\hat v,id}\right),\\
\dot k_{a,i}&=\operatorname{Proj}\!\left(\delta_{\hat a,id}^{T}\Gamma_{3,i}\delta_{\hat a,id}\right).
\end{aligned}
$$

其中 $\operatorname{sig}^{\rho}(u)=|u|^{\rho}\operatorname{sign}(u)$ 按分量作用。节点 1 锚定共同参考，其余节点仅从配置的邻居接收估计；非锚节点的初始板状态估计从零开始。之后用板姿态和已知抓点偏置求名义腕部/底盘参考。图一绘制的是 $\hat x_{i,d}-x_d$；速度和加速度误差也被记录，可在结果目录中继续诊断。完整符号、状态次序与离散更新对应见[观测器与导纳推导](docs/theory_observer_admittance_pe.md)。

### 2. 论文的内力符号与等份分解

Zeng 论文将作用到物体参考点的扳手记为 $\boldsymbol F_{i,r}$，并分解为搬运分量与内力分量：

$$
\boldsymbol F_{i,r}=\boldsymbol F_{i,E}+\boldsymbol F_{i,I},\qquad
\sum_{i=1}^{4}\boldsymbol F_{i,I}=\boldsymbol 0.
$$

在本项目四机、等分载荷 $\lambda_i=1/4$ 的设置下，代码按论文符号实现

$$
\boldsymbol F_{i,I}=\boldsymbol F_{i,r}-\frac14\sum_{j=1}^{4}\boldsymbol F_{j,r},
\qquad
\boldsymbol F_{i,Ie}=\boldsymbol F_{i,I}-\boldsymbol F_{i,Id}.
$$

内力公式始终沿用该论文的原始 $F$ 记号，不再另造扳手变量。$\boldsymbol F_{i,r}$ 与上一节 Ren 表示的板心六维力/力矩，是同一物理端口在两篇论文各自符号下的量；计算前都要先统一坐标轴和取矩点。

### 3. 变刚度、能量罐与导纳参考

令 $\Delta x_i=\hat x_{i,ed}-x_{i,e}$、$\Delta\dot x_i=\dot{\hat x}_{i,ed}-\dot x_{i,e}$。按 Zeng 式 (33) 的误差关系，阻尼按轴设置为

$$
\boldsymbol B_{3,i}=2\sqrt{\boldsymbol M_{3,i}\boldsymbol K_{3,i}},
\qquad
\boldsymbol F_{i,Ie}=\boldsymbol M_{3,i}\Delta\ddot x_i+\boldsymbol B_{3,i}\Delta\dot x_i+\boldsymbol K_{3,i}\Delta x_i.
$$

这是一条内力—实际跟踪误差关系；程序**不拿该式反算测得的内力**。对第 $j$ 个轴，论文的刚度功率候选量包含误差位移、内力与阻尼耗散：

$$
p_{i,j}=\frac12(\Delta x_{i,j})^2\operatorname{Proj}\!\left(\Gamma_{F,ij}|F_{ij,Ie}\Delta x_{i,j}|\right)
-B_{3,ij}(\Delta\dot x_{i,j})^2.
$$

随后按论文的阈值门控和能量罐下界门控更新 $K_{3,ij}$，能量罐则按“阻尼耗散补能、刚度变化消耗/恢复能量”的功率关系更新。目标是让刚度增加受可用能量约束；它不是直接限制内力幅值。当前刚度更新律只有非负增加率和上下边界，没有额外的刚度衰减器。

导纳将参考从名义抓点 $x_{i,ed}$ 修正为腕部命令 $x_{i,c}$：

$$
\boldsymbol M_{3,i}(\ddot x_{i,c}-\ddot x_{i,ed})
+\boldsymbol B_{3,i}(\dot x_{i,c}-\dot x_{i,ed})
+\boldsymbol K_{3,i}(x_{i,c}-x_{i,ed})=-\boldsymbol F_{i,Ie}.
$$

源码对该状态方程使用后向 Euler 形式；测力在 MuJoCo 求解完成后读取，下一物理步使用上一步的内力。底盘子任务仍跟踪**未修正**的名义平面参考，只有腕部参考经导纳修正。当前配置的六轴虚拟惯量对角元为 $(12.8,12.8,12.8,36,36,36)$，初始刚度对角元为 $(880,880,1080,1600,1600,1600)$；对应平移轴和转动轴的单位不同，不能把这两组六维数当作一个无量纲倍率。能量初值为 $10\,\mathrm J$，上下界为 $1$ 和 $100\,\mathrm J$。

**被动性边界：** 论文的端口/坐标假设与本项目模型转换、离散采样和上一物理步反馈并不完全相同；不能把“启用了能量罐”误写成“已证明整个离散闭环被动”。

## 文件结构与约定

仓库自有 Python 模块、测试、配置和文档使用小写 `snake_case`；MJCF 网格保留模型中的原始文件名，以免破坏资产引用。两套公开配置彼此独立但共享场景和搬运轨迹：

```text
config/
  base.yaml
  shared_transport.yaml
  shared_pe.yaml            # 两方案公共模型、辨识先验与控制器设置
  parking/                  # 同一平滑停车工况，非第三种控制器
  parameter_estimation.yaml
  observer_admittance_pe.yaml
model/                         # MuJoCo 场景、四台机器人、板与网格
src/
  algorithms/
    parameter_estimation/      # 分布式抓点分配、腕部运动观测与参数辨识力矩控制
    observer_admittance/       # 期望轨迹观测器、投影、变刚度导纳
    observer_admittance_pe.py  # 混合方案编排；复用 parameter_estimation
  collision_avoidance.py
  task_priority.py
  simulation.py
  analysis.py
tests/                         # 物理接口、公式组件与仿真回归测试
tools/                         # 生成比较视频和三张发布图
README.md
docs/theory_parameter_estimation.md
docs/theory_observer_admittance_pe.md
```

## 安装与运行

要求 Python 3.10+。在仓库根目录的 PowerShell 中：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 检查模型和控制器能否装配，不步进、不写结果
python main.py --config config/parameter_estimation.yaml --check-config
python main.py --config config/observer_admittance_pe.yaml --check-config

# 运行完整仿真（两条命令各自运行一套）
python main.py --config config/parameter_estimation.yaml --viewer
python main.py --config config/observer_admittance_pe.yaml --viewer
```

不打开交互窗口可用 `--no-viewer`；只做短时接口检查可加 `--duration 0.1 --no-plots`。完整默认仿真为 30 s、1 ms 物理步长。视频与三张图可从同一组完整正式配置重新生成（需要可用 OpenGL 离屏渲染器和支持 `libx264` 的 FFmpeg）：

```powershell
python tools/record_comparison.py
```

这条命令完整运行两个配置一次，写入 `docs/videos/transport_comparison.mp4`、同名 `.jpg` 封面，以及 `docs/figures/` 下三张 PNG。它不把中间 NPZ 结果留在仓库。运行测试：

```powershell
python -m unittest discover -s tests
```

## 结果检查与边界

单独运行仿真时，数值结果默认写入 `results/<方案名>/<时间戳>/`。优先检查 `summary.json` 的完成状态、步数和接触审计；`transport.npz` 保存降采样位姿、观测器与控制信号，`internal_wrench_full_rate.npz` 保存每个物理步四台机器人的六维带符号内力。接触审计为本次数值仿真统计，不是连续空间安全证明。

本项目与论文的可比项是控制信号结构和论文公式，不是机构、约束或所有实验假设完全相同：两篇论文原模型并不等于这里的麦克纳姆轮底盘和 Panda；避障零空间是项目任务扩展；混合方案没有使用 Zeng 的神经力矩律；同一 参数辨识力矩内环在两方案间保持不变。更多逐式和移植边界见[参数辨识推导](docs/theory_parameter_estimation.md)、[导纳混合推导](docs/theory_observer_admittance_pe.md)和[实现边界清单](docs/paper_implementation.md)。

**论文**：[Ren、Sosnowski、Hirche, IEEE T-RO 2020](https://doi.org/10.1109/TRO.2020.2971416)；[Zeng 等, IEEE TNNLS 2025](https://doi.org/10.1109/TNNLS.2024.3478215)。**许可证与第三方模型网格再分发说明**见 [LICENSE](LICENSE) 和[资源说明](docs/assets.md)；代码许可证不自动覆盖外部网格。
