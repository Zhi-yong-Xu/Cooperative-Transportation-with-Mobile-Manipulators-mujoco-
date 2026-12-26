# Parameter_Estimation：从任务分配到轮臂力矩

这是 [parameter_estimation.yaml](../config/parameter_estimation.yaml) **实际运行的闭环**。论文式号指 Ren、Sosnowski、Hirche 的 [Fully Distributed Cooperation for Networked Uncertain Mobile Manipulators](https://doi.org/10.1109/TRO.2020.2971416)。下文用论文符号写连续时间公式，再给出当前源码摘录；没有论文式号的麦轮、避障与坐标变换说明，是模型移植而非原论文的新公式。

**信号流：** 板期望轨迹 → 分布式抓点参考 → 腕部运动观测与邻机误差耦合 → 腕部、避障、底盘的速度/加速度分配 → 刚体回归与自适应力矩 → 四轮和七关节。**实测内力不作为本方案的参考修正输入。** 启动：`python main.py --config config/parameter_estimation.yaml --viewer`。

| 论文符号 | 当前代码 | 含义 |
|---|---|---|
| $\dot\zeta_i,\dot\zeta_{r,i},\ddot\zeta_{r,i}$ | `state.velocity`, `qr`, `qrr` | 10 维，前三项为车体系平面速度，后七项为臂关节速度；`qr` 不是关节位置 |
| $\hat{\bar x}_{d,i},\hat x_{d,i}$ | `aux[0][i]`, `refs[i]` | 板对齐抓点参考、经固定安装旋转得到的真实腕系参考；位置和 RPY 共六维 |
| $x_{e,i},x_{o,i},\hat J_{e,i}$ | 实测腕位姿、`node.xo`、`obs.jacobian` | 实测值、观测值、将约化速度映射到位姿导数的估计解析雅可比 |
| $\hat\theta_{tr,i},\hat\theta_{k,i},\hat\theta_{d,i},\hat\theta_{Id,i}$ | `allocator.theta[i]`, `theta_k`, `theta_d`, `theta_id` | 轨迹系数、工具几何偏置、惯参、内力映射偏置；不是同一组待估参数 |

## 1. 哪台机器人知道参考？——式 (18)、(21)、(23)、(24)

**Ren 原式〔pp. 989–990〕。** $x_{td}=[p_{td}^T,o_{td}^T]^T$ 是作业点期望轨迹，$\bar x_{d,i}$ 和 $x_{d,i}$ 分别是分配给辅助系 $\bar\Sigma_{e,i}$ 和末端系 $\Sigma_{e,i}$ 的期望轨迹。横线不是估计符，帽号才表示估计。$\mathcal F_{tr}(t)=[f_{tr,1},\ldots,f_{tr,l}]$ 是已知基函数行向量，$\theta_{tr}$ 是公共轨迹参数；式 (17) 为 $x_{td}=(I_6\otimes\mathcal F_{tr}(t))\theta_{tr}$。$\mathcal P_i$ 是第 $i$ 个节点权重，$b_i$ 是根节点指示，$\mathcal N_i$ 是接收消息的邻机集合。

$\bar{\mathcal T}_{ji}=[(R_{w,i}(o_{d,i})\,{}^ir_{ji})^T,0_3^T]^T$，其中 ${}^ir_{ji}$ 在第 $i$ 个坐标系表达；$\hat{\bar{\mathcal T}}_{ji}$ 利用估计姿态求得。作业点到第 $i$ 机用下标 $ti$，而非 $ji$。

$$
\gamma_i=\sum_{j\in\mathcal N_i}\left[\hat{\bar x}_{d,i}-\hat{\bar x}_{d,j}-b_i\bar{\mathcal T}_{ji}-(1-b_i)\hat{\bar{\mathcal T}}_{ji}\right]+b_i(\hat{\bar x}_{d,i}-\bar{\mathcal T}_{ti}-x_{td}). \tag{21}
$$

$$
\begin{aligned}
\dot{\hat{\bar x}}_{d,i}={}&-\kappa\mathcal P_i\gamma_i+b_i\left[(I_6\otimes\dot{\mathcal F}_{tr})\theta_{tr}+\dot{\bar{\mathcal T}}_{ti}\right]\\
&+(1-b_i)\left[(I_6\otimes\mathcal F_{tr})\dot{\hat\theta}_{tr,i}+(I_6\otimes\dot{\mathcal F}_{tr})\hat\theta_{tr,i}\right]+(1-b_i)\dot{\hat{\bar{\mathcal T}}}_{ti}(\hat o_{d,i},\hat\omega_{d,i}).
\end{aligned} \tag{23}
$$

$$
\dot{\hat\theta}_{tr,i}=-\Gamma_{tr,i}(I_6\otimes\mathcal F_{tr}(t))^T\gamma_i,\qquad b_i=0. \tag{24}
$$

**代码对应。** `self.k[i]` 对应 $\kappa\mathcal P_i$；根节点直接取 `rate`，不更新轨迹系数。`f,df,ddf` 对应共享轨迹基函数及导数；`theta` 按“基函数 × 六个分量”存放。

源码：[`src/algorithms/parameter_estimation/observers/paper.py:41–54`](../src/algorithms/parameter_estimation/observers/paper.py#L41-L54)

```python
    for j in neighbors:
        gamma[i] += x[i] - x[j] - np.r_[R @ (self.offsets[i]-self.offsets[j]), np.zeros(3)]
    if i == self.leader:
        gamma[i] += x[i] - target - np.r_[R @ self.offsets[i], np.zeros(3)]
self.last_formation_error = gamma.copy()
dtheta = -self.gamma_tr * f[None, :, None] * gamma[:, None, :]  # (24)
dtheta[self.leader] = 0.
dx = -self.k * gamma + df @ self.theta + f @ dtheta
dx[self.leader] = -self.k[self.leader] * gamma[self.leader] + rate
zeros = np.zeros(3)
for i in range(len(x)):
    pin = i == self.leader
    eta, omega_ref = (target[3:], rate[3:]) if pin else (x[i, 3:], dx[i, 3:])
    dx[i, :3] += rotated_offset(eta, omega_ref, zeros, self.offsets[i])[1]  # (23)
```

式 (18) 中 $\hat p_{d,i}=\hat{\bar p}_{d,i}$，$\hat o_{d,i}=o(R(\hat{\bar o}_{d,i})\bar R_{i,i})$。代码在 [ee_reference_frame](../src/kinematics.py#L92) 同时变换角速度和角加速度。**底盘用变换前的辅助参考，腕部用变换后的参考**；不是两台分配器。

## 2. 实际腕部运动观测与协同误差——式 (30)–(35)、(43)

**Ren 原式〔pp. 991–992〕。** $x_{e,i}$ 是实际末端位姿，$x_{o,i}$ 是运动观测器状态，下标 $o$ 不是物体。$\dot{\hat x}_{e,i}$ 是估计运动学生成的末端速度，与 $\dot x_{o,i}$ 相差观测误差反馈：

$$
\dot x_{o,i}=\dot{\hat x}_{e,i}-\alpha_i(x_{o,i}-x_{e,i}),\qquad \dot{\hat x}_{e,i}=\hat J_{e,i}(\zeta_i,\hat\theta_{k,i})\dot\zeta_i=Y_{k,i}(\zeta_i,\dot\zeta_i)\hat\theta_{k,i}. \tag{30–31}
$$

$$
\tilde x_{o,i}=x_{o,i}-x_{e,i},\qquad \dot{\hat\theta}_{k,i}=-\alpha_i\Gamma_{k,i}Y_{k,i}^T(\zeta_i,\dot\zeta_i)K_{o,i}\tilde x_{o,i}. \tag{43}
$$

**代码对应。**

腕部名义几何雅可比由编码器及麦轮速度嵌入得到；`theta_k` 仅更新腕系三个工具偏置。平动回归列是 $[\omega]_{\times}R_{W,e}$，角向偏置列为零。加上偏置后再把世界角速度转换为 RPY 导数；不要把 `nominal_jacobian` 与用于反馈的 `obs.jacobian` 互换。

源码：[`src/algorithms/parameter_estimation/controllers/paper.py:103–113`](../src/algorithms/parameter_estimation/controllers/paper.py#L103-L113)

```python
J, dJ, omega, base_jacobian_rate = self.robot_regressor.wrist_kinematics(state.heading)
axes = state.rotation
tool_shift = axes @ self.theta_k
G = shift(tool_shift)
J_hat = G @ J
J_hat[3:] = chart @ J_hat[3:]
error = self.xo - np.r_[state.position, self.eta]
Yk = tool_regressor(J, axes, state.velocity)[:, 1:]
theta_dot = kinematic_update(Yk, error, self.settings['alpha'], self.gamma_k, self.ko)
relative_velocity = np.cross(omega, tool_shift) + axes @ theta_dot
dJ_hat = G @ dJ
```

**Ren 原式〔p. 991〕。** $\Delta x_{o,i}=x_{o,i}-\hat x_{d,i}$ 与 $\tilde x_{o,i}=x_{o,i}-x_{e,i}$ 是不同误差。式 (33) 积分的是邻居跟踪误差之差，以下 $d\nu$ 补明积分变量。

$$
e_i=\Delta x_{o,i}+\sum_{j\in\mathcal N_i}\int_0^t\varepsilon_i(\Delta x_{o,i}-\Delta x_{o,j})\,d\nu,\qquad S_{x,i}=\dot e_i+\Lambda_i e_i. \tag{33–34}
$$

式 (35) 将 $\dot x_{pr,i}=\dot{\hat x}_{d,i}-\sum_{j\in\mathcal N_i}\varepsilon_i(\Delta x_{o,i}-\Delta x_{o,j})-\Lambda_i e_i$ 定义为主任务参考速度。`coupling` 对应邻居和；`v,a` 是 $\dot x_{pr,i}$ 及其时间导数。

源码：[`src/algorithms/parameter_estimation/controllers/paper.py:124–131`](../src/algorithms/parameter_estimation/controllers/paper.py#L124-L131)

```python
J, dJ = obs.jacobian, obs.jacobian_rate
error = self.xo - ref + self.integral  # (33)
error_rate = obs.rate - dref + coupling
self.primary_error = error.copy()
self.primary_error_rate = error_rate.copy()
v = dref - coupling - self.tracking_gain * error
a = ddref - coupling_rate - self.tracking_gain * error_rate
p = self.settings
```

`coupling_rate` 用同拍各机的观测与参考导数，而非上一拍差分。先用旧积分形成 `v,a`，再执行 `self.integral += dt * coupling`；[积分推进](../src/algorithms/parameter_estimation/controllers/paper.py#L150)。

## 3. 运动分配——式 (35)、(36) 与避障扩展

**Ren 原式〔pp. 991–992〕。** $\hat N_{e,i}=I_{(n_r-n_c)}-\hat J_{e,i}^{\dagger}\hat J_{e,i}$。$\dot x_{sr,i}$ 是局部次任务期望速度，而 $\dot\zeta_{sr,i}$ 是下式整个第二项：

$$
\dot\zeta_{r,i}=\hat J_{e,i}^{\dagger}\dot x_{pr,i}+\underbrace{\hat N_{e,i}(\hat J_{s,i}\hat N_{e,i})^{\dagger}\left(\dot x_{sr,i}-\hat J_{s,i}\hat J_{e,i}^{\dagger}\dot x_{pr,i}\right)}_{\dot\zeta_{sr,i}}. \tag{35}
$$

$$
\hat J_{e,i}^{\dagger}(\zeta_i,\hat\theta_{k,i})=\sum_{k=1}^{n_{ns,i}}\frac{\sigma_{ik}}{\sigma_{ik}^2+\lambda_{Gik}^2}\nu_{ik}\mu_{ik}^T,\qquad \lambda_{Gik}=\lambda_{\max,i}\exp[-(\sigma_{ik}/\Delta_i)^2]. \tag{36}
$$

$\sigma_{ik}$、$\nu_{ik}$、$\mu_{ik}$ 是该项的奇异值与奇异向量。式 (37) 对式 (35) 求导。**代码对应。** `q_primary`、`q_base` 分别为式 (35) 第一、第二项，下文仅在工程展开中记为 $u_p,u_b$。`w` 是底盘 $x,y,\psi$ 目标速度减去 `subtask_gain` 乘底盘跟踪误差；目标由名义抓点参考加初态标定 `base_bias` 给出。

源码：[`src/task_priority.py:10–26`](../src/task_priority.py#L10-L26)

```python
primary, dprimary = inverse(J, dJ, *damping)  # (36)
N = np.eye(10) - primary @ J
dN = -dprimary @ J - primary @ dJ
projected_task = Js @ N
min_sigma = np.linalg.svd(projected_task, compute_uv=False)[-1]
projected, dprojected = inverse(projected_task, dJs @ N + Js @ dN, *damping)
secondary = N @ projected
dsecondary = dN @ projected + N @ dprojected
# Decompose the original primary/subtask command first:
# q_primary + q_base = P v + secondary w.
q_primary = primary @ v
dq_primary = primary @ a + dprimary @ v
base_error = w - Js @ q_primary
dbase_error = dw - dJs @ q_primary - Js @ dq_primary
q_base = secondary @ base_error
dq_base = dsecondary @ base_error + secondary @ dbase_error
```

**工程扩展：腕部 > 避障 > 底盘。** [避障模块](../src/collision_avoidance.py#L145) 按几何对安全裕度选取当前方向，以激活度加权距离梯度生成参考，滤波输出 $\xi,\dot\xi$。有避障命令时，用精确 $N_*=I-\hat J_{e,i}^{+}\hat J_{e,i}$ 投影它。若激活的避障行 $h$ 在该零空间中有可控分量且通过阈值，令 $h_1=hN_*$，$P_b=N_*-h_1^+h_1$；否则 $P_b=I$。活动分支为

$$
\dot\zeta_{r,i}=u_p+N_*\xi+P_b u_b,\qquad
\ddot\zeta_{r,i}=\dot u_p+\dot N_*\xi+N_*\dot\xi+\dot P_b u_b+P_b\dot u_b.
$$

没有避障修正时保留原式 (35)，不把非幂等的阻尼 $\hat N_{e,i}$ 再乘一次。加速度含投影导数，而不是把参考加速度单独投影。

源码：[`src/task_priority.py:80–86`](../src/task_priority.py#L80-L86)

```python
q_ca = ca_velocity_projector @ ca_velocity
dq_ca = dca_velocity_projector @ ca_velocity + ca_velocity_projector @ ca_acceleration
q_base_safe = ca_projector @ q_base
dq_base_safe = dca_projector @ q_base + ca_projector @ dq_base
qr = q_primary + q_ca + q_base_safe
qrr = dq_primary + dq_ca + dq_base_safe
return qr, qrr, min_sigma, ca_projector if ca_priority_active else N_exact
```

## 4. $Y_{d,i}$ 是怎样得到的？——式 (40)–(42) 的本模型实现

**Ren 原式〔p. 992〕。** $\beta_i$ 是物体载荷的分担系数，$Y_{d,i}$ 是合成动力学回归矩阵，不是 $Y_{k,i}$。式 (40) 写成

$$
M_{s,i}\dot s_i+C_{s,i}s_i=\tau_i-J_{\phi,i}^T F_{I,i}-Y_{d,i}(\zeta_i,\dot\zeta_i,\dot\zeta_{r,i},\ddot\zeta_{r,i},\beta_i)\theta_{d,i}. \tag{40}
$$

**本模型的矩阵构造**（$h$ 是本参数化的质量一阶矩；不要把下述源码中间量当作论文新增的控制变量）。每臂有一个 $Y_{d,i}\in\mathbb R^{10\times90}$。**行数 10** 是三维底盘和七个关节的广义力；**列数 90** 是聚合底盘、七个运动臂杆、分配给本臂的物体，各十个惯参。对每个刚体，按本代码顺序：

$$
\theta_b=[m,h_x,h_y,h_z,I_{xx},I_{yy},I_{zz},I_{xy},I_{xz},I_{yz}]^T,\qquad h=mc.
$$

$h$ 是质心一阶矩，$I$ 取关于该刚体所选原点的惯量。板的先验平移并旋转到腕系表示。每个刚体的 10 列先由 `rigid_reference_regressor` 按该单位惯量基计算六维参考动力学量，再左乘对应几何雅可比转置映射到约化广义力。源码变量 `Y_inertial` 仅是这一步的空间回归中间矩阵，不是论文中的内力符号。实际拼接为

$$
Y_{d,i}=\big[Y_{\rm chassis}\mid Y_1\mid\cdots\mid Y_7\mid \beta_iY_{\rm object}\big].
$$

源码：[`src/algorithms/parameter_estimation/tools/paper_dynamics.py:135–142`](../src/algorithms/parameter_estimation/tools/paper_dynamics.py#L135-L142)

```python
    self.J[i] = J @ E
    self.omega[i] = self.jac @ d.qvel
    self.acc[i] = J @ qddot_r + self.djac[:, self.rows] @ qdot_r
Y_inertial = rigid_reference_regressor(d.xmat[self.frames].reshape(-1, 3, 3), self.omega, self.acc,
                      self.gravity_W, self.J @ reference)
Y = (self.J.transpose(0, 2, 1) @ Y_inertial).transpose(1, 0, 2).reshape(10, -1)
known_bodies, armature = self.known_dynamics.evaluate(heading, reference, reference_acc)
return Y, known_bodies[:, 0] + armature
```

源码：[`src/algorithms/parameter_estimation/controllers/paper.py:157–164`](../src/algorithms/parameter_estimation/controllers/paper.py#L157-L164)

```python
s = state.velocity - qr  # (38)
Yrobot, known_torque = self.robot_regressor.evaluate(state.heading, qr, qrr)
Yobj = rigid_reference_regressor(state.rotation, J_e @ state.velocity, J_e @ qrr + dJ_e @ qr,
                         self.robot_regressor.gravity_W, J_e @ qr)
Yd = np.column_stack((Yrobot, self.share * J_e.T @ Yobj))
self.dynamic_regressor, self.sliding = Yd, s
self.dynamic_model_torque = Yd @ self.theta_d + known_torque
task_slide = J_hat @ s
```

`Yrobot` 是 $10\times80$，`Yobj` 是 $6\times10$，末块是 $10\times10$。轮、手和电机 armature 等模型项走 `known_torque`；**底盘不在已知项里**。`theta_d` 从先验起步，随 $s_i$ 更新；不回读真实惯参，也不用焊接力拟合。论文实验中的 $5\times74$ 出现在另一机构、$\beta_i=0$ 的算例，不能把其矩阵尺寸直接套到本模型。90 列为完整惯性参数化，不意味着当前轨迹能唯一辨识 90 个标量。

## 5. 内力项、自适应力矩和参数更新——式 (28)、(29)、(38)、(41)–(44)

**Ren 原式〔pp. 991–992〕。** 式 (28) 定义真实映射，式 (29) 的控制器使用估计映射。$F_{Id,i}$ 是期望内扳手；$\tau_{I,i}$、$\tau_{r,i}$ 是广义力。

$$
J_{\phi,i}^TF_{Id,i}=Y_{Id,i}(\zeta_i,F_{Id,i})\theta_{Id,i},\qquad
\tau_{I,i}=\hat J_{\phi,i}^TF_{Id,i}+\tau_{r,i},\quad \tau_{r,i}=-k_{r,i}\hat J_{e,i}^T\hat J_{e,i}s_i. \tag{28–29}
$$

$$
s_i=\dot\zeta_i-\dot\zeta_{r,i},\qquad \tau_i=\tau_{I,i}+Y_{d,i}(\zeta_i,\dot\zeta_i,\dot\zeta_{r,i},\ddot\zeta_{r,i},\beta_i)\hat\theta_{d,i}-(\hat J_{e,i}^TK_{s,i}\hat J_{e,i}+K_{\vartheta_i})s_i. \tag{38, 41}
$$

$$
\dot{\hat\theta}_{d,i}=-\Gamma_{d,i}Y_{d,i}^T(\zeta_i,\dot\zeta_i,\dot\zeta_{r,i},\ddot\zeta_{r,i},\beta_i)s_i,\qquad \dot{\hat\theta}_{Id,i}=-\Gamma_{Id,i}Y_{Id,i}^T(\zeta_i,F_{Id,i})s_i. \tag{42, 44}
$$

**代码对应。** `dynamic_model_torque` 将 `Yd @ theta_d` 与模型已知贡献 `known_torque` 相加；后者不是式 (41) 的独立符号。实现式 (28) 时，第一列乘固定的 1，另三列乘待估偏置，故只用 `Y_id[:, 1:]` 更新三个系数；式 (44) 原文没有 `free` 上标。`kr` 使用几何运动学回归的 Frobenius 范数和带下界的分母。默认 $F_{Id,i}=0_m$，前馈及内力参数导数为零，鲁棒项与动力学更新仍工作。

源码：[`src/algorithms/parameter_estimation/controllers/paper.py:169–179`](../src/algorithms/parameter_estimation/controllers/paper.py#L169-L179)

```python
self.internal_target_W = (obs.object_rotation @ self.internal_target.reshape(2, 3).T).T.ravel()
Y_id = internal_wrench_regressor(J_e, state.rotation, self.internal_target_W)
self.internal_feedforward = Y_id @ np.r_[1., self.theta_id]  # (28)
self.internal_torque = self.internal_feedforward - kr * J_hat.T @ task_slide  # (29)
u = self.dynamic_model_torque + self.internal_torque - J_hat.T @ (self.ks * task_slide) - self.kv * s  # (41)
dd = -self.gamma_d * (Yd.T @ s)  # (42)
self.theta_id_rate = -self.gamma_id * (Y_id[:, 1:].T @ s)  # (44)
self.theta_id += dt * self.theta_id_rate
self.theta_d += dt * dd
self.theta_k += dt * obs.kinematic_theta_rate
self.xo += dt * obs.rate
```

## 6. 广义力怎样到达轮子？内力图又画的是什么？

麦轮映射是移植项。令 $K_w$ 为从模型轮系几何生成的 $4\times3$ 轮速矩阵，$\dot\phi=K_w\dot\zeta_b$。虚功给出 $\tau_b=K_w^T\tau_w$；程序用 $\tau_w=(K_w^T)^+\tau_b$ 分配四轮力矩，后七项直接送臂关节。负载求解发生在指令写入之后。

源码：[`src/algorithms/parameter_estimation/tools/scene.py:122–126`](../src/algorithms/parameter_estimation/tools/scene.py#L122-L126)

```python
tau_wheel = self.force_to_motors @ tau_i[:3]
tau_arm = tau_i[3:]
self._data.ctrl[self.wheel_u] = tau_wheel
self._data.ctrl[self.arm_u] = tau_arm
self._data.ctrl[self.finger_u] = self._finger_force
```

Ren 在式 (11) 后把第 $i$ 台机器人作用在物体上的等效力与力矩记为 $F_{ce,i}$，并写成 $F_{ce,i}=F_{E,i}+F_{I,i}$。其中 $F_{E,i}$ 是承担物体运动的分量，$F_{I,i}$ 是内力分量。内力图画的是 $F_{I,i}$ 的三个力分量和三个力矩分量，不是关节空间控制项 $\tau_{I,i}$。

计算时，代码先把各腕端测得的力和力矩统一到世界坐标轴、同一板心，再按当前四机等分载荷（$\beta_i=1/4$）扣除 $F_{E,i}$。以下第一式是代码的力矩移点展开，第二式是论文分解在该配置下的结果：

$$
F_{ce,i}=\begin{bmatrix}f_i\\m_i+(p_{e_i}-p_r)\times f_i\end{bmatrix},\qquad F_{I,i}=F_{ce,i}-\tfrac14\sum_{j=1}^4F_{ce,j}.
$$

源码：[`src/algorithms/parameter_estimation/tools/geometry.py:62–70`](../src/algorithms/parameter_estimation/tools/geometry.py#L62-L70)

```python
def wrench_to_com(wrench, offset):
    """Translate a wrench in world axes, where offset points from the COM to the grasp."""
    force = wrench[..., :3]
    return np.concatenate((force, wrench[..., 3:] + np.cross(offset, force)), axis=-1)


def split_com_wrenches(contact_com, shares):
    resultant = contact_com.sum(axis=0)
    return resultant, contact_com - shares[:, None] * resultant
```

$\sum_i F_{I,i}=0$ 是分解的恒等式，不说明单臂内力接近零。PE 用该量做诊断；[混合方案](theory_observer_admittance_pe.md) 还把它送入下一拍的导纳。
