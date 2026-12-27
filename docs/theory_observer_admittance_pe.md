# Observer_Admittance_PE：期望观测、导纳与能量罐接入 PE 控制

[运行配置](../config/observer_admittance_pe.yaml) 与参数辨识方案分别继承 [shared_pe.yaml](../config/shared_pe.yaml)。共用的是内环公式、模型和参数先验，并非要求反馈增益取值相同；混合方案覆盖的增益见其 YAML。**从期望板轨迹到腕部修正参考用阻抗论文的符号；从腕部误差到执行器用参数辨识论文的符号。** 这是一套混合方案，不是 Zeng 论文完整神经自适应阻抗控制器的复现。

- **Z**：[Distributed Neural Adaptive Impedance Control for Cooperative Manipulation With Unknown Objects](https://doi.org/10.1109/TNNLS.2024.3478215)，取期望观测器、变刚度、能量罐和导纳参考。
- **R**：[Fully Distributed Cooperation for Networked Uncertain Mobile Manipulators](https://doi.org/10.1109/TRO.2020.2971416)，取实际腕部运动观测、交叉耦合、任务分配的运动学逆解、参数更新和力矩控制。**不使用 R 的轨迹系数分配器**，更不使用 Z 的神经力矩律。

启动：`python main.py --config config/observer_admittance_pe.yaml --viewer`。

**同名不等义。** Zeng 写 $\boldsymbol x_{i,e}$，Ren 写 $x_{e,i}$；Zeng 的 $\boldsymbol x_{i,o}$ 是接触点状态，Ren 的 $x_{o,i}$ 是运动观测器状态。在 Z 式中，$\boldsymbol x_r$ 指物体参考点的实际位姿；参考点不必为质心，当前模型才取板心。下文将工程采样和离散积分与原式分列。

| 控制接口 | 论文符号 | 当前源码 |
|---|---|---|
| 板期望状态估计 | Z：$\hat{\boldsymbol x}_{i,d},\hat{\boldsymbol v}_{i,d},\hat{\boldsymbol a}_{i,d}$ | `snapshots[i]`；每个节点有一份 |
| 名义抓点参考 | Z：$\hat{\boldsymbol x}_{i,ed},\dot{\hat{\boldsymbol x}}_{i,ed},\ddot{\hat{\boldsymbol x}}_{i,ed}$ | `nominal[i]`，堆叠后三个数组为 `aux` |
| 六维内力误差 | Z：$\boldsymbol F_{i,Ie}=\boldsymbol F_{i,I}-\boldsymbol F_{i,Id}$ | `port[i]`，世界轴、板质心取矩 |
| 腕部导纳输出 | Z：$\boldsymbol x_{i,c},\dot{\boldsymbol x}_{i,c},\ddot{\boldsymbol x}_{i,c}$ | `corrected[i]`，堆叠后为 `wrist` |
| PE 腕部输入 | R：$\hat x_{d,i},\dot{\hat x}_{d,i},\ddot{\hat x}_{d,i}$ | `ee_reference_frame(*wrist, …)` 所代表的逐臂安装姿态变换；底盘仍用 `aux` |
| 能量与力矩 | Z：$\hbar_{i,t}$；R：$\tau_i$ | `filters[i].h_i` 是每臂一只标量罐；`PaperNode.torque` 是最终力矩来源 |

## 1. 参考从哪里来？——Z 式 (20)–(22)

**Z 原式〔p. 12367〕。** 局部邻域误差是 $\boldsymbol\delta_{\hat x,id},\boldsymbol\delta_{\hat v,id},\boldsymbol\delta_{\hat a,id}$，$b_i$ 为钉扎指示，$j\in\mathcal N_i$ 为邻机。三行的锚点分别为期望位姿、速度、加速度：

$$
\begin{aligned}
\boldsymbol\delta_{\hat x,id}&=\sum_{j\in\mathcal N_i}[\hat{\boldsymbol x}_{i,d}-\hat{\boldsymbol x}_{j,d}]+b_i(\hat{\boldsymbol x}_{i,d}-\boldsymbol x_d),\\
\boldsymbol\delta_{\hat v,id}&=\sum_{j\in\mathcal N_i}[\hat{\boldsymbol v}_{i,d}-\hat{\boldsymbol v}_{j,d}]+b_i(\hat{\boldsymbol v}_{i,d}-\dot{\boldsymbol x}_d),\\
\boldsymbol\delta_{\hat a,id}&=\sum_{j\in\mathcal N_i}[\hat{\boldsymbol a}_{i,d}-\hat{\boldsymbol a}_{j,d}]+b_i(\hat{\boldsymbol a}_{i,d}-\ddot{\boldsymbol x}_d).
\end{aligned} \tag{20}
$$

$$
\begin{aligned}
\dot{\hat{\boldsymbol x}}_{i,d}&=\hat{\boldsymbol v}_{i,d}-k_{x,i}\operatorname{sig}^{\alpha_i}(\boldsymbol\delta_{\hat x,id}),\\
\dot{\hat{\boldsymbol v}}_{i,d}&=\hat{\boldsymbol a}_{i,d}-k_{v,i}\operatorname{sig}^{\beta_i}(\boldsymbol\delta_{\hat v,id}),\\
\dot{\hat{\boldsymbol a}}_{i,d}&=-k_{a,i}\operatorname{sign}(\boldsymbol\delta_{\hat a,id})-k_{a,i}\operatorname{sig}^{\gamma_i}(\boldsymbol\delta_{\hat a,id}).
\end{aligned} \tag{21}
$$

$$
\begin{aligned}
\dot k_{x,i}&=\operatorname{Proj}(\boldsymbol\delta_{\hat x,id}^{T}\boldsymbol\Gamma_{1,i}\boldsymbol\delta_{\hat x,id}),& k_{x,i}(0)>0,\\
\dot k_{v,i}&=\operatorname{Proj}(\boldsymbol\delta_{\hat v,id}^{T}\boldsymbol\Gamma_{2,i}\boldsymbol\delta_{\hat v,id}),& k_{v,i}(0)>0,\\
\dot k_{a,i}&=\operatorname{Proj}(\boldsymbol\delta_{\hat a,id}^{T}\boldsymbol\Gamma_{3,i}\boldsymbol\delta_{\hat a,id}),& k_{a,i}(0)>0.
\end{aligned} \tag{22}
$$

**代码对应。** `delta_xva` 是式 (20) 的三行。`desired_observer_error` 却是式 (22) 下方定义的 $\boldsymbol\zeta_{\hat{\boldsymbol x}_{i,d}}=\hat{\boldsymbol x}_{i,d}-\boldsymbol x_d$、$\boldsymbol\zeta_{\hat{\boldsymbol v}_{i,d}}=\hat{\boldsymbol v}_{i,d}-\dot{\boldsymbol x}_d$、$\boldsymbol\zeta_{\hat{\boldsymbol a}_{i,d}}=\hat{\boldsymbol a}_{i,d}-\ddot{\boldsymbol x}_d$，不能把日志量记成 $\boldsymbol\delta$。$\operatorname{sig}^a$ 为逐分量带符号幂。

源码：[`src/algorithms/observer_admittance/observer.py:31–39`](../src/algorithms/observer_admittance/observer.py#L31-L39)

```python
delta_xva = _delta(self.xva_hat_i_d_W, [xva(n) for n in neighbor_estimates],
                   None if x_d_anchor_W is None else xva(x_d_anchor_W))  # (20)
terms = np.sign(delta_xva) * np.abs(delta_xva)**self.exponents[:, None]
terms[2] += np.sign(delta_xva[2])
d_xva = np.vstack((self.xva_hat_i_d_W[1:], np.zeros(6))) - self.k_xva_i[:, None] * terms  # (21)
dk_xva = project_rate(self.k_xva_i, np.sum(self.Gamma_xva_i * delta_xva**2, axis=1),
                      self.gain_upper)  # (22)
self.xva_hat_i_d_W = self.xva_hat_i_d_W + dt * d_xva
self.k_xva_i += dt * dk_xva
```

只有 R1 接收真实期望；R2 听 R1、R3 听 R2、R4 听 R1。不要与 **PE 误差耦合图**混用，后者的 R2 还听 R3。各机先读同一拍快照，再推进观测器；本拍名义参考用快照，不用已推进一拍的估计。锚点用初始参考三元组启动，其他节点从零启动。

源码：[`src/algorithms/observer_admittance_pe.py:59–65`](../src/algorithms/observer_admittance_pe.py#L59-L65)

```python
ref = self.trajectory.sample(self.time)
dt = self.context.dt
snapshots = [o.estimate() for o in self.desired_observers]
for observer, js, pin in zip(self.desired_observers, self.observer_edges, self.pins, strict=True):
    observer.step([snapshots[j] for j in js], ref if pin else None, dt)
nominal = [grasp_aux(d, lever) for d, lever in zip(snapshots, self.context.offsets, strict=True)]
aux = stack(nominal)
```

## 2. 板参考怎样变成腕部和底盘参考？——Z 式 (29)–(31) 的已知几何实现

**Z 原式〔p. 12368〕。** $\hat{\boldsymbol\pi}_{ri,d}$ 是从参考点 $r$ 到末端的期望位姿偏移估计。其平移项由 ${}^{i}\hat{\boldsymbol p}_{ri}$ 旋到世界系；姿态偏移写作 ${}^{w}\hat{\boldsymbol\eta}_{ri}$。左上标标明表达坐标系。

$$
\hat{\boldsymbol x}_{i,ed}=\hat{\boldsymbol x}_{i,d}+\hat{\boldsymbol\pi}_{ri,d},\quad \dot{\hat{\boldsymbol x}}_{i,ed}=\hat{\boldsymbol v}_{i,d}+\dot{\hat{\boldsymbol\pi}}_{ri,d},\quad \ddot{\hat{\boldsymbol x}}_{i,ed}=\hat{\boldsymbol a}_{i,d}+\ddot{\hat{\boldsymbol\pi}}_{ri,d}. \tag{29–31}
$$

**工程实现。** 当前不运行 Z 式 (27)–(28) 的未知偏置估计，而用 `context.offsets` 的标定值。代码先在板对齐辅助腕系生成平移及两阶导数，再作固定安装旋转。辅助系姿态偏移取零，并不意味着 Z 定义的 ${}^{w}\hat{\boldsymbol\eta}_{ri}$ 为零。`rotated_offset` 包含切向和向心加速度：

源码：[`src/algorithms/parameter_estimation/observers/paper.py:7–12`](../src/algorithms/parameter_estimation/observers/paper.py#L7-L12)

```python
def rotated_offset(eta, rate, acc, offset):
    arm = rpy_matrix(eta) @ offset
    T, dT = rpy_rotation_terms(eta, rate)
    omega = T @ rate
    velocity = np.cross(omega, arm)
    return arm, velocity, np.cross(T @ acc + dT @ rate, arm) + np.cross(omega, velocity)
```

名义参考有两路：**底盘**直接取 $\hat{\boldsymbol x}_{i,ed}$ 的 $x,y,\psi$ 加抓取初态偏置；**腕部**先经过下述导纳，再转换为真实腕安装姿态。底盘不追逐由内力引起的腕部参考偏移。

## 3. 哪个力进入导纳？——Z 式 (9)–(10) 的等份分解与代码时序

**Z 原文〔p. 12366〕。** $\boldsymbol F_{i,r}=\boldsymbol F_{i,E}+\boldsymbol F_{i,I}$，$\sum_{i=1}^{\aleph}\boldsymbol F_{i,I}=\boldsymbol 0_n$，其中 $\boldsymbol F_{i,r}$ 是作用于物体参考点的间接扳手，$E$ 指搬运分量，$I$ 指内力分量。载荷分担系数 $\lambda_i\ge0$ 且和为 1。

$$
\boldsymbol M_o\dot{\boldsymbol v}_r+\boldsymbol C_o\boldsymbol v_r+\boldsymbol g_o=\sum_{i=1}^{\aleph}\boldsymbol F_{i,E},\qquad \boldsymbol F_{i,E}=\lambda_i[\boldsymbol M_o\dot{\boldsymbol v}_r+\boldsymbol C_o\boldsymbol v_r+\boldsymbol g_o]. \tag{9–10}
$$

**本模型特例。** 四个腕部扳手先平移到同一板心，取 $\lambda_i=1/4$，故 $\boldsymbol F_{i,I}=\boldsymbol F_{i,r}-\tfrac14\sum_{j=1}^4\boldsymbol F_{j,r}$。Z 定义 $\boldsymbol F_{i,Ie}=\boldsymbol F_{i,I}-\boldsymbol F_{i,Id}$；代码则用上一求解拍的内扳手减本拍目标，初拍用已求解的初始载荷。`force_time_used` 可核对延迟；延迟不是论文符号定义的一部分。

源码：[`src/algorithms/observer_admittance_pe.py:68–75`](../src/algorithms/observer_admittance_pe.py#L68-L75)

```python
targets = np.stack([(o.object_rotation @ n.internal_target.reshape(2,3).T).T.ravel()
                    for o,n in zip(obs,self.nodes,strict=True)])
port = self.last_internal - targets
log.update(internal_used=self.last_internal, force_time_used=self.last_solve_time, admittance_input=port,
           stiffness=np.stack([f.K_3_i for f in self.filters]),energy=np.array([f.h_i for f in self.filters]))
corrected = [f.step(n,*self.wrist_state(s,i),port[i],dt)
             for i,(f,n,s) in enumerate(zip(self.filters,nominal,states,strict=True))]
wrist = stack(corrected)
```



四臂内扳手之和为零是同点分解的恒等式，不保证每臂的六个分量各自趋零。**移植边界：** 力矩分量在板心取矩，导纳位移在腕点取值，角位移按板对齐 RPY 计算；代码未把板心物理扳手再变成腕点 RPY 的功率共轭广义力。因此这里描述的是当前数值端口，不能据此将论文的被动性证明直接推广到整套离散混合系统。

## 4. 刚度何时增大？能量罐如何门控？——Z 式 (33)、(34)、(39)–(44)〔p. 12369〕

**刚度与罐状态看实际腕部，不看虚拟导纳输出。** 令 $\Delta\boldsymbol x_i=\hat{\boldsymbol x}_{i,ed}-\boldsymbol x_{i,e}$，$\Delta\dot{\boldsymbol x}_i=\dot{\hat{\boldsymbol x}}_{i,ed}-\dot{\boldsymbol x}_{i,e}$。式 (33) 的**目标**关系为 $\boldsymbol F_{i,Ie}=\boldsymbol M_{3,i}\Delta\ddot{\boldsymbol x}_i+\boldsymbol B_{3,i}\Delta\dot{\boldsymbol x}_i+\boldsymbol K_{3,i}\Delta\boldsymbol x_i$；不是用这条式子反算实测内力。取 $\boldsymbol B_{3,i}=2\sqrt{\boldsymbol M_{3,i}\boldsymbol K_{3,i}}$，六个轴为对角通道。下列式 (39)–(41) 的 $j$ 是方向下标；实际源码中的 `rate` 是未投影乘积，不另设论文符号：

$$
\begin{aligned}
p_{i,j}&=\tfrac12(\Delta x_{i,j})^2\operatorname{Proj}(\Gamma_{F,ij}|F_{ij,Ie}\Delta x_{i,j}|)-B_{3,ij}(\Delta\dot x_{i,j})^2,\\
\gamma_{s,ij}&=\begin{cases}s_{i,j}/p_{i,j},&p_{i,j}\ge s_{i,j},\\1,&\text{其他},\end{cases} &
\delta_{2,ij}&=\begin{cases}0,&p_{i,j}>0\ \land\ \hbar_{i,t}\le\hbar_{i,\min},\\1,&\text{其他},\end{cases}\\
\dot K_{3,ij}&=\delta_{2,ij}\operatorname{Proj}(\gamma_{s,ij}\Gamma_{F,ij}|F_{ij,Ie}\Delta x_{i,j}|).
\end{aligned}
$$

源码：[`src/algorithms/observer_admittance/admittance.py:36–44`](../src/algorithms/observer_admittance/admittance.py#L36-L44)

```python
B_3_i = 2. * np.sqrt(self.M_3_i * self.K_3_i)  # (34)
rate = self.Gamma_F_i * np.abs(F_iIe_at_r_W * Delta_x_i)
p_i = .5 * Delta_x_i**2 * project_rate(
    self.K_3_i, rate, self.K_upper, self.K_lower) - B_3_i * Delta_dx_i**2
gamma_s_i = np.ones(6)
np.divide(self.s_i, p_i, out=gamma_s_i, where=p_i >= self.s_i)  # (40), s_i > 0
delta2_i = ~((p_i > 0.) & (self.h_i <= self.h_min))  # (41)
dK_3_i = delta2_i * project_rate(
    self.K_3_i, gamma_s_i * rate, self.K_upper, self.K_lower)  # (39)
```

$\operatorname{Proj}$ 在参数到达边界且导数继续向外时置零，投影的是**导数**。$s_{i,j}$ 是允许的功率阈值，不是 R 论文的滑动变量 $s_i$。当前律中没有主动降低刚度的负项；阻尼耗散能量，一部分可回收到罐中，而不是把刚度“耗散掉”。

$$
\begin{aligned}
\Delta\hbar_{i,enk}&=\mu_i\Delta\dot{\boldsymbol x}_i^T\boldsymbol B_{3,i}\Delta\dot{\boldsymbol x}_i-\tfrac12\Delta\boldsymbol x_i^T\dot{\boldsymbol K}_{3,i}\Delta\boldsymbol x_i,\\
\delta_{1,i}&=\begin{cases}0,&\Delta\hbar_{i,enk}>0\ \land\ \hbar_{i,t}\ge\hbar_{i,\max},\\1,&\text{其他},\end{cases}\qquad
\dot{\hbar}_{i,t}=\delta_{1,i}\Delta\hbar_{i,enk},\\
V_{2I,i}&=\tfrac12\Delta\dot{\boldsymbol x}_i^T\boldsymbol M_{3,i}\Delta\dot{\boldsymbol x}_i+\tfrac12\Delta\boldsymbol x_i^T\boldsymbol K_{3,i}\Delta\boldsymbol x_i+\hbar_{i,t}.
\end{aligned}
$$

源码：[`src/algorithms/observer_admittance/admittance.py:45–48`](../src/algorithms/observer_admittance/admittance.py#L45-L48)

```python
recovery = self.mu_i * (B_3_i @ Delta_dx_i**2)
dh_ek = recovery - .5 * (dK_3_i @ Delta_x_i**2)
delta1_i = not (dh_ek > 0. and self.h_i >= self.h_max)  # (43)
self.dh_i = float(delta1_i * dh_ek)  # (42)
```

式 (44) 的总储能为 $V_{2I}=\sum_{i=1}^{\aleph}V_{2I,i}$，原文用带横划的 $\hbar_{i,t}$ 表示第 $i$ 只罐的能量，而非均值或估计量。`storage` 只对应本臂 $V_{2I,i}$；实际运行的罐状态是 `h_i`。当前配置的对角元依次为（此处 `diag` 表示取对角元）：$\operatorname{diag}(\boldsymbol M_{3,i})=(12.8,12.8,12.8,36,36,36)$，$\operatorname{diag}(\boldsymbol K_{3,i}(0))=(880,880,1080,1600,1600,1600)$；每臂 $\hbar_{i,t}(0)=10$，门限为 1、100，$\mu_i=0.05$。这是配置中的实际数值，不是未定义的方案缩写或统一倍率。刚度和罐用显式 Euler 更新，没有对下一拍状态硬截断。

## 5. 从力到修正参考——Z 式 (49)，不是再施加一份力矩

与上节不同，这里用的是**虚拟腕参考** $\boldsymbol x_{i,c}$。保持论文的力方向，连续目标为

$$
\boldsymbol F_{i,Ie}=\boldsymbol M_{3,i}(\ddot{\hat{\boldsymbol x}}_{i,ed}-\ddot{\boldsymbol x}_{i,c})+\boldsymbol B_{3,i}(\dot{\hat{\boldsymbol x}}_{i,ed}-\dot{\boldsymbol x}_{i,c})+\boldsymbol K_{3,i}(\hat{\boldsymbol x}_{i,ed}-\boldsymbol x_{i,c}). \tag{49}
$$

**工程离散式**（$T,M,B,K,v,x,a^+$ 为实现记号，不是 Z 的新变量）。令拍长为 $T$。程序冻结本拍名义参考、力和增益，按 $v^+=v+Ta^+,\ x^+=x+Tv^+$ 对式 (49) 作后向 Euler 求解。因此分母不是单独的 $M$，而是对角矩阵 $M+TB+T^2K$：

$$
a^+=(M+TB+T^2K)^{-1}\big[M\ddot{\hat{\boldsymbol x}}_{i,ed}-\boldsymbol F_{i,Ie}+B(\dot{\hat{\boldsymbol x}}_{i,ed}-v)+K(\hat{\boldsymbol x}_{i,ed}-x-Tv)\big].
$$

源码：[`src/algorithms/observer_admittance/admittance.py:54–62`](../src/algorithms/observer_admittance/admittance.py#L54-L62)

```python
K, B, M = self.K_3_i, B_3_i, self.M_3_i
x, v = self.x_ic_W, self.dx_ic_W
a = (M * nominal.ddx_W - F_iIe_at_r_W + B * (nominal.dx_W - v)
     + K * (nominal.x_W - x - dt * v)) / (M + dt * (B + dt * K))
self.dx_ic_W = v + dt * a
self.x_ic_W = x + dt * self.dx_ic_W
self.K_3_i += dt * dK_3_i
self.h_i += dt * self.dh_i
return PoseReference(self.x_ic_W, self.dx_ic_W, a)
```

输出 $(x^+,v^+,a^+)$ 赋给腕部参考；四个导纳各自从实测初始腕位姿及速度启动。力不会在这里另行叠加到执行器力矩上。

## 6. 谁最终控制机械臂与底盘？——继承 R 式 (30)–(44)

`ObserverAdmittancePE` 只替换参考层和测力缓存；父类将 `wrist` 转换为安装腕系参考，把 `aux` 原样交给底盘次任务，再对两者调用同一个 `PaperNode`：

源码：[`src/algorithms/parameter_estimation/scenario.py:93–103`](../src/algorithms/parameter_estimation/scenario.py#L93-L103)

```python
def couple(values, own, i):
    return self.coupling_gain * sum((own-values[j] for j in self.neighbors[i]), np.zeros(6))

motion = [node.motion(s, ref, rate, acc, o, couple(errors, errors[i], i),
                      couple(neighbor_error_rate, local_error_rate[i], i), ctx.dt,
                      ca_velocity[i], ca_acceleration[i],
                      self.clearance.activation[i] * self.clearance.gradient[i],
                      self.clearance.activation_gradient_rate[i], base_ref=tuple(block[i] for block in aux))
          for i, (node, s, ref, rate, acc, o) in enumerate(zip(self.nodes, states, refs, rates, accs, obs))]
outputs = [node.torque(s, o, m, ctx.dt) for node, s, o, m in zip(self.nodes, states, obs, motion)]
reports = [r.apply_command(u, s) for r, s, (u, _, _) in zip(self.robots, states, outputs)]
```

**Ren 原式〔pp. 991–992〕，不是 Zeng 式 (51)–(59)。** 混合程序把 Z 的 $\boldsymbol x_{i,c}$ 换到腕安装系后接到 R 的 $\hat x_{d,i}$ 输入口；这不是两篇论文之间的符号等式。Ren 的 $\Delta x_{o,i}=x_{o,i}-\hat x_{d,i}$ 和邻机误差进入

$$
e_i=\Delta x_{o,i}+\sum_{j\in\mathcal N_i}\int_0^t\varepsilon_i(\Delta x_{o,i}-\Delta x_{o,j})\,d\nu,\qquad S_{x,i}=\dot e_i+\Lambda_i e_i. \tag{R33–34}
$$

运动分配为 R 式 (35) 加工程避障。R 的 $s_i=\dot\zeta_i-\dot\zeta_{r,i}$ 是**关节空间滑动向量**，不是 Z 式 (53) 的笛卡尔交叉耦合误差 $\boldsymbol s_i$。最终力矩及惯参更新为

$$
\begin{aligned}
\tau_{I,i}&=\hat J_{\phi,i}^TF_{Id,i}+\tau_{r,i},\quad \tau_{r,i}=-k_{r,i}\hat J_{e,i}^T\hat J_{e,i}s_i,\\
\tau_i&=\tau_{I,i}+Y_{d,i}(\zeta_i,\dot\zeta_i,\dot\zeta_{r,i},\ddot\zeta_{r,i},\beta_i)\hat\theta_{d,i}-(\hat J_{e,i}^TK_{s,i}\hat J_{e,i}+K_{\vartheta_i})s_i,\\
\dot{\hat\theta}_{d,i}&=-\Gamma_{d,i}Y_{d,i}^T(\zeta_i,\dot\zeta_i,\dot\zeta_{r,i},\ddot\zeta_{r,i},\beta_i)s_i.
\end{aligned} \tag{R29, R41–42}
$$

**代码对应。** 两入口调用同一 `PaperNode.torque`。`known_torque` 是本模型拆出的已知贡献，不是 R 式 (41) 单列的一项；$10\times90$ 也是本模型的回归维度，不是论文对所有机构的定义。

源码：[`src/algorithms/parameter_estimation/controllers/paper.py:169–178`](../src/algorithms/parameter_estimation/controllers/paper.py#L169-L178)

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
```

动力学梯度由 $Y_{d,i}^Ts_i$ 驱动；工具偏置与内力映射仍走 R 式 (43)、(44)。**Z 的 $\boldsymbol F_{i,Ie}$ 直接改变上游腕部参考，不是 $\tau_{I,i}$ 本身，也不直接驱动惯参更新。** [原 PE 文档](theory_parameter_estimation.md) 第 3–6 节给出分配投影的加速度导数、惯参逐块构造和四轮映射。Z 的未知抓取估计及其独立运动学、神经力矩控制器不在当前闭环中。
