# 2d：采用并行定价的修正单纯形法

## 问题与基本步骤

研究标准形式 LP：

$$
\min_{x\ge0}c^\top x,\qquad Ax=b.
$$

给定基变量索引集 $\mathcal{B}$，令 $B=A_{:,\mathcal{B}}$ 为非奇异基矩阵，要求基本解 $x_B=B^{-1}b\ge0$。当前生成资源分配问题 $Gz\le b$、$z\ge0$，其中 $G\ge0$、各列至少含一个正系数且 $b>0$，故问题可行、有界；加入松弛变量后以单位阵为初始基。不假定一般 LP 自带可行基。

每轮求解并计算

$$
B^\top y=c_B,\qquad \bar c_j=c_j-a_j^\top y.
$$

选取约化成本足够负的非基列 $j$，求 $Bd=a_j$，再做比值检验

$$
\alpha=\min_{i:d_i>0}\frac{(x_B)_i}{d_i}.
$$

原基本变量沿 $x_B-\alpha d$ 变化，入基变量取 $\alpha$；达到最小比值的位置离基。代码换基后重新求解基方程以减小累计漂移。不存在正方向分量时，改善方向无界。若所有非基约化成本均不小于负容差，则满足对偶可行性容差。

## 两种定价的搜索范围

- **完整定价**：每轮检查全部非基列，选最负约化成本。
- **部分定价**：每个工作进程将固定本地列分片分为 $K=4$ 个连续子块，从循环指针开始，每次检查一个块，选已检查范围内最负约化成本。若所有进程均无改善候选，就在当前基下继续扫描下一块，直至找到候选或 $K$ 轮全部覆盖。

固定数据归属包含原始列和松弛列；离基变量仍留在原分片中，后续可重新入基。覆盖计数在每次换基后清零，不能使用旧基下的检查结果证明最优。精确平局按最小全局列编号处理；比值检验中的近似平局按最小基变量编号处理。该规则不构成一般退化问题的防循环证明，达到 pivot 上限时如实报告。

完整定价并不保证比部分定价 pivot 更少：一次可行步的目标变化为 $\alpha\bar c_j$，除约化成本外还取决于比值检验所得步长 $\alpha$。取最负约化成本并不保证当步目标下降最大，更不保证全程换基次数最少。

## 分布式伪代码

令 $\{\mathcal C_p\}_{p=1}^P$ 为全部列编号的不交分片。每个工作进程 $p$ 保存 $A_{:,\mathcal C_p}$、$c_{\mathcal C_p}$ 和全局列编号；部分定价再将它划为 $K$ 个固定子块 $\mathcal C_{p,0},\ldots,\mathcal C_{p,K-1}$，保存循环指针 $\ell_p$。协调进程保存完整稀疏 $A$、$b$、$c$、当前基及其 LU 因子。

### 公共子程序：一次并行扫描

**输入：** 模式 $\mu\in\{\mathrm{full},\mathrm{partial}\}$，基乘子 $y$，当前基编号 $\mathcal B$。

**输出：** 已搜索范围内的候选全局编号 $j$ 与最小约化成本 $q$；范围为空时返回 $(\bot,+\infty)$。

$$
\begin{aligned}
1.\quad & \text{协调进程向全部工作进程发送 }(\mu,y,\mathcal B).\\
2.\quad & \text{对每个工作进程 }p=1,\ldots,P\text{，并行执行：}\\
3.\quad & \quad \text{若 }\mu=\mathrm{full}\text{，令 }\mathcal S_p\leftarrow\mathcal C_p\setminus\mathcal B.\\
4.\quad & \quad \text{否则令 }\mathcal S_p\leftarrow\mathcal C_{p,\ell_p}\setminus\mathcal B,\quad
\ell_p\leftarrow(\ell_p+1)\bmod K.\\
5.\quad & \quad \text{对 }i\in\mathcal S_p\text{，计算 }\bar c_i\leftarrow c_i-a_i^\top y.\\
6.\quad & \quad \text{若 }\mathcal S_p\ne\varnothing\text{，取 }j_p\in\arg\min_{i\in\mathcal S_p}\bar c_i,\quad q_p\leftarrow\bar c_{j_p}.\\
7.\quad & \quad \text{否则令 }(j_p,q_p)\leftarrow(\bot,+\infty).\\
8.\quad & \quad \text{向协调进程发送 }(j_p,q_p)\text{ 和扫描列数、非零数。}\\
9.\quad & \text{结束并行执行；协调进程等待全部回复。}\\
10.\quad & \text{从非空候选中取最小约化成本，返回 }(j,q).
\end{aligned}
$$

将该子程序记为 $\operatorname{Scan}(\mu,y,\mathcal B)$。精确平局选全局编号最小者，全部范围为空时返回默认空候选。完整扫描不改变任何 $\ell_p$，因此额外的完整质量检查不会推进部分定价指针。

### 算法：并行修正单纯形的两种定价变体

**输入：** $A$、$b$、$c$，非奇异且原始可行的初始基 $\mathcal B^0$，列分片 $\{\mathcal C_p\}_{p=1}^P$，模式 $\mu$，子块数 $K$，容差 $\varepsilon$，检查间隔 $J$，pivot 上限 $N$ 和求解时间预算 $T$。实验中 $K=4$、$J=10$。

**输出：** 协调进程上的最新解 $x$ 及状态（达标、预算耗尽、无界或数值失败）。

记 $\operatorname{BasisSolve}(\mathcal B)$ 为协调进程分解 $B=A_{:,\mathcal B}$，求解 $Bx_B=b$、$B^\top y=c_B$ 并保存 LU 因子。记 $\operatorname{Check}(x_B,y,q)$ 为重建非基变量为零的 $x$，按下节计算可行性及间隙并记录，返回是否满足容差；$q$ 必须来自**当前基下覆盖全部非基列**的扫描。$J\mid k$ 表示 $k$ 是 $J$ 的整数倍。定价容差为

$$
\varepsilon_d=\varepsilon\max(1,\|c\|_\infty).
$$

两变体共用以下流程，仅改变模式 $\mu$ 和每轮允许的扫描次数 $R$：完整定价取 $\mu=\mathrm{full}$、$R=1$；部分定价取 $\mu=\mathrm{partial}$、$R=K$。

$$
\begin{aligned}
1.\quad & \text{分发列数据；各工作进程令 }\ell_p\leftarrow0.\\
2.\quad & \text{协调进程令 }\mathcal B\leftarrow\mathcal B^0,\ k\leftarrow0\text{，启动求解计时。}\\
3.\quad & (x_B,y)\leftarrow\operatorname{BasisSolve}(\mathcal B).\\
4.\quad & (j,q)\leftarrow\operatorname{Scan}(\mathrm{full},y,\mathcal B)\text{；检查并记录初始解。}\\
5.\quad & \text{若初始解已达标，统一结束并返回。}\\
6.\quad & \text{当 }k<N\text{ 且已用时间小于 }T\text{ 时，执行：}\\
7.\quad & \quad q_{\min}\leftarrow+\infty,\quad\mathrm{found}\leftarrow\mathrm{false}.\\
8.\quad & \quad \text{对 }h=1,\ldots,R\text{，执行：}\\
9.\quad & \qquad (j,q)\leftarrow\operatorname{Scan}(\mu,y,\mathcal B),\quad
q_{\min}\leftarrow\min(q_{\min},q).\\
10.\quad & \qquad \text{若 }q<-\varepsilon_d\text{，令 }\mathrm{found}\leftarrow\mathrm{true}\text{，退出扫描循环。}\\
11.\quad & \quad \text{结束扫描循环。}\\
12.\quad & \quad \text{若未找到候选，检查 }(x_B,y,q_{\min})\text{，记录后退出。}\\
13.\quad & \quad \text{协调进程解 }Bd=a_j\text{；令 }\mathcal I\leftarrow\{i:d_i>10^{-12}\}.\\
14.\quad & \quad \text{若 }\mathcal I=\varnothing\text{，报告无界并退出。}\\
15.\quad & \quad \alpha\leftarrow\min_{i\in\mathcal I}\frac{\max((x_B)_i,0)}{d_i}\text{，取达到最小比值的离基位置 }r.\\
16.\quad & \quad \mathcal B_r\leftarrow j,\quad k\leftarrow k+1,\quad
(x_B,y)\leftarrow\operatorname{BasisSolve}(\mathcal B).\\
17.\quad & \quad \text{若 }J\mid k\text{，完整扫描当前基并执行 }\operatorname{Check}.\\
18.\quad & \quad \text{若本轮检查达标，退出外层循环。}\\
19.\quad & \text{结束循环；若最终基未记录，完整扫描并检查该解。}\\
20.\quad & \text{协调进程发送停止信号，返回最新解及状态。}
\end{aligned}
$$

第 12 行只有在当前基下全部非基列均已扫描时才执行：完整定价扫描一轮，部分定价最多扫描 $K$ 轮。若质量检查未通过，返回数值失败，不能直接宣称最优。第 15 行将舍入级负基本变量截为零，近似比值平局按基变量编号处理；明显不可行或异常基解由基求解步骤拒绝。达到时间或 pivot 上限时如实返回相应状态，最终检查也可能发现已达标的解。

$P$ 表示工作进程数，另有 1 个协调进程；$P=1$ 使用同一通信路径。每次换基后第 7 行重新清零搜索覆盖信息，循环指针则继续保留。这里分布的是列定价，基相关线性代数集中执行。当前每轮重新 LU 分解，不使用显式基矩阵求逆，也不复现 PIPS-S。

## 质量标准与诊断

记录以下指标，并要求 $r_p$、$r_d$、$r_g$ 的最大值不超过统一阈值（试跑和正式实验均为 $10^{-7}$）：

$$
\begin{aligned}
r_{\mathrm{eq}}&=\frac{\|Ax-b\|_\infty}{\max(1,\|b\|_\infty)},\\
r_{\mathrm{nn}}&=\frac{\max(0,-\min_j x_j)}{\max(1,\|x\|_\infty)},\\
r_p&=\max(r_{\mathrm{eq}},r_{\mathrm{nn}}),\\
r_d&=\frac{\max(0,-\min_j\bar c_j)}{\max(1,\|c\|_\infty)},\\
r_g&=\frac{|c^\top x-b^\top y|}{\max(1,|c^\top x|,|b^\top y|)}.
\end{aligned}
$$

其中 $r_{\mathrm{eq}}$ 衡量等式违反量，$r_{\mathrm{nn}}$ 衡量非负约束违反量。

基本解与对应基乘子即使不最优也可满足 $c^\top x=b^\top y$，所以**不能单凭这个差距判断最优，必须同时检验对偶可行性**。对偶残差通过完整定价获得，基本列约化成本在精确算术中为零。小规模用例另与 SciPy HiGHS dual simplex 的目标值独立对照。

计数区分算法定价与监测定价的扫描列数、非零数和通信轮数；所有开销都包含在求解时间中。另记录 pivot、退化 pivot、基求解和定价耗时。

当前列分片随 $P$ 改变，本地子块的全局组合也会改变，因此部分定价的 pivot 路径可能随 $P$ 改变。时间比较须同时报告 pivot 和扫描工作量，不能将变化全部解释为并行执行加速。

## 合成实例与正式计时

固定种子 7，每个原始变量在 $m$ 种资源中无放回选择 5 种，消耗系数取独立 $U(0.2,1.2)$；单位收益取 $U(0.5,1.5)$，目标为负收益最小化。资源容量为

$$
b=G(0.1\mathbf{1})+u,\qquad u_i\sim U(0.5,1.5).
$$

因此 $z=0.1\mathbf{1}$ 严格满足资源不等式，每列至少一个正消耗又保证各变量有界。加入松弛变量后，两方法均从 $z=0$、$s=b$ 开始。

正式配置为 $(m,n)=(50,1000)$ 和 $(100,5000)$（$n$ 不含松弛变量），每方法 $P\in\{1,2,4\}$、重复 3 次，阈值沿用 $10^{-7}$。独立 HiGHS 参考解仅用于验证，不参与定价、初始化或停止决策。目标误差图以 HiGHS 目标为参照；达标仍同时要求前述可行性与间隙条件。

参考：[PIPS-S 作者论文](https://mlubin.github.io/pdf/pipss.pdf)（背景与适用结构）；[SciPy HiGHS dual simplex](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs-ds.html)（独立验证工具）。
