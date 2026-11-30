# 1f：分布式 ISTA 与 FISTA

## 优化问题

研究 Lasso：

$$
\min_{x\in\mathbb{R}^d}F(x)=f(x)+\lambda\|x\|_1,
\qquad f(x)=\frac{1}{2n}\|Ax-b\|_2^2,\quad\lambda>0.
$$

## 主要更新公式

按行划分数据 $(A_p,b_p)$，则 $f=\sum_{p=1}^P f_p$，其中

$$
f_p(x)=\frac{\|A_px-b_p\|_2^2}{2n},\qquad
\nabla f(x)=\sum_{p=1}^P\frac{A_p^\top(A_px-b_p)}{n}.
$$

注：各分片使用全局样本数 $n$ 归一化。

令软阈值算子 $S_\tau(v)_j=\operatorname{sign}(v_j)\max(|v_j|-\tau,0)$，ISTA 与 FISTA 均采用如下近端更新公式

$$
x^{k+1}=S_{\lambda/L_k}\!\left(y^k-\nabla f(y^k)/L_k\right).
$$

ISTA 取 $y^k=x^k$。FISTA 从 $t_0=1$、$y^0=x^0$ 开始，更新

$$
\begin{aligned}
t_{k+1}&=\frac{1+\sqrt{1+4t_k^2}}2,\\
y^{k+1}&=x^{k+1}+\frac{t_k-1}{t_{k+1}}(x^{k+1}-x^k).
\end{aligned}
$$

进行回溯线搜索。目前的实现的初值设为 $x^0=0$、$L=1$，回溯时将 $L$ 加倍，直到

$$
\begin{aligned}
f(x^{k+1})&\le f(y^k)+\langle\nabla f(y^k),x^{k+1}-y^k\rangle\\
&\quad+\frac{L_k}{2}\|x^{k+1}-y^k\|_2^2.
\end{aligned}
$$

回溯判断时加入随损失函数值变化的容差，以避免浮点运算误差造成误判。

在满足收敛条件时，ISTA 和 FISTA 的目标函数误差 $F(x^k)-F^\star$ 的理论上界分别为 $O(1/k)$ 和 $O(1/k^2)$。
实验中，两种算法都在归一化对偶间隙小于或等于给定阈值时停止迭代，在相同的精度要求下比较迭代次数、计算量和运行时间。

## 分布式伪代码

算法采用 1 个协调进程和 $P$ 个工作进程。数据按行分配给各工作进程，每个工作进程保存对应的数据分片 $(A_p,b_p)$ 和总样本数 $n$，在求解过程中持续运行。协调进程负责维护迭代变量、回溯参数和历史记录。进程间（包括单工作进程的情况）通过 Pipe 通信。

### 公共子程序：分布式损失与梯度计算

该子程序记为 $\operatorname{Eval}(v,\gamma)$，主要作用是给定一个参数向量 $v$ ，$\gamma $ 表示是否需要计算梯度，计算该位置的损失相关信息和可选的梯度。

**输入：** 迭代点 $v$，梯度标志 $\gamma\in\{0,1\}$。

**输出：** 一个评估记录 $E=(Q,H,g)$，其中 $Q=\|Av-b\|_2^2$、用于后续计算对偶目标值的 $H=b^\top(Av-b)$ ；仅在 $\gamma=1$ 时包含 $g=\nabla f(v)$。记损失函数 $f_E=Q/(2n)$。

$$
\begin{aligned}
1.\quad & \text{协调进程向全部工作进程发送 }(v,\gamma).\\
2.\quad & \text{对每个工作进程 }p=1,\ldots,P\text{，并行执行：}\\
3.\quad & \quad r_p\leftarrow A_pv-b_p,\quad
q_p\leftarrow\|r_p\|_2^2,\quad h_p\leftarrow b_p^\top r_p.\\
4.\quad & \quad \text{若 }\gamma=1\text{，计算 }g_p\leftarrow A_p^\top r_p/n.\\
5.\quad & \quad \text{向协调进程发送 }(q_p,h_p)\text{ 和所需的 }g_p.\\
6.\quad & \text{结束并行执行。}\\
7.\quad & \text{协调进程等待所有回复，令 }Q\leftarrow\sum_pq_p,\ H\leftarrow\sum_ph_p.\\
8.\quad & \text{若 }\gamma=1\text{，令 }g\leftarrow\sum_pg_p\text{；返回 }E.
\end{aligned}
$$
在所有工作进程回复后，一次调用结束。

### 公共子程序：带回溯线搜索的近端更新

该子程序记为 $\operatorname{Step}(u,E_u,L,\gamma)$，负责完成一次带回溯线搜索的近端更新。

**输入：** 当前评估点 $u$、含梯度的 $E_u$、当前 $L>0$、候选点的梯度标志 $\gamma$。

**输出：** 接受的候选点 $z$、其评估记录 $E_z$ 和更新后的 $L$；最多重试 60 次。

记 $g_u$ 为 $E_u$ 中的梯度，二次上界及舍入余量为

$$
\begin{aligned}
\mathcal{Q}_L(z,u)&=f_{E_u}+\langle g_u,z-u\rangle
+\frac L2\|z-u\|_2^2,\\
\delta(u)&=10^{-12}\max(1,|f_{E_u}|).
\end{aligned}
$$

$$
\begin{aligned}
1.\quad & \text{对 }j=1,\ldots,60\text{，由协调进程执行：}\\
2.\quad & \quad z\leftarrow S_{\lambda/L}(u-g_u/L).\\
3.\quad & \quad E_z\leftarrow\operatorname{Eval}(z,\gamma).\\
4.\quad & \quad \text{若 }f_{E_z}\le\mathcal{Q}_L(z,u)+\delta(u)\text{，返回 }(z,E_z,L).\\
5.\quad & \quad L\leftarrow2L.\\
6.\quad & \text{结束循环；若仍未接受，报告数值失败。}
\end{aligned}
$$

记 $\operatorname{Check}(x,E)$ 为收敛检查函数，用于计算并记录归一化对偶间隙，判断当前解是否达到指定的精度。若 $E$ 中没有梯度信息，则先调用 $\operatorname{Eval}(x,1)$。

### 算法 1：分布式 ISTA

**输入：** 行分片 $\{(A_p,b_p)\}_{p=1}^P$，$\lambda>0$，初值 $x^0$，$L_0>0$，检查间隔 $J$，容差 $\varepsilon$，迭代上限 $N$ 和求解时间预算 $T$。实验中 $x^0=0$、$L_0=1$、$J=5$。

**输出：** 协调进程上的最新解及状态（达标、预算耗尽或数值失败）。

下文 $J\mid k$ 表示 $k$ 是 $J$ 的整数倍，即到达定期检查点。

$$
\begin{aligned}
1.\quad & \text{分发数据；各工作进程保存自身分片，等待评估请求。}\\
2.\quad & \text{协调进程令 }L\leftarrow L_0\text{，启动求解计时。}\\
3.\quad & E_0\leftarrow\operatorname{Eval}(x^0,1)\text{；检查并记录初始点。}\\
4.\quad & \text{若初始点已达标，统一结束并返回。}\\
5.\quad & \text{对 }k=0,\ldots,N-1\text{，执行：}\\
6.\quad & \quad \text{若已用时间达到 }T\text{，退出循环。}\\
7.\quad & \quad (x^{k+1},E_{k+1},L)\leftarrow\operatorname{Step}(x^k,E_k,L,1).\\
8.\quad & \quad \text{若 }J\mid(k+1)\text{ 或 }k+1=N\text{，执行 }\operatorname{Check}(x^{k+1},E_{k+1}).\\
9.\quad & \quad \text{若本轮检查达标，退出循环。}\\
10.\quad & \text{结束循环；若最终点尚未记录，检查并记录该点。}\\
11.\quad & \text{协调进程发送停止信号，返回最新解及状态。}
\end{aligned}
$$

这里 $E_{k+1}$ 总含梯度，下一轮可直接复用，避免重复计算。

### 算法 2：分布式 FISTA

**输入、输出：** 与算法 1 分布式 ISTA 相同，另初始化 $y^0=x^0$、$t_0=1$。

$$
\begin{aligned}
1.\quad & \text{分发数据；协调进程令 }L\leftarrow L_0,\ y^0\leftarrow x^0,\ t_0\leftarrow1.\\
2.\quad & \text{启动求解计时；}E_0\leftarrow\operatorname{Eval}(x^0,1)\text{，检查初始点。}\\
3.\quad & \text{若初始点已达标，统一结束并返回。}\\
4.\quad & \text{对 }k=0,\ldots,N-1\text{，执行：}\\
5.\quad & \quad \text{若已用时间达到 }T\text{，退出循环。}\\
6.\quad & \quad \text{若 }k=0\text{，令 }E_y\leftarrow E_0\text{；否则 }E_y\leftarrow\operatorname{Eval}(y^k,1).\\
7.\quad & \quad \gamma\leftarrow\mathbf{1}\{J\mid(k+1)\text{ 或 }k+1=N\}.\\
8.\quad & \quad (x^{k+1},E_{k+1},L)\leftarrow\operatorname{Step}(y^k,E_y,L,\gamma).\\
9.\quad & \quad t_{k+1}\leftarrow\bigl(1+\sqrt{1+4t_k^2}\bigr)/2.\\
10.\quad & \quad y^{k+1}\leftarrow x^{k+1}+\frac{t_k-1}{t_{k+1}}(x^{k+1}-x^k).\\
11.\quad & \quad \text{若 }\gamma=1\text{，执行 }\operatorname{Check}(x^{k+1},E_{k+1}).\\
12.\quad & \quad \text{若本轮检查达标，退出循环。}\\
13.\quad & \text{结束循环；若最终点尚未记录，补齐其梯度并检查。}\\
14.\quad & \text{协调进程发送停止信号，返回最新解及状态。}
\end{aligned}
$$

两种算法均在每轮迭代开始前检查求解时间是否超过上限。回溯重试和最后一次收敛检查产生的额外耗时也计入求解时间，数据分发和进程启动的耗时则单独统计。若回溯失败，协调进程将结束所有工作进程。

各工作进程并行计算局部损失和梯度，协调进程汇总计算结果，判断是否接受回溯产生的候选解以及是否停止迭代。由于 $\ell_1$ 正则项按坐标可分，软阈值运算可以逐坐标独立完成，且计算开销较小，因此将近端更新和 FISTA 的外推操作放在协调进程中执行。进程间通过 Pipe 传递迭代点和局部计算结果，采用集中式聚合方式。

## 收敛判断与计算量统计

在当前迭代点 $x$ 令残差 $r=Ax-b$，定义

$$
s=\max\left(1,\frac{\|A^\top r/n\|_\infty}{\lambda}\right),
\qquad \theta=\frac{r}{ns}.
$$

该对偶点满足 $\|A^\top\theta\|_\infty\le\lambda$，对应对偶值为

$$
D(\theta)=-\frac n2\|\theta\|^2-b^\top\theta.
$$

记录归一化间隙

$$
\frac{F(x)-D(\theta)}{\max(1,|F(x)|,|D(\theta)|)},
$$

试跑和正式实验的阈值均为 $10^{-5}$。每隔一定次数的迭代进行收敛检查，并记录首次检查达标时的求解时间。

计算量统计包含回溯和收敛检查的开销。样本梯度数按各工作进程实际参与梯度计算的样本数累计，局部前向乘法和转置乘法的次数分别统计。ISTA 可以复用 $x$ 处的梯度，而 FISTA 在收敛检查时通常需要额外计算 $x$ 处的梯度，这一差异也体现在计算量统计中。同时记录回溯次数、步长参数 $L$ 和各进程的耗时，以便分析性能差异的原因。

## 合成数据与实验设置

固定种子 7，生成独立标准正态变量 $Z_j$，沿每行按矩阵 $A$ 的每一行按下式递推生成：

$$
a_j=0.8a_{j-1}+\sqrt{1-0.8^2}\,Z_j
$$

初始状态设为零，再按列除以均方根。随机选择 30 个系数赋予标准正态随机值，其余分量设为零，令 $b=Ax_{\mathrm{true}}+0.1\varepsilon$，噪声 $\varepsilon$ 为独立标准正态，取 $\lambda=0.05\|A^\top b\|_\infty/n$。

正式实验选取 $(n,d)=(5000,500)$ 和 $(20000,1000)$ 两种问题规模。两种算法分别在 $P=1,2,4$ 个工作进程下运行，每种配置重复 3 次，收敛阈值均为 $10^{-5}$。每轮重复实验中，随机安排不同算法和进程数配置的运行顺序。同一问题规模下，各次实验均使用相同的数据。求解时间与数据分片准备、进程启动的耗时分别统计，实验结果报告中位数及最小值至最大值的范围。

参考文献：Beck & Teboulle (2009), [FISTA 原论文](https://epubs.siam.org/doi/10.1137/080716542)。
