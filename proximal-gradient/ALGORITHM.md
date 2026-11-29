# 1f：分布式 ISTA 与 FISTA

## 问题与更新

研究 Lasso：

$$
\min_{x\in\mathbb{R}^d}F(x)=f(x)+\lambda\|x\|_1,
\qquad f(x)=\frac{1}{2n}\|Ax-b\|_2^2,\quad\lambda>0.
$$

按行划分数据 $(A_p,b_p)$，则 $f=\sum_{p=1}^P f_p$，其中

$$
f_p(x)=\frac{\|A_px-b_p\|_2^2}{2n},\qquad
\nabla f(x)=\sum_{p=1}^P\frac{A_p^\top(A_px-b_p)}{n}.
$$

各分片使用全局样本数 $n$ 归一化，因此局部梯度直接求和，不是未经加权的本地均值。

令 $S_\tau(v)_j=\operatorname{sign}(v_j)\max(|v_j|-\tau,0)$，共同的 proximal 步为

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

当前实现初值 $x^0=0$、$L=1$，回溯时将 $L$ 加倍，直到

$$
\begin{aligned}
f(x^{k+1})&\le f(y^k)+\langle\nabla f(y^k),x^{k+1}-y^k\rangle\\
&\quad+\frac{L_k}{2}\|x^{k+1}-y^k\|_2^2.
\end{aligned}
$$

代码含尺度相关的浮点比较余量。凸性、梯度 Lipschitz 连续、存在最优解及适当步长条件下，经典目标误差上界为 ISTA 的 $O(1/k)$ 和 FISTA 的 $O(1/k^2)$；这不是实际时间保证，FISTA 的目标值也不必单调。

上述速率针对原始目标误差 $F(x^k)-F^\star$，不直接给出本实验所构造的对偶证书间隙的相同速率。因此当前实验用于比较达标性能，不能据此宣称验证了两个渐近阶数，也不保证 FISTA 在每个实例、每个精度下迭代更少。

## 与代码一致的分布式伪代码

使用 $P$ 个持续运行的工作进程和 1 个协调进程。每个工作进程只保存行分片 $(A_p,b_p)$ 和全局样本数 $n$；协调进程保存迭代变量、回溯参数和历史记录。下列所有发送、接收均通过 Pipe 完成；$P=1$ 也使用相同路径。

### 公共子程序：同步评估

**输入：** 迭代点 $v$，梯度标志 $\gamma\in\{0,1\}$。

**输出：** 记录 $E=(Q,H,g)$，其中 $Q=\|Av-b\|_2^2$、$H=b^\top(Av-b)$；仅在 $\gamma=1$ 时包含 $g=\nabla f(v)$。记 $f_E=Q/(2n)$。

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

将该子程序记为 $\operatorname{Eval}(v,\gamma)$。一次调用只有在所有工作进程回复后才结束。

### 公共子程序：回溯 proximal 步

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

将该子程序记为 $\operatorname{Step}(u,E_u,L,\gamma)$。另记 $\operatorname{Check}(x,E)$ 为下节的对偶证书检查与记录操作，返回是否满足容差；若 $E$ 不含梯度，先补做 $\operatorname{Eval}(x,1)$。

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

**输入、输出：** 与算法 1 相同，另初始化 $y^0=x^0$、$t_0=1$。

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

两算法的时间预算均在外层迭代边界检查；回溯重试和最终证书检查可能带来少量额外耗时，均如实记录。回溯失败时也统一结束工作进程。输入数据分发与进程启动单独计时。

可拆分的是损失与梯度之和；梯度聚合、回溯接受和终止决策需要协调。$\ell_1$ 正则项按坐标可分，proximal 不需要跨坐标求解；本实现由协调进程执行廉价的软阈值和外推，再发送所需迭代点。通信是 Pipe 上的发送、汇总，不是 MPI AllReduce。

## 统一质量标准与计数

在当前 $x$ 令 $r=Ax-b$，定义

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

试跑和正式实验的阈值均为 $10^{-5}$。检查发生在记录点，达标时间是首次观测时间。

计数包括回溯和监测开销。样本梯度数按所有进程实际处理样本总数累计；局部前向与转置乘法另行计数。ISTA 可复用 x 处的梯度，FISTA 的 x 处监测梯度通常是额外计算，该差异不隐藏。记录回溯次数、L 和进程耗时用于诊断。

## 合成实例与正式计时

固定种子 7，生成独立标准正态变量 $Z_j$，沿每行按

$$
a_j=0.8a_{j-1}+\sqrt{1-0.8^2}\,Z_j
$$

递推（初始状态零），再按列除以均方根。随机选择 30 个系数为非零、取标准正态值，令 $b=Ax_{\mathrm{true}}+0.1\varepsilon$，噪声 $\varepsilon$ 为独立标准正态，取 $\lambda=0.05\|A^\top b\|_\infty/n$。参数 0.8 不等于有限样本相邻列的精确相关系数，$x_{\mathrm{true}}$ 也不等于带正则项的最优解。

正式配置为 $(n,d)=(5000,500)$ 和 $(20000,1000)$，每方法 $P\in\{1,2,4\}$、重复 3 次，阈值沿用 $10^{-5}$。重复内随机交错方法和进程数；同一实例不因 $P$ 或重复而改变。求解时间与分片准备/启动耗时分别记录；报告中位数及最小—最大范围。

参考：Beck & Teboulle (2009), [FISTA 原论文](https://epubs.siam.org/doi/10.1137/080716542)。
