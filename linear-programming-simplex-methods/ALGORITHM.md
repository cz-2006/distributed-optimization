# 2d：采用并行定价的修正单纯形法

## 问题与基本步骤

研究标准形式 LP：

$$
\min_{x\ge0}c^\top x,\qquad Ax=b.
$$


给定基变量索引集 $\mathcal{B}$，从 $A$ 中取出对应的列构成非奇异基矩阵 $B=A_{:,\mathcal{B}}$。令非基变量为零，则基本解为 $x_B=B^{-1}b$。若 $x_B\geq0$，则该解为基本可行解。
修正单纯形法需要从一个基本可行解出发。为便于初始化，选取资源分配问题 $Gz\leq b$、$z\geq0$ 作为实验问题，其中 $G\geq0$、$b>0$，且 $G$ 的每列至少含一个正系数，从而保证可行域非空且有界。引入松弛变量 $s\geq0$ 后，约束转化为 $Gz+s=b$，因此可以直接选取单位矩阵作为初始基矩阵，对应的初始基本可行解为 $z=0$、$s=b$。

每轮求解并计算

$$
B^\top y=c_B,\qquad \bar c_j=c_j-a_j^\top y.
$$

选择约化成本小于负容差的非基变量 $x_j$ 作为入基变量，通过求解 $Bd=a_j$ 得到方向向量 $d$。为保证换基过程中解的可行性，通过比值检验确定最大可行步长 $\alpha$，并选出离基变量。
$$
\alpha=\min_{i:d_i>0}\frac{(x_B)_i}{d_i}.
$$

确定步长 $\alpha$ 后，原基变量更新为 $x_B-\alpha d$，入基变量 $x_j$ 的值更新为 $\alpha$。将达到最小比值的基变量移出基，并用入基变量替换，完成一次换基。为减少浮点运算带来的累积误差，在每次换基后重新求解基方程。

若入基变量的约化成本为负，且方向向量 $d$ 不含正分量，则目标函数可以在保持可行性的前提下无限下降，问题无界。若所有非基变量的约化成本均不小于负容差，则当前解满足对偶可行性容差，可进一步进行最优性检查。

## 两种定价的搜索范围

- **完整定价**：每轮计算所有非基变量的约化成本，若存在小于负容差的约化成本，则选择约化成本最小的变量入基。
- **部分定价**：每个工作进程将分配到的列划分为 $K=4$ 个连续子块，并通过循环指针依次扫描。每次扫描时，各工作进程仅检查当前子块中的非基变量，由协调进程汇总候选并选择约化成本最小的变量。若未找到满足入基条件的变量，则保持当前基不变，继续扫描下一组子块，直至找到入基变量或完成全部 $K$ 轮扫描。

两种策略均采用固定的列分配方式，原始变量和松弛变量对应的列在迭代过程中始终归属于各自的工作进程。因此，变量离基后仍可参与后续定价。由于换基会改变基乘子和约化成本，每次换基后都重新统计搜索覆盖范围，只有在当前基下检查全部非基变量后，才能根据约化成本判断对偶可行性。

当多个候选变量的约化成本相同时，选择全局列编号最小的变量；当比值检验中出现近似相等的最小比值时，选择变量编号最小的基变量离基。为了保证算法在一般退化问题中避免循环，设置最大换基次数作为限制。

部分定价能够减少单次定价的计算量，但可能因搜索范围受限而选择不同的入基变量，改变算法的迭代路径。由于一次换基的目标函数变化量为 $\alpha\bar c_j$，目标函数的下降幅度不仅取决于约化成本 $\bar c_j$，还取决于比值检验确定的步长 $\alpha$。所以完整定价虽然能够找到约化成本最小的变量，但并不一定能够获得最大的单步目标下降量，也不保证所需的换基次数更少。

## 分布式伪代码

将全部列编号划分为 $P$ 个互不相交的分片 $\{\mathcal C_p\}_{p=1}^P$。
每个工作进程 $p$ 保存对应的 $A_{:,\mathcal C_p}$、$c_{\mathcal C_p}$ 和全局列编号。
采用部分定价时，将本地分片进一步划分为 $K$ 个固定子块 $\mathcal C_{p,0},\ldots,\mathcal C_{p,K-1}$，并维护循环指针 $\ell_p$。
协调进程保存完整的稀疏矩阵 $A$、$b$、$c$、当前基及其 LU 因子。

### 公共子程序：单轮并行定价

将该子程序记为 $\operatorname{Scan}(\mu,y,\mathcal B)$。若多个候选的约化成本相等，则选择全局列编号最小者；若所有搜索范围均为空，则返回默认空候选。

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


### 算法：并行修正单纯形法的两种定价变体

**输入：** $A$、$b$、$c$，非奇异且原始可行的初始基 $\mathcal B^0$，列分片 $\{\mathcal C_p\}_{p=1}^P$，模式 $\mu$，子块数 $K$，容差 $\varepsilon$，检查间隔 $J$，最大换基次数 $N$ 和求解时间预算 $T$。实验中 $K=4$、$J=10$。

**输出：** 协调进程上的最新解 $x$ 及状态（达标/预算耗尽/无界/数值失败）。

记 $\operatorname{BasisSolve}(\mathcal B)$ 为基求解子程序，由协调进程对基矩阵 $B=A_{:,\mathcal B}$ 进行 LU 分解，求解 $Bx_B=b$ 和 $B^\top y=c_B$，并保存 LU 因子。

记 $\operatorname{Check}(x_B,y,q)$ 为质量检查子程序，将非基变量置零以重建完整解 $x$，按照下节定义计算并记录可行性残差和对偶间隙，判断是否满足容差要求。其中，$q$ 必须通过当前基下对全部非基列的扫描获得。$J\mid k$ 表示 $k$ 是 $J$ 的整数倍。

定价容差为

$$
\varepsilon_d=\varepsilon\max(1,\|c\|_\infty).
$$

两个算法共用以下流程，仅改变模式 $\mu$ 和每轮允许的扫描次数 $R$：完整定价取 $\mu=\mathrm{full}$、$R=1$；部分定价取 $\mu=\mathrm{partial}$、$R=K$。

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

第 12 行仅在当前基下的全部非基列均已扫描后执行，完整定价需要一轮扫描，部分定价需要 $K$ 轮扫描。若质量检查未通过，则返回数值失败状态，而非判定当前解最优。

第 15 行将因舍入误差产生的微小负基本变量截为零。当最小比值近似相等时，选择编号最小的基变量离基。明显不可行或异常的基解由基求解子程序拒绝。达到时间或换基次数上限时，返回相应状态，并通过最终质量检查判断当前解是否达标。

$P$ 表示工作进程数，此外设置一个协调进程。每次换基后，第 7 行重置搜索覆盖信息，但保留循环指针。仅对列定价进行并行化，基相关的线性代数运算仍由协调进程集中完成，每次换基后重新进行 LU 分解。

## 解的质量评估与性能统计

记录以下指标，并要求 $r_p$、$r_d$、$r_g$ 的最大值不超过统一的阈值（设为 $10^{-7}$）：

$$
\begin{aligned}
r_{\mathrm{eq}}&=\frac{\|Ax-b\|_\infty}{\max(1,\|b\|_\infty)},\\
r_{\mathrm{nn}}&=\frac{\max(0,-\min_j x_j)}{\max(1,\|x\|_\infty)},\\
r_p&=\max(r_{\mathrm{eq}},r_{\mathrm{nn}}),\\
r_d&=\frac{\max(0,-\min_j\bar c_j)}{\max(1,\|c\|_\infty)},\\
r_g&=\frac{|c^\top x-b^\top y|}{\max(1,|c^\top x|,|b^\top y|)}.
\end{aligned}
$$


其中，$r_{\mathrm{eq}}$ 衡量等式约束的违反程度，$r_{\mathrm{nn}}$ 衡量非负约束的违反程度。

即使当前基本解不是最优解，其与对应的基乘子也可能满足 $c^\top x=b^\top y$。所以不能只根据对偶间隙判断最优性，还需检验对偶可行性。对偶残差通过完整定价获得，其中基变量的约化成本在精确算术下为零。对于小规模实例，进一步与 SciPy HiGHS dual simplex 求得的目标值进行独立对照。

实验分别统计算法定价和质量检查定价的扫描列数、非零元素数及通信轮数，所有开销均计入求解时间。此外，还记录换基次数、退化换基次数、基求解耗时和定价耗时。

由于列分片及其子块的组成随工作进程数 $P$ 变化，部分定价的换基路径也可能发生改变。因此，在比较求解时间时，不能将时间差异完全归因于并行加速，还需要结合换基次数和扫描工作量进行分析。

## 合成实例与实验设置

实验采用固定随机种子 7。每个原始变量从 $m$ 种资源中无放回地随机选择 5 种，资源消耗系数独立采样自均匀分布 $U(0.2,1.2)$，单位收益采样自 $U(0.5,1.5)$，以最小化负收益为优化目标。资源容量设置为

$$
b=G(0.1\mathbf{1})+u,\qquad u_i\sim U(0.5,1.5).
$$

由此可知，$z=0.1\mathbf{1}$ 严格满足资源约束，且每个原始变量至少对应一个正的资源消耗系数，从而保证可行域非空且有界。引入松弛变量后，两种方法均以 $z=0$、$s=b$ 作为初始基本可行解。

实验设置两种问题规模：$(m,n)=(50,1000)$ 和 $(100,5000)$，其中 $n$ 不包含松弛变量。两种方法分别在工作进程数 $P\in\{1,2,4\}$ 下重复运行 3 次，统一采用 $10^{-7}$ 的质量检查阈值。

HiGHS 求得的参考解仅用于独立验证，不参与算法的定价、初始化及停止决策。目标误差图以 HiGHS 求得的目标值为参照，算法是否达标仍由前述可行性残差与对偶间隙判断。

参考文献：[PIPS-S](https://mlubin.github.io/pdf/pipss.pdf)；[SciPy HiGHS dual simplex](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs-ds.html)
