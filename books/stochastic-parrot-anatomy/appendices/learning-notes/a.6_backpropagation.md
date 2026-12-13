# 附录 A.6 反向传播：微分、形状与批量公式

同一个仿射层可以按单个样本写成矩阵乘列向量，也可以把一批样本排在矩阵的行上。反传时，前后的形状约定应保持一致。卷积与注意力的反传分别见 [A.9](a.9_cnn_backpropagation.md) 和 [A.10](a.10_transformer_math.md)。

## A.6.1 导数约定与反向模式

标量损失记作 $L$。对向量 $x\in\mathbb R^n$，梯度 $\nabla_xL\in\mathbb R^n$ 是列向量，并满足

$$
dL=(\nabla_xL)^\mathsf Tdx.
\tag{A.6.1}
$$

若 $z=f(x)$，则 Jacobian 采用

$$
J_f(x)=\frac{\partial z}{\partial x}
\in\mathbb R^{\dim z\times\dim x},
$$

如果损失只经由这个 $z$ 依赖 $x$，且所涉函数在相应位置可微，链式法则给出

$$
\nabla_xL=J_f(x)^\mathsf T\nabla_zL.
\tag{A.6.2}
$$

实现可以直接计算 Jacobian 转置对上游梯度的作用。若一个节点向多个后继分叉，各分支在损失微分中的贡献要相加。例如 $z=uv$ 对两个输入的局部梯度分别是 $v,u$。若同一个参数 $w$ 同时供给两条边，即 $u=v=w$，回到 $w$ 的梯度就是 $w+w=2w$。共享权重经不同位置参与计算时也遵循这一规则。

<img src="images/backprop_node.png" width="60%" />

## A.6.2 单样本 affine 层

取

$$
x\in\mathbb R^{d_{\mathrm{in}}},
\quad
W\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}},
\quad
b,z\in\mathbb R^{d_{\mathrm{out}}},
$$

并令

$$
z=Wx+b.
$$

已知上游梯度 $\delta=\nabla_zL\in\mathbb R^{d_{\mathrm{out}}}$。微分为

$$
dz=(dW)x+W(dx)+db.
$$

代入 $dL=\delta^\mathsf Tdz$：

$$
dL
=\delta^\mathsf T(dW)x
+\delta^\mathsf TW(dx)
+\delta^\mathsf Tdb.
$$

利用迹恒等式
$\delta^\mathsf T(dW)x=\operatorname{tr}((\delta x^\mathsf T)^\mathsf TdW)$，逐项读取梯度：

$$
\boxed{
\nabla_WL=\delta x^\mathsf T,
\qquad
\nabla_bL=\delta,
\qquad
\nabla_xL=W^\mathsf T\delta.}
\tag{A.6.3}
$$

形状分别为 $d_{\mathrm{out}}\times d_{\mathrm{in}}$、$d_{\mathrm{out}}$ 和 $d_{\mathrm{in}}$。若 $W$ 恰为方阵，漏掉转置也可能通过形状检查。例如取

$$
W=\begin{pmatrix}1&2\\0&1\end{pmatrix},
\qquad \delta=\begin{pmatrix}1\\0\end{pmatrix}.
$$

损失只依赖 $z$ 的第一项，输入梯度应是第一行转成的列向量 $(1,2)^\mathsf T$。直接算 $W\delta$ 则会得到 $(1,0)^\mathsf T$。

## A.6.3 Batch 行主公式

为与卷一 Transformer 章一致，把 batch 或 token 位置放在行上。令

$$
X\in\mathbb R^{B\times d_{\mathrm{in}}},
\qquad
Z=XW^\mathsf T+\mathbf 1_Bb^\mathsf T
\in\mathbb R^{B\times d_{\mathrm{out}}}.
\tag{A.6.4}
$$

令 $G_Z=\partial L/\partial Z$ 与 $Z$ 同形。对 Frobenius 内积
$\langle A,B\rangle_F=\operatorname{tr}(A^\mathsf TB)$，有

$$
dL=\langle G_Z,dZ\rangle_F.
$$

展开 $dZ=(dX)W^\mathsf T+X(dW)^\mathsf T+\mathbf 1_B(db)^\mathsf T$，得到

$$
\boxed{
G_X=G_ZW,
\qquad
G_W=G_Z^\mathsf TX,
\qquad
G_b=G_Z^\mathsf T\mathbf 1_B.}
\tag{A.6.5}
$$

形状核对如下。

| 量 | 形状 |
| --- | --- |
| $X,G_X$ | $B\times d_{\mathrm{in}}$ |
| $Z,G_Z$ | $B\times d_{\mathrm{out}}$ |
| $W,G_W$ | $d_{\mathrm{out}}\times d_{\mathrm{in}}$ |
| $b,G_b$ | $d_{\mathrm{out}}$ |

$G_b$ 对 batch 行求和，因为同一个偏置被所有行共享。若 $L$ 是 batch **均值**，$1/B$ 已包含在 $G_Z$ 中；反传公式本身不应再擅自除一次 $B$。

## A.6.4 逐元素激活与多层递推

设

$$
A^{(0)}=X,
$$

$$
Z^{(\ell)}
=A^{(\ell-1)}(W^{(\ell)})^\mathsf T
+\mathbf 1_B(b^{(\ell)})^\mathsf T,
\qquad
A^{(\ell)}=\sigma_\ell(Z^{(\ell)}),
\tag{A.6.6}
$$

其中激活逐元素作用。给定 $G_{A^{(\ell)}}$，激活的反传是

$$
G_{Z^{(\ell)}}
=G_{A^{(\ell)}}\odot
\sigma_\ell'(Z^{(\ell)}).
\tag{A.6.7}
$$

再由 (A.6.5)，

$$
G_{W^{(\ell)}}
=(G_{Z^{(\ell)}})^\mathsf TA^{(\ell-1)},
$$

$$
G_{b^{(\ell)}}
=(G_{Z^{(\ell)}})^\mathsf T\mathbf 1_B,
$$

$$
G_{A^{(\ell-1)}}
=G_{Z^{(\ell)}}W^{(\ell)}.
\tag{A.6.8}
$$

若第 $\ell-1$ 层还通过残差支路直接影响后续节点，则 (A.6.8) 只是其中一条路径的贡献，必须与残差支路的梯度相加。

对 ReLU，$\sigma'(z)=1$ 当 $z>0$，为 $0$ 当 $z<0$；$z=0$ 不可微，其凸次微分为区间 $[0,1]$。软件必须在该点选择反传约定，常见选择是 $0$；选取区间内的值给出一个次梯度，但不把 ReLU 变成处处可微函数。

<img src="images/backprop_gates.png" width="100%" alt="加法、乘法与 ReLU 标量节点的局部反向传播公式" />

图中标量节点只是在局部写出向量--Jacobian 乘积；同一变量经多条支路影响损失时，各支路贡献仍须相加。

## A.6.5 保存、重算与停止梯度

反向公式依赖前向量 $X,Z$ 或 $A$。训练系统可以保存它们，也可以用 gradient checkpointing 在反向时重算，只要重算能复现所需的前向状态。例如若这一段使用 dropout，重算时需复现同一掩码。否则会拿另一条随机计算路径的局部梯度来更新这一次损失。

计算图和实现还需明确以下细节。

- `detach` 或 stop-gradient 的前向值保持不变，反向规则把经过那条边的梯度置零。这里用的是自动微分的自定义规则。
- 原地修改若覆盖反向所需的前向值，会使公式失去对应数据；
- 混合精度、量化和非确定性 kernel 会使数值梯度偏离精确实数结果；
- 对广播参数，反向必须沿被广播的轴求和。

有限差分

$$
\frac{L(\theta+he_j)-L(\theta-he_j)}{2h}
$$

可用于小模型梯度核对，但 $h$ 过大有截断误差，过小有浮点消减误差；ReLU 折点附近也不能期待普通中心差分稳定匹配某个软件次梯度约定。

## A.6.6 来源

- Linnainmaa, [*The Representation of the Cumulative Rounding Error of an Algorithm as a Taylor Expansion of the Local Rounding Errors*](https://doi.org/10.1093/comjnl/19.2.171), 1976。反向模式自动微分的早期系统表述。
- Rumelhart, Hinton & Williams, [*Learning Representations by Back-Propagating Errors*](https://doi.org/10.1038/323533a0), 1986。
