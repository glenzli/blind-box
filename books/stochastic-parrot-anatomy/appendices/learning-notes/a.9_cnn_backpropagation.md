# 附录 A.9 CNN：互相关算子及其反向传播

一个卷积核参数会作用于多处输入。反向计算时，要把所有用到它的位置的贡献加起来。以下采用常见 Conv2D 的互相关约定，前向时保持核的顺序。

## A.9.1 前向定义与输出形状

先取 `groups=1`。令

$$
X\in\mathbb R^{B\times C_{\mathrm{in}}\times H\times W},
$$

$$
K\in\mathbb R^{C_{\mathrm{out}}\times C_{\mathrm{in}}\times K_h\times K_w},
\qquad
b\in\mathbb R^{C_{\mathrm{out}}}.
$$

步幅、padding 和 dilation 分别为
$(s_h,s_w)$、$(p_h,p_w)$、$(d_h,d_w)$，其中步幅与 dilation 是正整数，padding 是非负整数，并假定下式给出的输出尺寸为正。越界输入按零处理。前向互相关是

$$
Y_{n,o,i,j}
=b_o+
\sum_{c=0}^{C_{\mathrm{in}}-1}
\sum_{u=0}^{K_h-1}
\sum_{v=0}^{K_w-1}
K_{o,c,u,v}
X_{n,c,\,is_h-p_h+ud_h,\,js_w-p_w+vd_w}.
\tag{A.9.1}
$$

输出空间尺寸为

$$
H_{\mathrm{out}}
=\left\lfloor
\frac{H+2p_h-d_h(K_h-1)-1}{s_h}
\right\rfloor+1,
$$

$$
W_{\mathrm{out}}
=\left\lfloor
\frac{W+2p_w-d_w(K_w-1)-1}{s_w}
\right\rfloor+1.
\tag{A.9.2}
$$

若采用不对称 padding，输出尺寸中的 $2p_h,2p_w$ 分别改为上下与左右 padding 之和。前向位置里的 $p_h,p_w$ 则分别取上侧和左侧的 padding。同一个位置约定也用于下文的反向索引。

## A.9.2 三类梯度

设标量损失 $L$ 在当前输出 $Y$ 处可微，上游梯度

$$
\Delta_{n,o,i,j}
=\frac{\partial L}{\partial Y_{n,o,i,j}}
$$

与 $Y$ 同形。若卷积后接逐元素激活 $A=\phi(Y)$，这里的 $\Delta$ 应先由
$\Delta_Y=\Delta_A\odot\phi'(Y)$ 得到。

### Bias 梯度

同一个 $b_o$ 被全部样本和空间位置共享，因此

$$
\boxed{
\frac{\partial L}{\partial b_o}
=\sum_{n=0}^{B-1}
\sum_{i=0}^{H_{\mathrm{out}}-1}
\sum_{j=0}^{W_{\mathrm{out}}-1}
\Delta_{n,o,i,j}.}
\tag{A.9.3}
$$

### Kernel 梯度

由 (A.9.1)，

$$
\frac{\partial Y_{n,o,i,j}}
{\partial K_{o,c,u,v}}
=X_{n,c,\,is_h-p_h+ud_h,\,js_w-p_w+vd_w}.
$$

对所有使用同一 kernel 参数的位置求和：

$$
\boxed{
\frac{\partial L}{\partial K_{o,c,u,v}}
=\sum_{n,i,j}
\Delta_{n,o,i,j}
X_{n,c,\,is_h-p_h+ud_h,\,js_w-p_w+vd_w}.}
\tag{A.9.4}
$$

这说明 kernel 梯度是输入 patch 与输出误差之间的相关求和；batch 求均值还是求和由 $\Delta$ 中是否已含归一化决定。

### Input 梯度

固定输入位置 $(n,c,r,s)$。它只影响满足

$$
r=is_h-p_h+ud_h,
\qquad
s=js_w-p_w+vd_w
$$

的输出项。因此

$$
\boxed{
\frac{\partial L}{\partial X_{n,c,r,s}}
=\sum_{o,i,j,u,v}
\Delta_{n,o,i,j}K_{o,c,u,v}
\mathbf 1\!\left[
\begin{array}{l}
r=is_h-p_h+ud_h,\\
s=js_w-p_w+vd_w
\end{array}
\right].}
\tag{A.9.5}
$$

(A.9.5) 对 stride、dilation 和 padding 都有效，也明确给出了边界裁剪所需的索引条件。

## A.9.3 单位步幅下的翻转关系

为看清常见的 `rot180` 说法，取单样本、单输入/输出通道、$s_h=s_w=d_h=d_w=1$。用相对于参考坐标零的有限 offset 表示 kernel，令 $\Delta$ 在输出区域以外按零处理。

$$
Y_{i,j}=\sum_{u,v}X_{i+u,j+v}K_{u,v}.
$$

由 (A.9.5)，

$$
\frac{\partial L}{\partial X_{a,b}}
=\sum_{u,v}\Delta_{a-u,b-v}K_{u,v}.
\tag{A.9.6}
$$

若数学卷积定义为

$$
(A*B)_{a,b}=\sum_{u,v}A_{a-u,b-v}B_{u,v},
$$

则 (A.9.6) 是

$$
\nabla_XL=\Delta*K.
$$

若仍用前向互相关算子 $\star$ 表示，则

$$
\nabla_XL
=\Delta\star\operatorname{rot180}(K),
\tag{A.9.7}
$$

并按前向 padding 选择 full 结果中的原输入区域。数组下标下的
$\operatorname{rot180}(K)_{u,v}=K_{K_h-1-u,K_w-1-v}$；只有在先固定边界和 offset 约定后，(A.9.7) 才不会产生一格偏移。

## A.9.4 Transposed convolution 是伴随，不是逆

固定 kernel 后，(A.9.1) 对 $X$ 是线性映射 $\mathcal C_K:X\mapsto Y-b$。按 Frobenius 内积，输入梯度满足

$$
\langle\Delta,\mathcal C_K(X)\rangle_F
=\langle\mathcal C_K^*(\Delta),X\rangle_F,
$$

所以

$$
\nabla_XL=\mathcal C_K^*(\Delta).
\tag{A.9.8}
$$

实现转置卷积时，把误差按步幅放回相应格点，再按 dilation、padding 和原输入区域处理边界。原输入长度决定伴随算子的输出形状。以单个空间轴为例，若前向输入长度为 $H$，则 (A.9.2) 的余数为

$$
r=H+2p_h-d_h(K_h-1)-1-s_h(H_{\mathrm{out}}-1),\qquad 0\le r<s_h.
$$

在对应位置使用余数 $r$ 作为 `output_padding`，可把转置结果的长度还原为 $H$。例如取长度为 $2$ 的核、步幅 $2$、dilation $1$ 和零 padding，长度 $4$ 和 $5$ 都产生长度 $2$，对应的余数各为 $0$ 和 $1$。对原长度为 $5$ 的输入，第五个位置从未参与前向，伴随在该处给出的梯度为零。尺寸可以还原，遗漏的输入值无法由这两个输出确定。

用一个单通道的一维算例可同时复核三类梯度。设输入 $X=(1,2,3)$，核 $K=(2,-1)$，步幅和膨胀率均为 $1$，无填充，偏置 $b=0$。前向结果为 $Y=(0,1)$。取线性损失 $L=3Y_0+4Y_1$，于是 $\Delta=(3,4)$。两处输出都贡献同一个偏置和同一个核，因此

$$
\nabla_bL=3+4=7,\qquad
\nabla_KL=(3\cdot1+4\cdot2,\ 3\cdot2+4\cdot3)=(11,18).
$$

输入的中间一项影响两处输出，输入梯度为 $(6,-3+8,-4)=(6,5,-4)$。代回伴随等式，左边是 $\Delta^\mathsf TY=4$，右边是 $(6,5,-4)^\mathsf TX=6+10-12=4$。

## A.9.5 多通道、groups 与 depthwise 情形

(A.9.3)--(A.9.5) 已包含普通多输入/输出通道。若 `groups=G`，要求 $G$ 同时整除 $C_{\mathrm{in}}$ 和 $C_{\mathrm{out}}$，每个输出通道只连接对应组内的 $C_{\mathrm{in}}/G$ 个输入通道；上述对 $c$ 或 $o$ 的求和必须限制在连接集合内，kernel 形状变为

$$
C_{\mathrm{out}}\times(C_{\mathrm{in}}/G)\times K_h\times K_w.
$$

Depthwise convolution 取 $G=C_{\mathrm{in}}$、$C_{\mathrm{out}}=m C_{\mathrm{in}}$，其中正整数 $m$ 是 depth multiplier。每个输出通道只接一个输入通道，每个输入通道对应组内的 $m$ 个输出通道。

## A.9.6 来源

- LeCun et al., [*Gradient-Based Learning Applied to Document Recognition*](https://doi.org/10.1109/5.726791), 1998。
- Dumoulin & Visin, [*A Guide to Convolution Arithmetic for Deep Learning*](https://arxiv.org/abs/1603.07285), 2016。
