# 第六章 推理效率与模型服务

当一个用户上传长文档时，另一位用户的回答可能已经生成到一半。前一请求要先处理整段输入，后一请求每隔一小段时间都需要设备再算一个词元。服务调度要让这两类请求共用计算资源，同时尽量减少彼此的阻塞。

![推理服务从模型到在线请求的优化层次](chapter_05/images/inference_speed_stack.svg)

## 6.1 Prefill 与 Decode 是两种工作负载

对于一个没有命中缓存的输入，decoder-only Transformer 在 **prefill** 阶段计算输入词元的 key/value，并可用最后一个有效输入位置的 logits 选出首个输出词元。**Decode** 阶段通常把已选出的新词元送入模型，更新缓存并计算下一词元的分布。分块 prefill 和前缀复用可以改变输入计算的调度。投机解码有时一次迭代可确认多个输出。

| 阶段 | 单次迭代处理的 token | 常见资源特征 | 主要用户指标 |
| --- | ---: | --- | --- |
| prefill | 一段或整段输入 | 较大矩阵、长序列 attention | time to first token，TTFT |
| decode | 通常每请求一个新 token | 反复读取权重与 KV、迭代调度 | inter-token latency / TPOT |

在同一观察侧，设请求到达、首个词元返回、末个词元返回和请求结束的时刻分别为 $t_a,t_f,t_l,t_e$，输出词元数为 $N_o$。以下 TTFT 口径只对确实返回了首词元的请求定义。

$$
\operatorname{TTFT}=t_f-t_a,
\qquad
\operatorname{E2E}=t_e-t_a,
$$

$$
\operatorname{TPOT}=\frac{t_l-t_f}{N_o-1}
\quad(N_o>1).
$$

末词元返回与连接结束之间可能还有收尾开销，因此单独记 $t_l$。若记录的是多个词元合并发送的流式消息，还应说明时间戳对应消息还是词元。词元吞吐是观察窗口中的输出词元数除以墙钟时间。以请求计的 **goodput** 是同一窗口内满足延迟或质量 SLO 的完成请求数除以墙钟时间。报告时还应给出长度分布、并发、各延迟分位数与失败率。

## 6.2 每层计算量：为什么两阶段瓶颈不同

考虑宽度 $d$、MLP 中间宽度 $d_{ff}$ 的 dense decoder，令 $H_qd_h=d$，先假设标准 MHA 和 SwiGLU。以一次乘加为一个 MAC，忽略 bias、norm 和低阶项。

### 6.2.1 Prefill

长度 $T$ 的 Q/K/V/output 投影约需 $4Td^2$ MAC，SwiGLU 三个矩阵约需 $3Tdd_{ff}$ MAC。若 attention 计算完整 $T\times T$ 分数与 value 汇聚，两部分合计约为 $2T^2d$ MAC。按这些主要矩阵运算估计，单层用量为

$$
C_{\mathrm{prefill}}^{(\ell)}
\approx4Td^2+3Tdd_{ff}+2T^2d.
$$

因果 attention 只有下三角有效，能利用该结构的 kernel 会降低二次项常数，但阶仍为 $\Theta(T^2d)$。当 $d$ 和 $d_{ff}$ 很大、$T$ 尚未超过宽度量级时，线性投影仍可占主要计算；所以“attention 是二次的”不表示任何实际长度下它都支配运行时间。

### 6.2.2 Decode

已有 KV cache 时，考虑把一个新词元送入模型，并设它能读取的上下文长度（包含自身）为 $T$。这一步为随后要生成的词元计算 logits，单层约需

$$
C_{\mathrm{decode}}^{(\ell)}
\approx4d^2+3dd_{ff}+2Td.
$$

前两项只处理一个新 token；attention 的 query 仍需与全部历史 key 点积并汇聚 value，所以随 $T$ 线性增长。若使用 GQA/MQA，Q 与 output 投影仍约为 $2d^2$，K/V 投影则从 $2d^2$ 降为

$$
2dH_{kv}d_h.
$$

decode 低 batch 时，每一步只用少量新 token，却要再次读取大量模型权重。算术强度

$$
I=\frac{\text{运算次数}}{\text{从高带宽内存搬运的字节数}}
$$

因而偏低，常受内存带宽而非峰值 FLOPs 限制。提高 batch 能让同一份权重读取服务更多 token，提高 $I$，代价是排队和尾延迟。

这些式子可以比较矩阵运算量。要估计时间，还得测出权重和缓存搬运的字节数、设备间通信以及调度等待。

## 6.3 KV Cache 的显存账本

自回归解码若每一步重新计算全部前缀，会重复生成历史 key/value。KV cache 保存各层已有状态，使新 token 只计算自己的 K/V，再查询旧缓存。忽略块元数据、对齐和临时 workspace 时，字节量近似为

$$
M_{\mathrm{KV}}
\approx2LBTH_{kv}d_hb,
$$

其中 $L$ 是层数，$B$ 是并发序列数，$T$ 是每条序列已缓存长度，$H_{kv}$ 是 KV 头数，$d_h$ 是每头维数，$b$ 是每个元素的字节数，前面的 $2$ 对应 key 与 value。

例如 $L=32,B=1,T=8192,H_{kv}=8,d_h=128,b=2$ 时，

$$
M_{\mathrm{KV}}
=2\times32\times8192\times8\times128\times2
=2^{30}\ \text{bytes}=1\ \text{GiB}.
$$

若其他量不变而使用 $H_{kv}=32$ 的 MHA，则是 $4$ GiB；并发 $B=16$ 时分别约为 $16$ GiB 与 $64$ GiB。这还没有计模型权重、激活、allocator 保留和通信缓冲。

上式假设各请求的缓存长度相同。若每条请求长度为 $T_i$，无共享前缀且只计实际元素，可用 $\sum_{i=1}^B T_i$ 替换 $BT$。有块对齐、重复存储或前缀共享时，应再计算实际占用。

![上下文长度与 KV cache 占用](chapter_03/images/kv_cache_memory_curve.png)

## 6.4 分页式 KV 管理

若为每条请求预留一块“最大可能长度”的连续显存，大量空间会因输出提前结束而空置；若只按当前长度连续扩容，又会产生外部碎片和搬迁。分页式管理把逻辑 token 位置分成固定大小 block，并通过每请求的 block table 映射到非连续物理块。

一个请求增长时只需再分配物理块；最后一个块最多产生一个块以内的内部碎片。多个具有相同前缀的分支还可以让逻辑页指向同一只读物理块，发生分叉写入时再分配新块。PagedAttention 的“page”是 KV 内存管理抽象，不表示模型 attention 只看局部页面。

调度器必须处理以下状态：

```text
waiting -> prefill -> decode -> finished
             |          |
             +-> preempted / swapped / recompute <-+
```

当物理块不足时，可拒绝新请求、暂停并换出 KV、回收后重算前缀，或抢占低优先级请求。每种策略在吞吐、延迟与额外计算之间取舍。PagedAttention 与 vLLM 的研究入口见 [Kwon et al., 2023](SOURCE_NOTES.md#user-content-ref-kwon-pagedattention-2023)。

## 6.5 连续批处理与调度

GPU 喜欢较大的矩阵运算，请求却在不同时间到达、输入和输出长度未知。静态批处理等待整批完成，短请求会被长请求拖住。**连续批处理**在每次 decode 迭代重新组成活动 batch：完成请求离开，等待请求在资源允许时进入。

调度器每轮通常同时约束 token budget 与 KV block budget，并考虑：

- 请求优先级、等待时间和服务等级；
- 输入长度、当前上下文和最大输出限制；
- prefill 与 decode 对计算资源的竞争；
- adapter、量化工件和并行拓扑是否兼容批处理；
- 取消、超时、客户端断开和 streaming 背压；
- 抢占后保留、换出还是重算 KV。

长 prefill 若一次占满设备，会阻塞正在 decode 的交互请求。**chunked prefill** 把长输入拆成若干 token 块，与 decode token 共同装入迭代预算；它改善迭代公平性，却可能增加中间调度和 kernel 启动次数。

提高总吞吐的策略可能恶化某个长请求、低优先级请求或 P99。调度结论必须绑定到达过程和长度分布，不能只报告单一 batch size 的峰值。

## 6.6 量化与低精度

### 6.6.1 仿射量化

对整数码 $q_{\min}<q_{\max}$，若要求实数零能由整数码精确表示，先把观测范围扩为含零的 $[x_{\min},x_{\max}]$。即用观测最小值与零的较小者作 $x_{\min}$，用观测最大值与零的较大者作 $x_{\max}$。若 $x_{\min}<x_{\max}$，可取

$$
s=\frac{x_{max}-x_{min}}{q_{max}-q_{min}},
\qquad
z=\operatorname{clip}\left(
\operatorname{round}\left(q_{min}-\frac{x_{min}}s\right),
q_{min},q_{max}\right),
$$

$$
q=\operatorname{clip}
\left(\operatorname{round}(x/s)+z,q_{min},q_{max}\right),
\qquad
\widehat x=s(q-z).
$$

这里 $z$ 也被约束为整数区间中的可表示码。按最近舍入且没有触发裁剪时，误差满足 $|x-\widehat x|\le s/2$。一旦越出量化网格覆盖的范围，误差还会包含截断距离。例如观测范围为 $[1,2]$，若直接用跨度 $1$ 除以 $255$ 并把零点裁剪到无符号码的下界 $0$，可表示范围就会变为 $[0,1]$。先用 $[0,2]$ 算比例能覆盖这一校准区间。

扩张后的区间只有在全零时仍为常值。此时取任意正尺度并令所有元素的码等于 $z$，即可精确重构。若实现另设常值张量分支，非零常值 $x_c$ 也可选取同方向的码差 $q_c-z$，令 $s=x_c/(q_c-z)>0$，或者单独存储常值。对称量化用预先选定的零点，并按最大绝对值定尺度。非对称量化可更充分利用偏移分布的整数范围。

### 6.6.2 粒度与量化对象

尺度可以按整张量、输出通道或若干权重组成的 group 计算。更细粒度通常降低局部误差，却增加 scale 元数据、寻址和 kernel 复杂度。需要区分：

| 方案 | 低精度对象 | 主要收益与风险 |
| --- | --- | --- |
| weight-only | 模型权重 | 降低容量与权重带宽；激活仍较高精度 |
| weight + activation | 权重和矩阵输入 | 可能使用整数/低精度 tensor core；离群激活更难处理 |
| KV quantization | cache 中的 K/V | 直接降低长上下文与并发显存；误差随层和位置进入后续 attention |
| quantization-aware training | 训练中模拟量化 | 可适应误差；需要额外训练与工件管理 |

“模型是 4 bit”若不说明对象、group size、校准数据、累加精度和 kernel，信息不足。文件变小也不保证更快：设备若缺少对应内核，解包和反量化会抵消带宽收益。

验证至少比较任务质量、长上下文稳定性、极端 logit、吞吐、TTFT、TPOT 和实际峰值显存。GPTQ、SmoothQuant 与 AWQ 分别代表不同的 post-training 权重或权重-激活量化路线，来源见[卷内来源表](SOURCE_NOTES.md)。

![量化精度、模型质量和资源消耗的权衡](chapter_05/images/quantization_tradeoff.png)

## 6.7 保持目标分布的投机解码

设目标模型在当前前缀上的下一词元分布为 $p$，较便宜的 draft 分布为 $q$，两者定义在同一个有限词表上。它们应是实际使用的解码分布，例如在温度和截断处理之后分别重新归一化的分布。draft 先抽候选 $x\sim q$，因而抽到的 $x$ 满足 $q(x)>0$。精确校正的一步规则如下。

1. 以概率

   $$
   a(x)=\min\left(1,\frac{p(x)}{q(x)}\right)
   $$

   接受 $x$；
2. 若拒绝，则从残差分布

   $$
   p_{\mathrm{res}}(v)
   =\frac{[p(v)-q(v)]_+}{\sum_u[p(u)-q(u)]_+}
   $$

   重新采样，其中 $[z]_+=\max(z,0)$。若分母为零，则 $p=q$，拒绝事件的概率也为零，残差分布无需定义。

为什么它保持 $p$？候选 $v$ 通过接受路径出现的概率是

$$
\mathbb P(\text{提议 }v\text{ 且接受})=\min(q(v),p(v)).
$$

若 $q(v)>0$，等式由乘以接受概率得出。若 $q(v)=0$，这条路径的质量就是零。

拒绝的总概率等于 $\sum_u[p(u)-q(u)]_+$。若这个概率为正，乘以 $p_{\mathrm{res}}(v)$ 就补上 $[p(v)-q(v)]_+$。两条路径之和正好是 $p(v)$。

例如在词表 $(A,B,C)$ 上取 $q=(0.75,0.25,0)$，$p=(0.50,0.25,0.25)$。接受路径留下 $(0.50,0.25,0)$，其余 $0.25$ 走拒绝路径，并全部补给 $C$。就算 draft 从来提不出 $C$，目标分布仍可给它正概率。

实际算法让 draft 一次提出 $\gamma$ 个词元，目标模型并行计算各候选前缀上的 $p_i$，再从左到右校正。首个拒绝处改从残差分布抽样，并丢弃后面的候选。只要先前候选都已接受，当前提议仍是在相同前缀上由相应 $q_i$ 给出的下一词元。若全部接受且尚未达到停止条件，再从目标模型对下一位置的分布抽一个额外词元。每个实际输出位置的条件分布都与直接目标采样一致，完整序列也遵循同一停止规则，例如遇到结束词元即停止。

如果为了速度改用“分数足够高就接受”等启发式规则，上述等分布保证不再成立。收益取决于 draft 成本、接受长度、验证 batch 和硬件利用率；候选常被拒绝时，额外 draft 计算可能得不偿失。来源见 [Leviathan et al., 2023](SOURCE_NOTES.md#user-content-ref-leviathan-speculative-2023)。Medusa、EAGLE 和多 token 预测头改变候选产生方式，也必须单独说明其验证规则是否精确保持目标分布。

## 6.8 多设备并行与通信边界

大模型可能无法放入单个加速器。并行方式切分的是不同对象：

| 方式 | 切分对象 | 典型通信与限制 |
| --- | --- | --- |
| data parallel | 请求与模型副本 | 路由请求；每副本保留权重 |
| tensor parallel | 单层矩阵的行或列 | 每层 all-reduce / all-gather，受互连延迟影响 |
| pipeline parallel | 连续层段 | 阶段间传激活；小 batch 易出现 pipeline bubble |
| expert parallel | MoE 专家 | token dispatch/combine 的 all-to-all，易有热点 |
| context/sequence parallel | 长序列或 KV | attention 所需的环形或集合通信 |

推理时 data parallel 不需同步梯度，但不同副本的 KV、adapter 和请求队列仍需放置。tensor parallel 降低每设备权重，却让每个 token 的多层前向反复通信；网络带宽不足时，多卡可能比单卡更慢。

MoE 的总参数量大于每 token 激活参数量，但被路由 token 必须到达专家所在设备。专家负载不均和 all-to-all 尾部决定实际迭代时长，因此不能从激活 FLOPs 单独推出吞吐。

## 6.9 Prefill/Decode 分离与前缀复用

prefill 往往有较高算术强度，decode 常偏内存带宽和调度密集，服务系统可以把两者放到不同资源池。分离部署必须传输每层 KV；传输时间若接近节省的排队时间，收益会消失。两侧还必须匹配模型版本、adapter、KV 精度、位置编码和 cache layout。

共享系统提示、长文档前缀或生成分支时，可以复用同一前缀算出的 KV。复用要核对影响这些张量的配置和输入，例如实际的词元编号、位置、注意力掩码、模型及适配器版本。有图像或音频时还要核对媒体表示及预处理。访问缓存也要遵守数据隔离的权限范围。

![长序列注意力方案的效率边界](chapter_03/images/attention_efficiency_frontier.svg)

## 6.10 在线系统的正确性与恢复

滚动更新期间，同一会话的后续请求若被路由到不兼容的[部署版本](ch12_model_data_lifecycle.md)，必须重建 KV cache。流式请求中断后，恢复同一次输出需要继续使用相关模型配置、已经提交的词元前缀和采样状态，并在需要时重建等效的 KV。重传同一词元事件时，再用请求标识与词元序号去重。若服务选择重新生成一份答复，应将它标明为新的输出，避免接到已交付的半段答复上。

## 6.11 一次长输入为什么拖慢其他请求

分别开启和关闭分块 prefill，重放同一批请求，固定到达时刻、模型和解码配置。长请求进入队列后，同时记录它的首词元延迟和已经开始解码的短请求的词元间隔。若短请求停顿变长，可用运行时记录区分排队等待、prefill 分块的计算与调度开销，以及 KV 缓存换出后恢复或重算的成本。

主要来源包括 FlashAttention、PagedAttention/vLLM、GPTQ、SmoothQuant、AWQ 与精确投机解码研究，统一登记在[卷内来源表](SOURCE_NOTES.md)。
