# 事件驱动稀疏更新：prior art 核查（2026-12）

> 核查对象：Event-gated Sparse Update RNN。膜电位 u 越阈值才发放；循环写入只碰活跃列（H×k）；全局 top-K 控制 f=k/(B·H)；前向硬掩码、反向 STE 软掩码。
> 检索方式：WebSearch + 原文抓取（arXiv abs/HTML/PDF、会议 proceedings）。共 16 次检索（14 次成功、2 次返回 error 记为未找到），检索词逐条列在 evidence/search-log.md。
> 标注：**已证实** = 论文原文/摘要原句可引；**推测** = 我的归纳，不可当事实用。

## 结论

1. **机制不新。** EGRU（ICLR 2023）已经是「过阈值才发放 + 硬事件 + surrogate 梯度 + 前向与反向代价 ∝ 事件数 + MAC 按活动稀疏成比例减少」；suRNN（arXiv 2603.02226，2026-02）是 2026 年的神经元级二值开关版，用 STE，并给出 83% 稀疏下 5.3× 的单步延迟实测。我们这条公式不是空白。
2. **「batch 并集吃掉稀疏」已被三篇论文正面写过，并各有解法**（Polar Sparsity 换成 batch-invariant 的 attention-head 稀疏；TEAL 用 batch 平均幅度；COLM 2026 用 top-k 替换阈值）。但全部在 LLM 推理侧，活跃比例在 5%–50%，**没有一篇在 f≈0.2% 的区间给数**。
3. **真正剩下的空白是三件事的交集**：f ≤ 0.5% 还能不能学（无曲线）、batch 64 的 GPU 上是否真有墙钟收益（现有收益全在 batch 1 或专用硬件）、以及把 union 当预算而不是把 per-sample rate 当预算（无人做过）。机制本身没有空白。

---

## 逐条回答

### Q1. 有没有「按活跃单元 gather、循环 matmul 代价 ∝ 活跃数」的 RNN/序列模型？

**有，至少三处，且其中一处就是 RNN。**

- **EGRU（最接近，必须先读）** — Subramoney, Nazeer, Schöne, Mayr, Kappel, *Efficient recurrent architectures through activity sparsity and sparse back-propagation through time*, **ICLR 2023**（notable-top-25%）。原文：「we add an auxiliary internal state c_i, and replace y with the event-based form `y_i = c_i · H(c_i − θ_i)`」，`c_i ← u_i z_i + (1−u_i) c_i − y_i`，θ_i 是**可学习**阈值；「If optimally implemented an activity sparsity of 80% will require 80% fewer MAC operations compared to a standard GRU」，且反向也稀疏（surrogate 梯度在 |c−θ|<ε 外恒为 0，β<α）。代码 <https://github.com/KhaleelKhan/EvNN/>。→ **与我们的机制逐项对应：阈值、硬事件、reset、surrogate/STE、代价 ∝ 事件数。**
  <https://arxiv.org/abs/2206.06178>
- **suRNN（2026，最新、最像）** — Yin, Wang, Tan, Bohte, Corradi, Li, *Efficient Sparse Selective-Update RNNs for Long-Range Sequence Modeling*, arXiv **2603.02226**（v1 2026-02-11，v2 2026-04-30）。原文：「In a mask-aware implementation, neurons with g_t,i = 0 need not contribute to Δh_t, so **the cost of the forward and backward passes can scale with Σ g_t,i ≤ H rather than H**」，且「`g_t,i ∈ {0,1}`，用 STE 处理不可微」。基准覆盖 LRA / WikiText-103 / selective copy / sCIFAR / Mackey-Glass。
  <https://arxiv.org/abs/2603.02226>
- **更早但更粗的**：Skip RNN（ICLR 2018）在**整状态**级别跳过更新（`s_t = u_t·S(s_{t−1},x_t) + (1−u_t)·s_{t−1}`，STE 二值化），不是逐单元、也不缩小 matmul 宽度；<https://arxiv.org/pdf/1708.06834>。MoD（arXiv 2404.02258）是 token 级 top-k 跳层，非 RNN；<https://arxiv.org/html/2404.02258v1>。
- **gather 本身（把「dense W × sparse x」变成「窄 matmul」）** 在 SAS（ICLR 2024）里被明确写成等价变换：「a matmul between sparse/wide activation X̃ and dense/wide weight W̃ could be reduced into the matmul between dense/narrow activation X and dense/narrow weight W ... W is constructed by **locally routing the weight elements** from W̃ that correspond to the nonzero activation elements」；<https://proceedings.iclr.cc/paper_files/paper/2024/file/ca0aa7883e7dff43b6d1e44bb8c75127-Paper-Conference.pdf>。
- 事件驱动**仿真**层面：SparseProp（NeurIPS 2023）把每个网络 spike 的代价从 O(N) 降到 O(log N)；<https://papers.neurips.cc/paper_files/paper/2023/file/0b443d358a391166d1fbf551fb53de02-Paper-Conference.pdf>。
- **block-sparse attention** 我没有单独核实到可引的墙钟原文（检索词 `Native Sparse Attention hardware-aligned block-sparse wall-clock speedup DeepSeek 2025` 返回失败），这条按 **未找到** 记，不作为证据。

### Q2. 「batch 并集导致稀疏失效」有没有论文明确讨论并提出解法？

**有，而且是被当作一个独立现象命名的。**

- **Polar Sparsity（NeurIPS 2025）** 定义了 union 集合 S_B：「neuron is retained if it is activated for **any** sequence in the current batch」，「As batch size increases, the union S_B typically grows, reducing the overall sparsity and limiting computational savings」；摘要直接说「does not scale to large batch sizes due to **union of active neurons quickly approaching dense computation**」；**解法**是转向 batch-invariant 的 attention-head 稀疏（batch1→大 batch 吞吐 2.2×，比 DejaVu 高 2×）。
  <https://papers.neurips.cc/paper_files/paper/2025/file/7a8d03dfe3c0b10f3d418b791c46c918-Paper-Conference.pdf>
- **TEAL（ICLR 2025）§5.4.4「BATCHED SPARSIFICATION」**：「The key challenge is that **different inputs may prefer different sparsity patterns**. We need to find a subset of weight columns associated with activations that are relatively low-magnitude for the entire batch」；**解法**是按 batch 维平均幅度取阈值（batch-dependent threshold），并承认「does not scale as well to higher batch sizes」。
  <https://proceedings.iclr.cc/paper_files/paper/2025/file/f3f2ff9579ba6deeb89caa2fe1f0b99c-Paper-Conference.pdf> / <https://www.together.xyz/blog/teal-training-free-activation-sparsity-in-large-language-models>
- **Batch-wise Adaptive Pruning（COLM 2026）** — 把这件事讲得最狠，且结论直接支持「用 top-k 而不是阈值」：「a batch must share a single pruning mask ... the threshold ... no longer matches the aggregated distribution, so **the realized sparsity ratio drifts and accuracy ... collapses under batched inference**」；「**Replacing this threshold with top-k selection** ... is what allows accuracy to be maintained under batching」，并指认阈值选择是 TEAL 在 batch 下崩溃的主因（50% 目标稀疏时掉 58.4–67.7 分）。
  <https://proceedings.colm.cc/paper_files/paper/2026/file/bcade016e3004543b289b33e7deb7472-Paper-Conference.pdf>
- **未找到**：把 `1-(1-f)^B` 写成显式设计约束或命名的论文。检索词：`sparsity union across batch / "effective sparsity" / collapse dense matmul sparse activation training`、`"activation sparsity" batch size union degrades sparsity collapse training`。公式本身在独立同分布假设下是初等概率结果，**不是文献结论**。

### Q3. 有没有「算力 ∝ 活跃数」与「精度」的定量权衡曲线？

**有，但全部落在 5%–50% 活跃（即 50%–95% 稀疏）区间，没有到 0.2%。**

- EGRU 在 DVS Gesture 上：EGRU(512) **activity sparsity 83.8%、backward 46.8%、test acc 88.0%**；EGRU+DA(1024) 78.8% / 58.2% / 97.1%——即活跃比例 ≈ 16%–21%，精度不掉。<https://arxiv.org/abs/2206.06178>
- 活动稀疏 × 权重稀疏的 MAC–困惑度表（PTB，EGRU）：85% 权重稀疏 → **3.1M MAC / val PPL 57.7**；90% → 2.0M / 58.3；95% → 1.0M / 66.5；两者组合最高 **20× 减算且 PPL<60**。<https://arxiv.org/html/2311.07625v2>
- 线性 RNN 的 iso-accuracy Pareto：**2× 少算、36% 少内存**（Loihi 2 上落地）。<https://arxiv.org/pdf/2502.01330v2>
- 反方向的定量结论（次级来源，slides）：「performance stays nearly flat at moderate activation sparsity and **collapses abruptly once sparsity exceeds ~70%**」——注意这是**稀疏度**>70%，对应 f<30%，与我们的 f=0.2% 差两个数量级。<https://nips.cc/media/neurips-2026/Slides/149709_W6KmnCp.pdf>
- **未找到**任何 f<1% 的 accuracy-vs-active-fraction 曲线。检索词：`accuracy vs active fraction sparsity tradeoff curve`、`top-k activation sparsity training straight-through`、`dynamic sparse training recurrent`。

### Q4. 2026 年有没有「可微、可批量训练、且报告真实墙钟收益」的 LIF/脉冲工作？

**有，但收益全部集中在 batch=1 或专用硬件；batch 一大就塌。**

- **suRNN（2026-02）**：mask-aware C 实现，sequential MNIST，**83% 稀疏下 466 ms → 88 ms 每步（5.3×）**。同一篇 Appendix 图 A2 明确说 stepwise（事件驱动、逐控制流）实现「incurs rapidly growing cost」，比 one-pass cuDNN fused 版本慢——即**他们自己的主实验走的是 dense cuDNN + mask，不是真稀疏**。
  <https://arxiv.org/html/2603.02226v2>
- **SHARP（2026-12，最新）** FPGA 事件驱动循环 SNN：batch 1 时 **19× 吞吐 / 45× 能耗**，**batch 64 只剩 1.9× / 4.3×**。<https://arxiv.org/abs/2612.15178>
- **SpiNNaker2 上的 EGRU**：与 A100 batch 1 同困惑度，能耗低 18×，但**更慢**（次级来源：8.6× 时间；batch 6 时 A100 只需一半能耗）。<https://arxiv.org/abs/2312.09084> / <https://scads.ai/research/ai-algorithms-and-methods/methods-and-hardware-for-neuro-inspired-computing/projects/efficient-large-scale-deep-learning-on-spinnaker2> / <https://github.com/aihpi/workshop-spinnaker2/blob/main/01_knowledge_base/04_applications.md>
- **DSTD（2026-07）**：约 100× 峰值内存、20× 训练时间——但基线是「精确 spike-time 计算」，不是稠密 GPU。<https://arxiv.org/abs/2607.14672>；**Bullet Trains（2026-03）** 的 44× 同理，基线是串行模拟。<https://arxiv.org/html/2603.13283v2>
- 反面事实（对 GPU 上的「名义 FLOPs」最致命）：GPU 上「every neuron in an SNN is updated at every step」，SNN 在 Jetson GPU 上的功耗随输入稀疏度变化 **<1%**（SHARP 引 Müller-Cleve et al. 2022）。<https://arxiv.org/html/2612.15178v1>
- **结论**：2026 年「可微 + 可批量训练 + 真实墙钟」是有的，但**没有一篇报告 batch 64 的 GPU 上跑赢稠密基线**。

### Q5. 标准基准是什么？只用 MQAR / copy / dmts 够不够？

- **MQAR 是标准，且是当前最相关的一个。** 由 Zoology（Arora et al., ICLR 2024）正式提出：「we develop a new formalization of the task called multi-query associative recall (Mqar) that better reflects actual language」；attention 在恒定 width 64 下完美解，gated-conv 需要 width 随序列线性增长。<https://arxiv.org/html/2312.04927v1>
- **copy / copying-memory 是标准**：suRNN 直接在 T=5000 上做对比（Fig. 2b，引 Le et al. 2015）。<https://arxiv.org/html/2603.02226v2>
- **dmts 不是标准的 ML 基准名**。检索 `"delayed match to sample" dmts benchmark spiking` 命中的几乎全是心理学/神经科学量表；ML 侧对应的是 **DMS（delayed match-to-sample）**，例如 Masse et al. 2019 训练 20 个网络解 DMS。<https://www.cns.nyu.edu/wanglab/publications/pdf/masse.nn2019.pdf> → 用 dmts 可以，但**对外不能声称这是该领域的标准基准**。
- **同类论文的标配是「合成 + 至少一个真实数据集 + 一个硬件/延迟数字」**：EGRU = DVS Gesture + sMNIST/psMNIST + PTB + WikiText-2；suRNN = LRA + WikiText-103 + sCIFAR + Mackey-Glass + selective copy。<https://arxiv.org/abs/2206.06178> <https://arxiv.org/abs/2603.02226>
- **判断（推测，需自证）**：若主张是「极稀疏下的可学习性边界」，mqar/copy/dmts 的 f-扫描是合适的，但**不能挂 efficiency 的名义**；若主张 efficiency，纯合成任务不够——审稿人会要真实数据集 + batch 64 墙钟。

---

## 与我们设计的差异（具体到机制）

| 维度 | EGRU (2023) | suRNN (2026) | 我们 (models2.py / esu.py) |
|---|---|---|---|
| 谁决定发放 | 可学习 per-unit 阈值 θ_i，`H(c_i−θ_i)` | 学出来的 gate generator 产生 `g_t,i∈{0,1}` | **膜电位 \|u\| 的全局 top-K 分位数** |
| 稀疏度控制 | 靠 weight decay 间接调，训练后涌现 | 靠 gate 学习 + 稀疏正则 | **精确**：K = round(f·B·H) |
| 预算的作用域 | per-unit，无预算 | per-neuron，无预算 | **跨整个 batch（B×H）**，样本互相抢名额 |
| 反向稀疏 | **是**，surrogate 在阈值外恒 0（β<α） | 是（STE） | **否**：STE 软掩码全程稠密反传 |
| 前向是否真省算力 | 理论 + SpiNNaker2 落地；PyTorch 版仍是稠密 | 主实验 one-pass cuDNN（稠密+mask），仅附录 C 实现 5.3× | 未在 GPU 上验证；microbench 报 3.5×–6.5×（本机） |
| 重置 | `c ← c − y`（减去发放值） | 残差式 `h ← h + g·Δh`，不清零 | `u ← u·(1−hard)`（清零） |
| 阈值符号 | 带符号（`c > θ`） | gate 网络输出 | **绝对值 `\|u\|`** |

差异里**真正只有我们有的**两条：
1. **跨 batch 的 top-K 预算**（f 精确到 k/(B·H)）。文献里只有 per-sample global top-k（<https://arxiv.org/pdf/2603.03131>，CNN 上按样本展平 C·H·W 取 top-k）和 batch 共享 mask 的 top-k（COLM 2026）。**没有找到跨样本竞争同一预算的做法。**
2. **把 union 当设计对象的意识**。EGRU/suRNN 都在压 per-unit 发放率，没人处理 union。

差异里**我们比 EGRU 弱**的一条：EGRU 的反向也稀疏（§3.2、§3.3 明确写 β<α 且内存按 β 存），我们的 STE 反向是稠密的。所以「训练省算力」这个卖点我们只覆盖前向。

差异里**尚未被任何人证实**的一条（推测）：GPU 上 gather 出来的 H×k 小 matmul 打不过一次 H×H 大 matmul。支持证据：suRNN 自己 Fig A2（stepwise 比 one-pass 慢）、EGRU 用词「**if optimally implemented**」、SHARP 引「SNN 在 Jetson GPU 上功耗随稀疏度变化 <1%」。这条如果成立，我们的 H×k 在 4090 上不会变成墙钟。

---

## 如果要做新的，只剩哪些角度

按「文献确实没有」排序，每条都注明最近的历史点在哪：

1. **f ≤ 0.5% 的可学习性边界。** 文献里最稀疏的实测点是 EGRU 的 83.8% activity sparsity（f≈16%，DVS Gesture，精度 88.0%）；LLM 推理侧到 90–95% 稀疏。**再往下没有任何 accuracy 曲线**，也没有「低于多少 f 就学不动」的定量结论。这是唯一一个「没人到过」的区间，且我们已经有一个可跑的扫描器。
2. **batch 64 的 GPU 墙钟。** SHARP 自己给出 batch1→64 收益从 19× 掉到 1.9×；EGRU 在 SpiNNaker2 上 batch 6 就被 A100 反超。**没有任何论文报告 batch 64 上 event-sparse RNN 跑赢稠密基线。** 要填这个空白，必须给 `torch.cuda.Event` 级别的实测，而不是 MAC 计数。
3. **把 union 当预算，而不是把 per-sample rate 当预算。** 现有做法都是「先定 per-sample 稀疏度，再抱怨 union 变大」，Polar Sparsity 干脆换到 batch-invariant 的维度（attention head）来绕开。**没有论文直接优化 union 集合本身**（例如对 union 大小做 top-K、或给 union 加显式预算）。我们现在的 `K=f·B·H` 恰好是「per-sample 预算」，不是 union 预算——这一点如果反过来做，是空白。
4. **训练时的真稀疏循环，而不是推理时。** EGRU 的稀疏 BPTT 是理论 + 芯片；suRNN 的 5.3× 是单步推理延迟（且比 one-pass 慢）。**训练循环里 H×k 的实际收益没有公开测量。** 这个空白对应我们最想说的那句话。
5. **event-gated 非线性 RNN 的容量–稀疏 Pareto 曲线。** 2502.01330 在**线性** RNN 上做了 iso-accuracy Pareto（2× 少算）；EGRU 只在固定点上报数。**没有人画出「f 从 50% 扫到 0.1% 时精度怎么掉」的完整曲线。** 这正是我们 calib/扫描脚本在做的事。

反面提醒（推测）：如果 1 和 2 的答案都是「不行」——f=0.2% 学不动、且 batch 64 墙钟不省——那么这个架构的**唯一**可发表形态是「极稀疏可学习性边界」这个负结果 + union 预算分析，而不是「更省算力的 RNN」。

---

## 参考列表

1. Subramoney et al. *Efficient recurrent architectures through activity sparsity and sparse back-propagation through time.* ICLR 2023. <https://arxiv.org/abs/2206.06178> · 代码 <https://github.com/KhaleelKhan/EvNN/>
2. Yin, Wang, Tan, Bohte, Corradi, Li. *Efficient Sparse Selective-Update RNNs for Long-Range Sequence Modeling.* arXiv:2603.02226 (2026-02). <https://arxiv.org/abs/2603.02226>
3. Mukherji, Schöne, Nazeer, Mayr, Subramoney. *Activity Sparsity Complements Weight Sparsity for Efficient RNN Inference.* arXiv:2311.07625. <https://arxiv.org/html/2311.07625v2>
4. *Polar Sparsity: High Throughput Batched LLM Inferencing with Scalable Contextual Sparsity.* NeurIPS 2025. <https://papers.neurips.cc/paper_files/paper/2025/file/7a8d03dfe3c0b10f3d418b791c46c918-Paper-Conference.pdf>
5. *TEAL: Training-Free Activation Sparsity in Large Language Models.* ICLR 2025. <https://proceedings.iclr.cc/paper_files/paper/2025/file/f3f2ff9579ba6deeb89caa2fe1f0b99c-Paper-Conference.pdf>
6. *Batch-wise Adaptive Pruning.* COLM 2026. <https://proceedings.colm.cc/paper_files/paper/2026/file/bcade016e3004543b289b33e7deb7472-Paper-Conference.pdf>
7. *SHARP: Sparse Hardware for Accurate Recurrent Processing.* arXiv:2612.15178 (2026-12-09). <https://arxiv.org/abs/2612.15178>
8. *Scalable Training of Continuous-Time SNNs with Differentiable Spike-Time Discretization.* arXiv:2607.14672. <https://arxiv.org/abs/2607.14672>
9. *Bullet Trains: Parallelizing Training of Temporally Precise SNNs.* arXiv:2603.13283. <https://arxiv.org/html/2603.13283v2>
10. Nazeer et al. *Language Modeling on a SpiNNaker 2 Neuromorphic Chip.* arXiv:2312.09084. <https://arxiv.org/abs/2312.09084>
11. *SpiNNaker2: A Large-Scale Neuromorphic System...* arXiv:2401.04491. <https://arxiv.org/abs/2401.04491>
12. *Accelerating Linear RNNs for the Edge with Unstructured Sparsity.* arXiv:2502.01330. <https://arxiv.org/pdf/2502.01330v2>
13. Campos et al. *Skip RNN: Learning to Skip State Updates.* ICLR 2018. <https://arxiv.org/pdf/1708.06834>
14. Raposo et al. *Mixture-of-Depths.* arXiv:2404.02258. <https://arxiv.org/html/2404.02258v1>
15. *SAS: Structured Activation Sparsification.* ICLR 2024. <https://proceedings.iclr.cc/paper_files/paper/2024/file/ca0aa7883e7dff43b6d1e44bb8c75127-Paper-Conference.pdf>
16. Engelken. *SparseProp.* NeurIPS 2023. <https://papers.neurips.cc/paper_files/paper/2023/file/0b443d358a391166d1fbf551fb53de02-Paper-Conference.pdf>
17. Arora et al. *Zoology: Measuring and Improving Recall in Efficient Language Models.* ICLR 2024. <https://arxiv.org/html/2312.04927v1>
18. Wang. *Joint Training Across Multiple Activation Sparsity Regimes.* arXiv:2603.03131. <https://arxiv.org/abs/2603.03131>
19. Masse et al. *Circuit mechanisms for the maintenance and manipulation of information in working memory.* Nat. Neurosci. 2019. <https://www.cns.nyu.edu/wanglab/publications/pdf/masse.nn2019.pdf>

---

## 附注：本机代码事实（不是文献，但会影响上面结论的适用性）

- `models2.py#L214` 把 `theta_i` 注册为 buffer、初值 0.5，**全文再没有任何赋值**；`models2.py#L234` 的软掩码 `sigmoid((|u|−θ_i)/τ)` 用的就是常数 0.5，而 `L233` 的硬掩码用的是 top-K 分位数。→ **STE 的软阈值与硬阈值不是同一个值**，反向梯度与真实稀疏模式错位。`esu.py#L142` 里是用 `kthvalue` 更新 θ_i 的，两个文件行为不一致。
- `results/status.json`：正在跑的 `event@0.002` 在 `mqar4` 上 `acc=0.0469`（16 类随机基线 0.0625），单 seed，30.6 s/job。**这只是单点，不能当结论**，但它说明 f=0.2% 这一档目前没学到东西。
- `runner.py#L23-24` 导入的是 `models2`/`tasks2`，所以 24h 任务用的是上面那个 θ 不一致的版本。

---

## 第二轮核查（2026-12-13）：机制级——「阈值不 detach 的 top-K 门控」

第一轮核查的是**整体机制**（过阈值发放 + 硬事件 + 代价 ∝ 事件数），结论是 EGRU / suRNN 已占。
第二轮核查的是随后在消融里冒出来的**一个具体设计点**：把同 batch 的精确 top-K 阶统计量当阈值，
**且不 detach**，配 STE 硬门控。检索面：arXiv API（摘要）、arxiv.org/html 正文、GitHub 代码搜索、
PyTorch 源码、网页搜索。**未查 Google Scholar 全库、知网、OpenReview 正文。**

| # | 事实 | 出处 | 可靠度 |
|---|---|---|---|
| 1 | `torch.kthvalue` 反向是 value-selecting reduction，梯度只写到第 K 个下标 | pytorch `tools/autograd/derivatives.yaml` L931 | verified |
| 2 | 因此「thr 不 detach」= 每步给**边界元素**额外一路梯度（经 sigmoid 项），不改其它元素掩码 | 由 1 推出 | inferred |
| 3 | DS-ATGO（AAAI-26）阈值 = 每 batch 每步 `f_c·(E(U)+√VAR(U))`（均值+1σ 近似分位数），BN 式滑动平均，无 detach 字样 | arXiv:2511.13050 Eq.(5)(6) | verified（公式）/ inferred（不 detach） |
| 4 | 阈值本身带梯度不新：TrSG 专门稳定 ∂L/∂V_thr | arXiv:2511.08708（WACV 2026） | verified |
| 5 | QAct 用 batch 分位数当阈值，但**分位数当常数不进梯度** | arXiv:2405.11573v2 §2 Eq.(5) | verified |
| 6 | 可微 top-K 文献承认「阈值梯度只经边界分数」，但那是为 sum-to-K 服务 | arXiv:2608.06912 §2；DFTopK arXiv:2510.11472 | verified |
| 7 | MPBN（ICCV 2023）用 batch μ,σ 改写 V_th，推理时折回阈值 | ICCV 2023 openaccess Eq.(13) | verified |
| 8 | k-WTA 类工作用硬 top-k，反向不给阈值梯度 | arXiv:1905.10510 | verified |
| 9 | **未找到**「同 batch 精确 top-K 阶统计量 + 阈值不 detach + STE 硬门控」用于脉冲/事件 RNN 的等价工作 | 上列检索源；无命中 | inferred（否定证据） |

**差异归纳**：
- 特征 A（阈值 = 同一 batch 的**精确阶统计量**）：最近替代物是均值+1σ（DS-ATGO）与 batch 分位数（QAct）。
- 特征 B（阈值**不 detach**、梯度穿过该统计量）：batch 统计量 + 梯度有（DS-ATGO、MPBN），阶统计量 + 梯度有（DFTopK），**两者同时成立没找到**。
- 特征 C（STE 硬门控）：QAct 是最接近的先例，但它把阈值固定。

**结论**：这一设计点是 **(b) 有近似工作、无等价工作**。
按「没搜到 ≠ 不存在」的纪律，**本文不主张它是新的**；可以主张的是实测事实：
阈值参与梯度时 acc 0.288 / 并集 9.9%，detach 掉后 0.122 / 3.7%，而无 STE 时两者完全相同（见 §1c）。

**未覆盖**：Google Scholar / 知网 / OpenReview 正文；未上 arXiv 的会议短文。
另：没有找到任何原文写「自适应阈值我们 detach 掉」，所以「SNN 惯例是 detach」这话没有实证，
不能当结论用。
