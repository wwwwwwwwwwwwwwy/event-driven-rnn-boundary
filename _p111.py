import io
p = "PRIOR_ART.md"; s = io.open(p, encoding="utf-8").read()
add = """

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
"""
assert "第二轮核查" not in s
io.open(p, "w", encoding="utf-8").write(s.rstrip() + add)
chk = io.open(p, encoding="utf-8").read()
print("PRIOR_ART.md bytes:", len(chk.encode("utf-8")))
