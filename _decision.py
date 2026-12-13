import numpy as np, json
print("=== 决策计算：抗坍缩会让墙钟更好还是更差？ ===")
print("当前事件臂：每对放电率 p=0.202%，实测并集 9.13%，反解 Beff=47.3")
p = 0.00202
U_now = 0.0913
Beff_now = np.log(1-U_now)/np.log(1-p)
print("  Beff_now = %.1f （低于 batch 64 → 放电集中）" % Beff_now)
print()
print("抗坍缩（负载均衡/可学习阈值）的作用是让放电在样本间更均匀")
print("也就是让 Beff 从 %.1f 逼近 64。并集随 Beff 单调增：" % Beff_now)
for beff in (Beff_now, 55, 60, 64):
    U = 1-(1-p)**beff
    print("  Beff=%5.1f → 并集 %.2f%%（相对现在 %+.1f%%）" % (beff, 100*U, 100*(U/U_now-1)))
print()
print("并集上升 → 循环 matmul 的活跃行变多 → 计算量上升 → 墙钟更慢")
print("所以抗坍缩在**精度**上可能是正收益，在**墙钟**上确定是负收益。")
print()
print("=== 结论 ===")
print("目标要求的核心是效率。抗坍缩不能把 0.816 变回 >1，只会让它更小。")
print("因此 (a) 在逻辑上无法达成目标，应当选 (b)。")
json.dump({"p":p,"U_now":U_now,"Beff_now":round(float(Beff_now),2),
           "U_beff64":round(float(1-(1-p)**64),4),
           "note":"抗坍缩使 Beff->64，并集上升，墙钟更慢；故 (a) 不能救效率主张"},
          open("results/decision_nocollapse.json","w"), indent=1)
print("\nwrote results/decision_nocollapse.json")
