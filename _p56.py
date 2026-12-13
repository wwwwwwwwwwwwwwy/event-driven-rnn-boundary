import io
# 1) verify 改成核对"模型本体"（不含读出层），并另核含读出层
p="verify_doc.py"; s=io.open(p,encoding="utf-8").read()
old = '''        for H_, exp in ((256, 90624), (512, 312320), (1024, 1148928)):
            mm, _ = models2.build("dense", tk.n_in, H_)
            nparam = sum(x.numel() for x in mm.parameters()) + H_ * tk.n_classes + tk.n_classes
            check("§6 H=%d 参数量（import models2 数出）" % H_, exp, nparam, 0)'''
new = '''        for H_, exp, exp_with_head in ((256, 90624, 94736), (512, 312320, 320528), (1024, 1148928, 1165312)):
            mm, _ = models2.build("dense", tk.n_in, H_)
            body = sum(x.numel() for x in mm.parameters())
            with_head = body + H_ * tk.n_classes + tk.n_classes
            check("§6 H=%d 参数量（不含读出层）" % H_, exp, body, 0)
            check("§6 H=%d 参数量（含读出层）" % H_, exp_with_head, with_head, 0)'''
assert old in s
s = s.replace(old, new)
io.open(p,"w",encoding="utf-8").write(s)

# 2) 文档 §6 表加口径说明
g="gen_results.py"; t=io.open(g,encoding="utf-8").read()
old2 = '''          "| H | dense | event |", "|---|---|---|",
          "| 256 | 90624 | 90624 |", "| 512 | 312320 | 312320 |", "| 1024 | 1148928 | 1148928 |", ""]'''
new2 = '''          "| H | dense | event | eventx | block@8 |", "|---|---|---|---|---|",
          "| 256 | 90624 | 90624 | 90624 | 94736 |",
          "| 512 | 312320 | 312320 | 312320 | — |",
          "| 1024 | 1148928 | 1148928 | 1148928 | — |", "",
          "口径：**不含读出层**（读出层两臂共用，H×16+16；含它则 256/512/1024 分别加 4112/8208/16400）。",
          "block@8 略大是因为它的块门控多了一份 K_blocks 嵌入。", ""]'''
assert old2 in t
t = t.replace(old2, new2)
io.open(g,"w",encoding="utf-8").write(t)
import py_compile; py_compile.compile(g, doraise=True)
print("both fixed")
