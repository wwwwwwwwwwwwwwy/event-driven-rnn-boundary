import io, json
d = json.load(io.open("results/verify3.json", encoding="utf-8"))
print("verdict:", d["verdict"], " n_items:", d["meta"]["n_items"], " n_fail:", d["meta"]["n_fail"])
print("\n=== 不一致项清单 ===")
n=0
for sec, items in d.get("sections", {}).items():
    for it in items:
        if not it.get("consistent", True):
            n+=1
            print("%2d. [%s] %s" % (n, sec, it.get("item")))
            print("    文档: %s" % it.get("doc_value"))
            print("    实算: %s" % it.get("computed"))
            if it.get("note"): print("    说明: %s" % it["note"][:160])
print("\n共 %d 项" % n)
print("\n=== skipped ===")
for s in d.get("skipped", []): print(" -", s)
