import io
p="calib.py"; s=io.open(p,encoding="utf-8").read()
s = s.replace("""            "active_frac": round(getattr(model, "last_frac", 1.0), 4),""",
"""            "union_frac": round(getattr(model, "last_frac", 1.0), 4),
            "pair_rate": round(getattr(model, "last_pair", 1.0), 5),""")
s = s.replace("""        print("  f_target=%-6g 并集活跃 %.1f%%  acc %.3f  %.2f ms/step  %s"
              % (f, 100 * r["active_frac"], r["acc"], r["ms_per_step"], r["acc_curve"]),""",
"""        print("  f_target=%-6g 每对放电 %.2f%%  并集 %.1f%%  acc %.3f  %.2f ms/step  %s"
              % (f, 100 * r["pair_rate"], 100 * r["union_frac"], r["acc"],
                 r["ms_per_step"], r["acc_curve"]),""")
io.open(p,"w",encoding="utf-8").write(s)
print("calib reporting fixed")
