import io, hashlib, subprocess, sys
py = r"python"
out = subprocess.run([py, "gen_results.py"], capture_output=True, cwd=r".")
txt = out.stdout.decode("utf-8")
if txt.endswith("[dry-run] 加 --write 才写入\n"):
    txt = txt[: -len("[dry-run] 加 --write 才写入\n")]
txt = txt.rstrip("\n")
disk = io.open(r".\BRAINALG_RESULTS.md", encoding="utf-8").read().rstrip("\n")
print("stdout bytes:", len(txt.encode("utf-8")), "| disk bytes:", len(disk.encode("utf-8")))
print("equal:", txt == disk)
print("sha stdout:", hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16])
print("sha disk  :", hashlib.sha256(disk.encode("utf-8")).hexdigest()[:16])
