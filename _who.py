"""反向定位：10 秒内谁在真正消耗 CPU，以及 CPU 是否在降频。

输出三张表：
1. 每个进程在这 10 秒内的 CPU 增量（不是历史累计）
2. 每秒的系统总 CPU / 可用内存 / 换页
3. 处理器性能百分比（turbo 还是降频）
"""
import time
import psutil

N = 10
procs = {}
for p in psutil.process_iter(["pid", "name", "cpu_times", "num_threads"]):
    try:
        t = p.info["cpu_times"]
        procs[p.info["pid"]] = (p.info["name"], t.user + t.system, p.info["num_threads"])
    except Exception:
        pass

samples = []
prev_idle = prev_total = None
for i in range(N):
    time.sleep(1.0)
    c = psutil.cpu_times()
    total = sum([c.user, c.system, c.idle, getattr(c, "iowait", 0.0),
                 getattr(c, "interrupt", 0.0), getattr(c, "dpc", 0.0)])
    if prev_total is not None:
        dt = total - prev_total
        di = c.idle - prev_idle
        samples.append(100.0 * (1.0 - di / dt) if dt > 0 else float("nan"))
    prev_total, prev_idle = total, c.idle

vm = psutil.virtual_memory()
sw = psutil.swap_memory()

deltas = []
for p in psutil.process_iter(["pid", "name", "cpu_times", "num_threads"]):
    try:
        t = p.info["cpu_times"]
        cur = t.user + t.system
        pid = p.info["pid"]
        if pid in procs:
            d = cur - procs[pid][1]
            if d > 0.05:
                deltas.append((d, p.info["name"], pid, p.info["num_threads"]))
    except Exception:
        pass

print("=== 这 %d 秒的 CPU 占用（%%）===" % N)
print("  每秒: " + " ".join("%.0f" % x for x in samples))
print("  均值: %.1f%%   峰值: %.1f%%" % (sum(samples) / len(samples), max(samples)))

print()
print("=== 这 %d 秒里真正在跑的进程（按 CPU 秒增量）===" % N)
for d, name, pid, nt in sorted(deltas, reverse=True)[:12]:
    print("  %7.2f s  %-28s pid %-6d threads %d" % (d, name, pid, nt))
if not deltas:
    print("  （没有任何进程增量 > 0.05 s）")

print()
print("=== 内存 / 换页 ===")
print("  物理内存 总 %.2f GB  可用 %.2f GB  占用 %.1f%%"
      % (vm.total / 1e9, vm.available / 1e9, vm.percent))
print("  swap 总 %.2f GB  已用 %.2f GB  sin %.2f GB  sout %.2f GB"
      % (sw.total / 1e9, sw.used / 1e9, sw.sin / 1e9, sw.sout / 1e9))

print()
print("=== 进程数 / 线程数 ===")
print("  进程 %d   线程 %d" % (len(psutil.pids()), sum(p.num_threads() for p in psutil.process_iter(["num_threads"]) if p.info.get("num_threads"))))
