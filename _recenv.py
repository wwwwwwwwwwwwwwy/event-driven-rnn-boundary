import io, json, subprocess, datetime
def ps(cmd):
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return "err: %s" % e
info = {
    "at": datetime.datetime.now().isoformat(timespec="seconds"),
    "cpu": ps("(Get-CimInstance Win32_Processor).Name"),
    "clock_mhz": ps("(Get-CimInstance Win32_Processor).CurrentClockSpeed"),
    "max_clock_mhz": ps("(Get-CimInstance Win32_Processor).MaxClockSpeed"),
    "power_scheme": ps("(powercfg /getactivescheme)"),
    "blender": ps("(Get-Process blender -ErrorAction SilentlyContinue | Select-Object -First 1).Id"),
    "note": "Blender 自 00:53 起满载运行，会拖慢所有计时；dense 前向从 7.8 ms 涨到 11.9~16.9 ms",
}
for p in ("results/env_state.json",):
    io.open(p, "w", encoding="utf-8").write(json.dumps(info, indent=1, ensure_ascii=False))
print(json.dumps(info, indent=1, ensure_ascii=False))
