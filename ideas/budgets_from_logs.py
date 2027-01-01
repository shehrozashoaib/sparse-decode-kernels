"""Decode budgets (ideas/budgets.py, unmodified) with constants parsed from a microbench log directory.
usage: python ideas/budgets_from_logs.py microbench/logs_X "GPU name" > ideas/BUDGETS_X.md"""
import os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import budgets as b
d, gpu = sys.argv[1:3]
rd = lambda n: open(os.path.join(d, n + ".txt")).read()
cp, iss, lat = rd("cpasync"), rd("issue"), rd("loaded_latency")
b.SMS = int(re.search(r"(\d+) SMs", cp).group(1))
b.BW = max(float(x) for x in re.findall(r"([\d.]+) GB/s", cp)) * 1e9
b.GHZ = max(float(x) for x in re.findall(r"\(([\d.]+) GHz", cp))
hmma = float(re.search(r"hmma_f32_ind.*16w:\s*([\d.]+)", iss).group(1))
ns = float(re.search(r"none \(unloaded\)\s+0\s+[\d.]+\s+[\d.]+\s+(\d+)", lat).group(1))
b.BW_PRACT = b.BW * 900 / 957
b.LAT_CYC = round(ns * b.GHZ); b.LAT_LOADED = 2 * b.LAT_CYC
b.B_PER_CYC_SM = b.BW / b.SMS / (b.GHZ * 1e9); b.HMMA_PER_CYC_SM = 4 / hmma
print(f"# Decode budgets for {gpu}, from {d}\n\nGenerated {time.strftime('%F %T')}, before the kernel sweep on this GPU. {b.SMS} SMs, {b.GHZ:.2f} GHz, "
      f"{b.BW/1e9:.0f} GB/s (cp.async peak), HMMA f32-acc {hmma:.1f} cycles, unloaded latency {ns:.0f} ns.\n"
      f"Not measured: the practical bandwidth ({b.BW_PRACT/1e9:.0f} GB/s) assumes the 4090's 900/957 ratio.\n"
      "The '@957', '@900' and '488 / 976 cyc' labels below are budgets.py's fixed 4090 text; the values use the constants above.\n")
b.main()
