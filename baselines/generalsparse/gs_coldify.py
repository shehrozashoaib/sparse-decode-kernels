"""Re-time one GeneralSparse generated program (data_source/<id>/kernel_file.cu) with the cold-L2 protocol.

The generator's program times 10000 back-to-back launches with gettimeofday (warm L2: the format of a 4096x4096 matrix is
< 20 MB, the 4090 has 72 MB of L2). This script edits only the GENERATED main (not the kernel, not the repo): the warm loop is
replaced by 5 warm-ups + N timed launches, each preceded by a 256 MB read-flush and bracketed by CUDA events; the SM clock is
sampled mid-loop; the result y is checked against a reference computed from the .mtx STRUCTURE: the generator reads only
the sparsity pattern and stores 1.0 for every nonzero (fill_one_half in the generated main; the text GLOBAL_META_nz_vals_*
files), so the product is decided by x alone. The generated main sets x = all ones, which makes y[m][n] = nnz(row m); that
overflows fp16 accumulation above 2048 (adding 1.0 to 2048 in half rounds back to 2048) and rows with > 2048 nonzeros
then fail for a reason that has nothing to do with the kernel. This script therefore sets x[k][n] = +1 for even k and -1 for
odd k (edited in the generated main, not in the kernel), so y[m][n] = (#nnz in even columns) - (#nnz in odd columns) of
row m: a small integer, exact in fp16. The timing is unaffected by the values of x. Writes <dir>/cold_result:
"median_us p10_us p90_us sm_mhz max_rel_err" and prints a summary line. y is zeroed before every launch: about two thirds
of the generated candidates accumulate into y with atomicAdd and never clear it, so repeated launches would give
(launches x correct) and fail any check (that was the "max_rel_err 35 = 35 launches" failure of 2026-11-27). For those
candidates the memset is inside the timed region, as it is for our own split-K kernels; for direct-write candidates it is
outside. sm_mhz is sampled with nvidia-smi between two
launches, when the GPU is briefly idle, so a low reading does not mean the kernel ran at a low clock (p10/p90 do).

usage: gs_coldify.py <data_source_dir> <matrix.mtx> [--iters 50] [--stage write|compile|run|all]
  write   : write kernel_file_cold.cu (no GPU, no compiler)
  compile : write + nvcc -> a.out.cold (no GPU)
  run     : run a.out.cold under gpu_run.sh (needs compile first)
  all     : write + compile + run (default)
"""
import os
import re
import subprocess
import sys

d = os.path.abspath(sys.argv[1])
mtx = os.path.abspath(sys.argv[2])
iters = 50
stage = "all"
for i, a in enumerate(sys.argv[3:]):
    if a == "--iters":
        iters = int(sys.argv[4 + i])
    if a == "--stage":
        stage = sys.argv[4 + i]
    if a == "--no-run":
        stage = "write"
assert stage in ("write", "compile", "run", "all")
GPU = "/home/shehroz/sparse_llm/research/gpu_run.sh"
src = open(os.path.join(d, "kernel_file.cu")).read()

helpers = r'''
#include <algorithm>
#include <sys/time.h>
#include <cuda_fp16.h>
__global__ void cold_flush_kernel(const uint4* __restrict__ p, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0xdeadbeefu) *out = acc;
}
static unsigned cold_sm_mhz() {
    FILE* p = popen("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits", "r");
    unsigned v = 0; if (p) { if (fscanf(p, "%u", &v) != 1) v = 0; pclose(p); } return v;
}
// reference: y[m][n] = sum over nonzeros of row m of (+1 for even column, -1 for odd): values are 1.0, x is +-1 by column
static double cold_check(const char* mtx_path, const half* y, int M, int N) {
    FILE* f = fopen(mtx_path, "r"); if (!f) return -1;
    char line[256]; int rows = 0, cols = 0; long nnz = 0;
    while (fgets(line, sizeof line, f)) { if (line[0] == '%') continue; sscanf(line, "%d %d %ld", &rows, &cols, &nnz); break; }
    std::vector<double> ref(rows, 0.0);
    int r, c; double v;
    while (fscanf(f, "%d %d %lf", &r, &c, &v) == 3) ref[r - 1] += ((c - 1) % 2 == 0) ? 1.0 : -1.0;
    fclose(f);
    double maxe = 0, maxr = 0; int shown = 0;
    for (int m = 0; m < rows && m < M; ++m) {
        maxr = std::max(maxr, fabs(ref[m]));
        for (int n = 0; n < N; ++n) {
            double e = fabs((double)__half2float(y[(size_t)m * N + n]) - ref[m]);
            if (e > 1e-3 * std::max(fabs(ref[m]), 1.0) && shown < 4) { printf("mismatch m=%d n=%d y=%g ref=%g\n", m, n, __half2float(y[(size_t)m * N + n]), ref[m]); ++shown; }
            maxe = std::max(maxe, e);
        }
    }
    return maxe / std::max(maxr, 1e-30);
}
'''
assert '#include "kernel_lib.hpp"' in src
src = src.replace('#include "kernel_lib.hpp"', '#include "kernel_lib.hpp"' + helpers, 1)

m = re.search(r"struct timeval start,end;\n(.*?)gettimeofday\(&end, NULL\);\n", src, re.S)
assert m, "timing block not found"
block = m.group(1)
launch = re.search(r"^(kernel_\w+<<<.*?>>>\(.*?\);)\s*$", block, re.M | re.S)
assert launch, "kernel launch not found"
launch_line = launch.group(1)
Mdim = re.search(r"cudaMalloc\(&d_y_arr, sizeof\(half\) \* (\d+) \* (\d+)\);", src)
assert Mdim
M_rows, N_cols = int(Mdim.group(1)), int(Mdim.group(2))
# kernels that accumulate into y with atomics need y zeroed before every launch; in deployment that memset is part of the
# kernel's cost (our split-K kernels include theirs in the measured time), so it goes inside the timed region for them.
# Kernels that write y directly are timed without it (the zeroing then happens before the events).
atomic_y = "atomicAdd(&y_arr" in src or "atomicAdd(y_arr" in src
memset_stmt = f"cudaMemsetAsync(d_y_arr, 0, sizeof(half) * {M_rows} * {N_cols});"
memset_before = "" if atomic_y else memset_stmt
memset_timed = memset_stmt if atomic_y else ""
cold = f'''struct timeval start,end;
cudaDeviceSynchronize();
gettimeofday(&start, NULL);
{{
    const size_t flush_bytes = 256ull << 20; uint4* flush_buf; unsigned* flush_sink;
    cudaMalloc(&flush_buf, flush_bytes); cudaMemset(flush_buf, 1, flush_bytes); cudaMalloc(&flush_sink, 4);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::vector<double> us; unsigned mhz = 0;
    for (int it = 0; it < 5 + {iters}; ++it) {{
        cold_flush_kernel<<<1024, 256>>>(flush_buf, flush_bytes / 16, flush_sink);
        {memset_before}
        cudaEventRecord(e0);
        {memset_timed}
        {launch_line}
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        if (it >= 5) us.push_back(ms * 1000.0);
        if (it == 5 + {iters} / 2) mhz = cold_sm_mhz();
    }}
    if (cudaGetLastError() != cudaSuccess) {{ printf("cold run: CUDA error\\n"); exit(1); }}
    std::sort(us.begin(), us.end());
    cudaMemcpy(y_arr, d_y_arr, sizeof(half) * {M_rows} * {N_cols}, cudaMemcpyDeviceToHost);
    double err = cold_check(argv[1], y_arr, {M_rows}, {N_cols});
    printf("COLD median_us=%.2f p10_us=%.2f p90_us=%.2f sm_mhz=%u max_rel_err=%.2e atomic_y={1 if atomic_y else 0}\\n", us[us.size()/2], us[us.size()/10], us[us.size()*9/10], mhz, err);
    FILE* cf = fopen("{d}/cold_result", "w");
    fprintf(cf, "%.3f %.3f %.3f %u %.3e\\n", us[us.size()/2], us[us.size()/10], us[us.size()*9/10], mhz, err); fclose(cf);
}}
cudaDeviceSynchronize();
gettimeofday(&end, NULL);
'''
src = src[:m.start()] + cold + src[m.end():]
xinit = re.findall(r"^x_arr\[i\] = 1;\s*$", src, re.M)
assert len(xinit) == 1, "x init not found"
src = re.sub(r"^x_arr\[i\] = 1;\s*$", f"x_arr[i] = ((i / {N_cols}) % 2 == 0) ? __float2half(1.0f) : __float2half(-1.0f);", src, count=1, flags=re.M)
open(os.path.join(d, "kernel_file_cold.cu"), "w").write(src)

# format bytes from the device allocations (everything except the dense x / y arrays)
sizes = {"half": 2, "unsigned short": 2, "unsigned int": 4, "int": 4, "unsigned char": 1, "float": 4, "bool": 1,
         "unsigned long": 8, "unsigned long long": 8, "short": 2, "char": 1, "double": 8, "long": 8}
fmt_bytes = 0
for t, n in re.findall(r"cudaMalloc\(&d_(?!y_arr|x_arr)\w+, sizeof\(([\w ]+)\) \* (\d+)\);", src):
    fmt_bytes += sizes[t.strip()] * int(n)
print(f"format_bytes={fmt_bytes}")
if stage in ("compile", "all"):
    cc = subprocess.run("nvcc kernel_file_cold.cu -arch=sm_89 -Xptxas -O3 -Xcompiler -O3 -std=c++11 -ccbin /usr/bin/g++ -Xcompiler -B/usr/bin -o a.out.cold",
                        shell=True, cwd=d, capture_output=True, text=True)
    if cc.returncode != 0:
        print(cc.stderr[-2000:]); sys.exit(1)
if stage in ("run", "all"):
    if not os.path.exists(os.path.join(d, "a.out.cold")):
        print("a.out.cold missing (run --stage compile first)"); sys.exit(1)
    r = subprocess.run([GPU, "./a.out.cold", mtx], cwd=d, capture_output=True, text=True)
    print("\n".join(l for l in r.stdout.splitlines() if l.startswith("COLD") or l.startswith("mismatch") or "error" in l.lower()))
    if r.returncode != 0:
        print(r.stdout[-1000:], r.stderr[-1000:]); sys.exit(1)
