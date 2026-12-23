# stops the queue early on a bad card: wrong size, slow, or wrong sums
nvidia-smi --query-gpu=name,memory.total,ecc.mode.current,driver_version --format=csv
python - <<'P'
import time, torch
free, total = torch.cuda.mem_get_info()
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
a @ a; torch.cuda.synchronize(); t = time.time()
first = a @ a
for _ in range(200):
    b = a @ a
torch.cuda.synchronize(); speed = 201 * 2 * 8192**3 / (time.time() - t) / 1e12
print(f"{total / 2**30:.0f} GB, {free / 2**30:.0f} free, bf16 {speed:.0f} TFLOPS")
assert torch.equal(first, b), "the same product gave two answers"
x = torch.arange(int(free * 0.9) // 8, device="cuda"); time.sleep(5)
assert all(bool((c == torch.arange(i * 2**27, i * 2**27 + len(c), device="cuda")).all()) for i, c in enumerate(x.split(2**27))), "bad memory"
assert speed > 80 and free > 60 * 2**30, "too slow or too small"
P
# without FlashInfer's kernels vLLM would only log a warning and sample at half speed. queue.sh turns that into an error
python -c "from vllm.v1.sample.ops.topk_topp_sampler import flashinfer_sampler_supported as ok; assert ok(); import flashinfer; print('fast sampler', flashinfer.__version__)"
