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
del a, b, first
torch.cuda.empty_cache()
base = torch.arange(2**27, device="cuda")  # 1 GB; every block gets its own numbers
blocks = [base + i * 2**27 for i in range(int(torch.cuda.mem_get_info()[0] * 0.93) // 2**30 - 3)]
time.sleep(5)
assert not any(bool((c != base + i * 2**27).any()) for i, c in enumerate(blocks)), "bad memory"
print(len(blocks), "GB written and read back")
assert speed > 80 and free > 60 * 2**30, "too slow or too small"
P
# without FlashInfer's kernels vLLM would only log a warning and sample at half speed. queue.sh turns that into an error
python - <<'P'
import torch
from vllm.v1.sample.ops.topk_topp_sampler import flashinfer_sample, flashinfer_sampler_supported
assert flashinfer_sampler_supported()
logits = torch.zeros(512, 151936, device="cuda"); logits[:, 7] = 30.0
got = flashinfer_sample(logits, None, torch.full((512,), 0.95, device="cuda"))  # runs the kernel, so a missing one shows here
assert bool((got == 7).all()), "the fast sampler gives wrong tokens"
print("fast sampler works")
P
