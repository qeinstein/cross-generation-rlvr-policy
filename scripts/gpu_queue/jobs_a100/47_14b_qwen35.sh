# first make sure vLLM really applies an adapter to this architecture, before paying for the build
python - <<'P'
import sys, torch
sys.path[:0] = [".", "scripts"]
from src.compiler.offline_compiler import load_text_causal_lm
from src.compiler.rank_adapter import attach_rank_adapters
m = load_text_causal_lm("Qwen/Qwen3.5-9B-Base", device="cpu", dtype=torch.bfloat16, attn_implementation="sdpa")
torch.manual_seed(0)
ads = attach_rank_adapters(m, rank=1)
torch.save({n: {"lora_A": a.lora_A.detach().clone(), "lora_B": 0.002 * torch.randn_like(a.lora_B)} for n, a in ads.items()}, "/content/dummy35.pt")
print(len(ads), "layers", next(iter(ads)))
P
[ -e /content/dummy35.ok ] || { python scripts/eval_v2.py --model qwen35_9b --suite dev --settings simplerl:0 --arms dummy=/content/dummy35.pt --check --max-tokens 64 --n 1; touch /content/dummy35.ok; rm -f results/step1_teacher_eval/generations/qwen35_9b+dummy__*; }
python scripts/eval_v2.py --parts 4 --model qwen35_9b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 harness:0 harness:0.3 harness:0.5 harness:0.7 harness:1.0 --arms base --then confirm --knowledge
python scripts/compile_v2.py rollouts --pair 14b_qwen35 --source student --seeds 42 123 456
echo "--pair 14b_qwen35 --arm port --like 7b_1.7b/port --seeds 42 123 456 --cache-batch 2 --pass-tokens 0" > /content/fits47.txt
python -u scripts/compile_v2.py fit-many /content/fits47.txt
A=""; for s in 42 123 456; do A="$A port_s$s=results/adapters_v2/14b_qwen35/port_s$s.pt"; done
python scripts/eval_v2.py --parts 4 --model qwen35_9b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --check --then confirm --knowledge
python scripts/analyze_v2.py compare --name 14b_qwen35 --arms base=qwen35_9b "port=qwen35_9b+port_s*"
