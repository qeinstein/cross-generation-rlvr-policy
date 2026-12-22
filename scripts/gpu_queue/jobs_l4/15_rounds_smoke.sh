# does the engine give every answer back to the right question, round and adapter when rounds share one queue?
cat > /content/smoke15.py <<'P'
import sys; sys.path[:0] = [".", "scripts"]
import tempfile
from pathlib import Path
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from src.eval_harness.drafting import generate_rounds
from src.eval_harness.model_loader import AdapterSpec, export_adapters_as_peft_dir
if __name__ == "__main__":
    loras, rank, tmp = [None], 1, Path(tempfile.mkdtemp())
    for n in ("port_m2048_c1000", "sft_lr1e-3", "dpo_lr1e-3"):
        d, r = export_adapters_as_peft_dir([AdapterSpec(path=f"results/adapters_v2/7b_1.7b/{n}_s42.pt")], tmp / n)
        loras.append(LoRARequest(n, len(loras), d)); rank = max(rank, r)
    llm = LLM(model="Qwen/Qwen3-1.7B-Base", dtype="bfloat16", max_model_len=2048, max_num_seqs=64, enable_lora=True, max_loras=4, max_lora_rank=max(8, rank))
    num = lambda k, i: str(7919 * (i + 13) + 1000003 * k)  # another number in every round
    ask = lambda k, i: f"Copy the number exactly.\nNumber: 48213\nCopy: 48213\nNumber: {num(k, i)}\nCopy:"
    long = lambda k, i: k == 0 and i % 7 == 0  # the first round holds the longest answers, so it cannot finish first
    lp = dict(temperature=0.01, top_p=0.95, logprobs=1)  # not 0: these must take the sampled path
    rounds = [([ask(k, i) for i in range(60)], [SamplingParams(n=2 + k, max_tokens=212 if long(k, i) else 8, ignore_eos=long(k, i), **lp) for i in range(60)],
               [loras[(i + k) % 4] for i in range(60)]) for k in range(3)]
    order, good, total, one = [], 0, 0, {}
    for k, outs in generate_rounds(llm, rounds):
        order.append(k); assert len(outs) == 60 and all(len(o.outputs) == 2 + k for o in outs)
        for i, o in enumerate(outs):
            for x in o.outputs:
                total += 1; good += x.text.strip().startswith(num(k, i)); assert not long(k, i) or len(x.token_ids) == 212
    print("rounds finished in order", order, "answers in the right place", good, "/", total)
    assert sorted(order) == [0, 1, 2] and good > 0.97 * total
    # the adapter's weights, not just its name: first-token log-probs in the shared queue match those of each adapter alone
    text = ["The capital of France is", "Let $x$ be a real number. We", "To solve this problem, we need", "def main():"] * 6
    sp = [SamplingParams(n=1, max_tokens=1, temperature=1.0, top_p=0.95, logprobs=20)] * 24
    top = lambda o: {t: v.logprob for t, v in o.outputs[0].logprobs[0].items()}
    gap = lambda a, b: max(abs(a[t] - b[t]) for t in sorted(a, key=a.get)[-5:] if t in b)
    alone = [[top(o) for o in llm.generate(text[:4], sp[:4], lora_request=[l] * 4)] for l in loras]
    which = [(i * 5 + i // 4) % 4 for i in range(24)]
    (_, outs), = generate_rounds(llm, [(text, sp, [loras[w] for w in which])])
    right = [gap(alone[w][i % 4], top(o)) for i, (w, o) in enumerate(zip(which, outs))]
    wrong = [min(max(gap(alone[v][q], top(outs[i])) for i, w in enumerate(which) for q in [i % 4] if w == u) for v in range(4) if v != u) for u in range(4)]
    print("largest log-prob gap to the right adapter", round(max(right), 4), "smallest to a wrong one", [round(x, 4) for x in wrong])
    assert max(right) < min(wrong), "adapters may be swapped"
    print("ROUNDS OK")
P
python /content/smoke15.py
