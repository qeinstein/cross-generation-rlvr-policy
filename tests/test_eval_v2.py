"""eval_v2 end to end with a fake engine whose accuracy depends on the prompt and temperature."""

import gzip
import json
import random
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("numpy")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "scripts")]

import analyze_v2 as az  # noqa: E402
import eval_v2 as ev  # noqa: E402

ITEMS = {s: [{"id": f"{s}{i}", "problem": f"{s} problem {i}", "gold": "7", "level": 1} for i in range(150)]
         for s in ("dev", "confirm")}


class SamplingParams:
    def __init__(self, **k):
        self.__dict__.update(k)


def install(monkeypatch, tmp_path, accuracy):
    calls = []

    class LLM:
        def __init__(self, **k):
            calls.append("start")

        def get_tokenizer(self):
            return types.SimpleNamespace(decode=lambda ids, **k: "")

        def generate(self, prompts, params, lora_request=None):
            calls.append(len(prompts))
            outs = []
            for i, (p, sp) in enumerate(zip(prompts, params)):
                rng = random.Random(f"{p}{i}{sp.temperature}")
                style = "simplerl" if "<|im_start|>" in p else "abel"
                arm = lora_request[i].name if lora_request and lora_request[i] else "base"
                acc = accuracy(arm, style, sp.temperature)
                outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(
                    text=f"\\boxed{{{7 if rng.random() < acc else 8}}}", token_ids=[1, 2], finish_reason="stop",
                    stop_reason=None) for _ in range(sp.n)]))
            return outs

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=SamplingParams))
    monkeypatch.setitem(sys.modules, "vllm.lora", types.ModuleType("vllm.lora"))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", types.SimpleNamespace(
        LoRARequest=lambda name, i, path: types.SimpleNamespace(name=name)))
    ml = pytest.importorskip("src.eval_harness.model_loader")
    monkeypatch.setattr(ml, "export_adapters_as_peft_dir", lambda specs, d, rename=None: (str(d), 1))
    monkeypatch.setattr(ev, "load_suite", lambda s: ITEMS[s])
    monkeypatch.setattr(ev.audit, "OUT_DIR", tmp_path)
    return calls


def run(monkeypatch, mod, *argv):
    monkeypatch.setattr(sys, "argv", ["x", *map(str, argv)])
    mod.main()


def test_dev_then_confirm_then_compare(tmp_path, monkeypatch, capsys):
    def accuracy(arm, style, temp):
        if arm == "base":
            return 0.3 + (0.2 if (style, temp) == ("abel", 0.5) else 0)
        return {"port": 0.6, "ref": 0.8}[arm.split("_")[0]] + (0.1 if (style, temp) == ("simplerl", 1.0) else 0)

    calls = install(monkeypatch, tmp_path, accuracy)
    arms = ["base"]
    for a in ("port", "ref"):
        for s in (42, 123, 456):
            (tmp_path / f"{a}_s{s}.pt").write_text(f"{a}{s}")
            arms.append(f"{a}_s{s}={tmp_path}/{a}_s{s}.pt")
    argv = ["--model", "q25_1.5b", "--suite", "dev", "--then", "confirm", "--settings",
            "simplerl:0.5", "simplerl:1.0", "abel:0.5", "--arms", *arms]
    run(monkeypatch, ev, *argv)
    assert calls == ["start", 7 * 3 * 150, 7 * 150]
    names = {p.name for p in (tmp_path / "generations").glob("*__confirm__*")}
    assert names == {"q25_1.5b__confirm__abel__T0.5__s42__n8.json.gz"} | {
        f"q25_1.5b+{a}_s{s}__confirm__simplerl__T1.0__s42__n8.json.gz" for a in ("port", "ref") for s in (42, 123, 456)}
    with gzip.open(tmp_path / "generations/q25_1.5b+port_s42__confirm__simplerl__T1.0__s42__n8.json.gz", "rt") as f:
        d = json.load(f)
    assert len(d["rows"]) == 150 and len(d["rows"][0]["samples"]) == 8 and d["adapter_sha"] and d["prompt"] == "simplerl"
    assert "confirm problem 0" in d["example_prompt"]
    run(monkeypatch, ev, *argv)  # everything exists
    assert calls == ["start", 7 * 3 * 150, 7 * 150]

    run(monkeypatch, az, "compare", "--name", "t", "--reference", "ref", "--draws", "500", "--arms", "base=q25_1.5b",
        "port=q25_1.5b+port_s*", "ref=q25_1.5b+ref_s*")
    r = json.loads((tmp_path / "compare_t_confirm.json").read_text())["arms"]
    assert (r["base"]["prompt"], r["base"]["temperature"]) == ("abel", 0.5)
    assert abs(r["base"]["accuracy"] - 50) < 5 and abs(r["port"]["accuracy"] - 70) < 4 and len(r["port"]["per_seed"]) == 3
    assert 0.35 < r["port"]["share_of_reference_gain"] < 0.65 and r["port"]["minus_first_ci95"][0] > 0

    (tmp_path / "port_s42.pt").write_text("rebuilt")
    with pytest.raises(SystemExit, match="other settings"):
        run(monkeypatch, ev, *argv)


def test_simple_prompt_answers_need_no_box():
    assert az.grade("so the answer is 7.", "7", "abel") and az.grade("we get 3 + 4 = 7", "7", "abel")
    assert not az.grade("the answer is 8", "7", "abel") and not az.grade("the answer is 7", "7", "simplerl")
    assert az.grade("first 7 then \\boxed{7}, not 8", "7", "abel")
    half = "\\frac{1}{2}"
    for text, gold in ((f"The answer is: ${half}$.", half), ("The answer is $5$, so done", "5"),
                       ("The answer is \\(5\\).", "5"), (f"The answer is ${half}$ because x.", half),
                       ("The answer is:\n$$\n5\n$$", "5"), ("The answer is 5. The answer is correct.", "5"),
                       ("The answer is 1,250 dollars.", "1250"), ("so the answer is $x = 3$. Check: 3 + 4 = 7", "3"),
                       ("The answer is -2.5.", "-2.5"), ("The answer is (3, 4).", "(3,4)"),
                       ("The answer is 2\\sqrt{3}.", "2\\sqrt{3}"), (f"The answer is {half}.", half),
                       ("The answer is 3x+2", "3x+2"), ("The answer is .5", "0.5"), ("the answer is 5 apples.", "5"),
                       ("the answer is equal to 12, as shown", "12"), ("The answer is x = 3 because of that.", "3"), ("the answer is 3/4.", "3/4")):
        assert az.grade(text, gold, "abel"), text
    assert not az.grade("The answer is $5$, not 7", "7", "abel")


def test_knowledge_takes_the_most_likely_letter(tmp_path, monkeypatch, capsys):
    from src.eval_harness import benchmarks as bm

    def item(i, gold):
        return {"id": f"q{i}", "prompt": f"q{i}", "gold_idx": gold, "choice_letters": ["A", "B", "C", "D"]}

    monkeypatch.setattr(bm, "load_benchmark", lambda b: types.SimpleNamespace(items=[item(i, i % 4) for i in range(40)]))
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=SamplingParams))
    monkeypatch.setattr(ev.audit, "OUT_DIR", tmp_path)

    def tok(text, lp):
        return types.SimpleNamespace(decoded_token=text, logprob=lp)

    class LLM:
        def generate(self, prompts, sp, lora_request=None):
            for p in prompts:
                gold = "ABCD"[int(p[1:]) % 4]
                # " X" with the best letter score; "The" is likelier but not a choice; adapters get half wrong
                best = "D" if lora_request and int(p[1:]) < 20 else gold
                yield types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[{
                    0: tok("The", -0.1), 1: tok("A", -3.0), 2: tok(" " + best, -1.0)}])])

    arms = {"base": None}
    for s in (42, 123, 456):
        (tmp_path / f"port_s{s}.pt").write_text(str(s))
        arms[f"port_s{s}"] = str(tmp_path / f"port_s{s}.pt")
    ev.knowledge(LLM(), {a: a for a in arms if a != "base"}, arms, "student_1.7b")
    run(monkeypatch, az, "knowledge", "--name", "t", "--student", "student_1.7b", "--arms", "port")
    r = json.loads((tmp_path / "knowledge_t.json").read_text())["arc_challenge"]
    assert r["base"] == 100.0 and r["port"]["change"] == -37.5 and r["port"]["ci95"][1] < 0


def test_llama_can_stop_under_the_chat_prompt():
    assert ev.audit.stop_rules("simplerl", "llama_8b") == ev.audit.stop_rules("simplerl", "rl_llama_8b") == {
        "stop": ["<|im_end|>"], "stop_token_ids": [128009, 128001]}
    assert ev.audit.stop_rules("simplerl", "student_1.7b") == {"stop_token_ids": [151645, 151643]}


def test_adapter_names_can_be_nested_deeper(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file

    from src.eval_harness.model_loader import AdapterSpec, export_adapters_as_peft_dir

    torch.save({"model.layers.0.mlp.up_proj": {"lora_A": torch.ones(1, 4), "lora_B": torch.ones(3, 1)}}, tmp_path / "a.pt")
    for names, want in ((None, "model.layers.0"), (("model.layers.", "model.language_model.layers."), "model.language_model.layers.0")):
        d, _ = export_adapters_as_peft_dir([AdapterSpec(path=str(tmp_path / "a.pt"))], tmp_path / want, rename=names)
        keys = set(load_file(Path(d) / "adapter_model.safetensors"))
        assert keys == {f"base_model.model.{want}.mlp.up_proj.lora_{x}.weight" for x in "AB"}
