"""A finished adapter as a folder that anyone can add to the same base model with the usual tools (PEFT, vLLM, transformers).

  python scripts/share_adapter.py ADAPTER.pt BASE_MODEL OUT [--about TEXT.md]

The weights are the same numbers in half precision (about 5 MB for an 8B model). It fits only the base model it was made for."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HOW = '''```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("{base}")
model = AutoModelForCausalLM.from_pretrained("{base}", dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(model, "THIS_FOLDER")

prompt = "Question:\\n" + problem + "\\nAnswer:\\nLet's think step by step.\\n"
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=2048, do_sample=False)
```
'''


def share(pt: Path, base: str, out: Path, about: str = "") -> Path:
    from src.eval_harness.model_loader import AdapterSpec, export_adapters_as_peft_dir

    folder, rank = export_adapters_as_peft_dir([AdapterSpec(path=str(pt))], out); cfg = out / "adapter_config.json"
    cfg.write_text(json.dumps(json.loads(cfg.read_text()) | {"base_model_name_or_path": base, "inference_mode": True}, indent=2) + "\n")
    size = sum(f.stat().st_size for f in out.glob("adapter_model.*")) / 1e6
    (out / "README.md").write_text(f"---\nbase_model: {base}\nlibrary_name: peft\n---\n\n# Maths adapter for {base}\n\nRank {rank}, {size:.1f} MB. It fits this base model only.\n\n{about.strip()}\n\n## Use\nUse this prompt; the adapter was trained and measured with it.\n\n" + HOW.format(base=base))
    return Path(folder)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("adapter", type=Path); ap.add_argument("base"); ap.add_argument("out", type=Path); ap.add_argument("--about", type=Path)
    a = ap.parse_args(); print(share(a.adapter, a.base, a.out, a.about.read_text() if a.about else ""))
