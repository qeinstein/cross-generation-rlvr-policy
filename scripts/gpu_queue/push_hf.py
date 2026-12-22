import sys, pathlib
from huggingface_hub import HfApi, CommitOperationAdd
repo_dir=pathlib.Path(sys.argv[1]); R="Fluxx08/cross-generation-rlvr-artifacts"
tok=[l.split("=",1)[1].strip().strip("\"'") for l in (repo_dir/".env").read_text().splitlines() if l.startswith("HF_TOKEN=")][0]
api=HfApi(token=tok)
assert api.model_info(R).private, "repo is not private: refusing to upload"
src=repo_dir/"results/step1_teacher_eval"
files={f"pod_results/step1_teacher_eval/{p.relative_to(src)}":p for p in src.rglob("*") if p.is_file() and not p.name.startswith(".") and not p.name.endswith((".part",".tmp"))}
for q in ("scripts/step1_teacher_eval_audit.py","scripts/run_rast.py","src/eval_harness/rast.py","src/eval_harness/math_grader_v2.py","tests/test_rast.py","tests/test_math_grader_v2.py","plan.md","scripts/compile_v2.py","scripts/eval_v2.py","scripts/analyze_v2.py","scripts/float16_check.py","src/eval_harness/drafting.py","src/compiler/cross_shift.py","src/eval_harness/rast_vllm.py","PREREGISTERED_V2.json","archive/plan_v1_history.md"): files["code/step1/"+q.split("/")[-1]]=repo_dir/q
ad=repo_dir/"results/adapters_v2"
files|={f"adapters_v2/{p.relative_to(ad)}":p for p in ad.rglob("*") if p.is_file() and not p.name.startswith((".","cache_")) and p.suffix in (".pt",".json")}
c=api.create_commit(R,operations=[CommitOperationAdd(path_in_repo=k,path_or_fileobj=str(v)) for k,v in files.items()],commit_message="Step 1 teacher evaluation audit")
remote={f.path:f.size for d in ("pod_results/step1_teacher_eval","code/step1")+(("adapters_v2",) if ad.exists() else ()) for f in api.list_repo_tree(R,path_in_repo=d,recursive=True) if hasattr(f,"size")}
bad=[k for k,v in files.items() if remote.get(k)!=v.stat().st_size]
print("commit",c.oid[:10],"uploaded",len(files),"size mismatches",bad)
for k in sorted(remote): print(remote[k],k)
