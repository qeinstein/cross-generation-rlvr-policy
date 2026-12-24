# step 2 of PREREGISTERED_GADGET.md on 2 or 4 cards. Paused by the owner or by an empty account: start it again on the same disk, it goes on where it was. Upload folder: problems.json, texts_16x64_8.json, scripts, src, and d_*/answers.json where the trial made them
cd /root/p; . scripts/gpu_queue/gadget/lib2.sh; ( sleep 14400; halt ) > /dev/null 2>&1 & N=$(nvidia-smi -L | wc -l)
P=(d_qwen:Qwen/Qwen3-1.7B-Base d_smol:HuggingFaceTB/SmolLM2-1.7B d_olmo:allenai/OLMo-2-0425-1B d_stable:stabilityai/stablelm-2-1_6b); U=d_granite:ibm-granite/granite-3.3-2b-base; ALL=($U "${P[@]}")
V=no; for s in "${ALL[@]}"; do [ -s ${s%%:*}/answers.json ] || V===0.35.0; done  # the trial's version
setup $V 85 "${ALL[@]#*:}" Qwen/Qwen2.5-7B hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo || die "software or a download" ""; say "software and models are here"
pool $N sample "${ALL[@]}" || die sampling sample_; save; say sampled; grep -h SAMPLED out/log/sample_* 2>/dev/null
pool $N top32 "${ALL[@]}" || die "top 32" top_; say "top 32"; grep -hE "TOP|kept" out/log/top_*
[ $N = 4 ] && R=("rl 0 ${ALL[*]:0:2}" "base 0 ${ALL[*]:0:2}" "rl 1 ${ALL[*]:2}" "base 1 ${ALL[*]:2}") || R=("rl 0 ${ALL[*]}" "base 0 ${ALL[*]}")
pool $N teach "${R[@]}" || die teachers teach_; say "teachers have read them"; grep -h TAUGHT out/log/teach_*
python scripts/gadget_data.py join "${ALL[@]}" --out out/join.json > out/log/join 2>&1 || { cat out/log/join; die "a host's data is too thin" join; }; cat out/log/join
pool $N prep "${ALL[@]}" || die prepare prepare_; say "data ready"; grep -hE "PREPARED|NOISE" out/log/prepare_*
for s in "${ALL[@]}"; do d=${s%%:*}; tar czf out/data/$d.tgz $d/{ids.npy,idoff.npy,off.npy,plen.npy,prompt.npy,top.npy,shift.npy,mapped.npy}; done
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -l 20 >> out/gpu.txt & G=$!
w(){ for s in "$@"; do echo "${s#*:}=${s%%:*}"; done; }
GADGET_COMPILE=1 python scripts/gadget_step2.py run --practice $(w "${P[@]}") --unseen $(w $U) --texts texts_16x64_8.json --out out --cards $N
kill $G; python - <<'P'
import json; from pathlib import Path
a = json.loads(Path("out/choice.json").read_text()); keep = {f"{k}_lr{v['best']:g}_s{s}.pt" for k, v in a.items() if v["best"] is not None for s in range(3)}
[f.unlink() for f in Path("out/runs").glob("*.pt") if f.name not in keep]
P
say "whole job"; echo ALLDONE; away
