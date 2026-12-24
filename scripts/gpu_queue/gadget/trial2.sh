# trial of step 2's code on 2 cards: two real hosts, small stand-in teachers, a few training steps. No test problem of a real target is scored
cd /root/p; . scripts/gpu_queue/gadget/lib2.sh; ( sleep 3000; halt ) > /dev/null 2>&1 &
ALL=(d_olmo:allenai/OLMo-2-0425-1B d_stable:stabilityai/stablelm-2-1_6b); export TEACHER=Qwen/Qwen2.5-0.5B
setup "" "${ALL[@]#*:}" $TEACHER Qwen/Qwen2.5-0.5B-Instruct || die "software or a download" ""; say "software and models are here"
pool 2 sample "${ALL[@]}" || die sampling sample_; say sampled; grep -h SAMPLED out/log/sample_*; mkdir -p out/data; for d in d_olmo d_stable; do gzip -c $d/answers.json > out/data/$d.answers.json.gz; done
pool 2 top32 "${ALL[@]}" || die "top 32" top_; say "top 32"; grep -hE "TOP|kept" out/log/top_*
teach "base 0 ${ALL[*]}" & A=$!; ( export TEACHER=Qwen/Qwen2.5-0.5B-Instruct CUDA_VISIBLE_DEVICES=1; teach "rl 0 ${ALL[*]}" ) || die teachers teach_; wait $A || die teachers teach_; say "teachers have read them"; grep -h TAUGHT out/log/teach_*
python scripts/gadget_data.py join "${ALL[@]}" --out out/join.json 2>&1 | tee out/log/join
pool 2 prep "${ALL[@]}" || die prepare prepare_; say "data ready"; grep -hE "PREPARED|NOISE" out/log/prepare_*
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -l 5 > out/gpu.txt & G=$!
O=allenai/OLMo-2-0425-1B=d_olmo; S=stabilityai/stablelm-2-1_6b=d_stable; X=(--arm words --texts texts_16x64_8.json --lr 3e-4)
j(){ python -c "import json,sys; print(json.dumps(sys.argv[1:]))" "$@"; }; run(){ GADGET_COMPILE=1 python scripts/gadget.py serve 2>&1 | while IFS= read -r l; do echo "$((SECONDS-T))s $l"; done; }
say "=== joint, four hosts on two cards"; { j fit "${X[@]}" --hosts $O@cuda:0 $S@cuda:1 $S@cuda:0 $O@cuda:1 --steps 25 --pass-tokens 4000 --out out/joint; } | run
say "=== alone"; ( { j fit "${X[@]}" --hosts $O --steps 25 --out out/own_olmo; } | CUDA_VISIBLE_DEVICES=1 run ) & B=$!
{ j fit "${X[@]}" --hosts $S --steps 25 --out out/own; j test out/own.pt --hosts $S --out out/test_own.json --steady; } | CUDA_VISIBLE_DEVICES=0 run; wait $B
kill $G; sort -t, -k3 -n out/gpu.txt | tail -1; rm -f out/*.pt; say "whole job"; echo ALLDONE; sleep 240; halt
