O=results/adapters_v2/14b_14b; : > /content/fits37.txt
for a in port sft dpo; do
  v=$(python scripts/analyze_v2.py variant --student student --rast none --arm $a); echo "$a -> $v"
  [ -e $O/${a}_s42.json ] || { cp $O/${v}_s42.pt $O/${a}_s42.pt; cp $O/${v}_s42.json $O/${a}_s42.json; }  # same settings, same seed
  echo "--pair 14b_14b --arm $a --like $v --name $a --seeds 123 456 --cache-batch 2 --pass-tokens 0" >> /content/fits37.txt
done
python -u scripts/compile_v2.py fit-many /content/fits37.txt
