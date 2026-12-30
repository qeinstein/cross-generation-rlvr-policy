O=results/adapters_v2/7b_1.7b; : > /content/fits17.txt
for a in port sft dpo; do
  v=$(python scripts/analyze_v2.py variant --student student_1.7b --rast rast_7b_1.7b --arm $a); echo "$a -> $v"
  [ -e $O/${a}_s42.json ] || { cp $O/${v}_s42.pt $O/${a}_s42.pt; cp $O/${v}_s42.json $O/${a}_s42.json; }  # same settings, same seed
  echo "--pair 7b_1.7b --arm $a --like $v --name $a --seeds 123 456 --pass-tokens 0" >> /content/fits17.txt
done
python -u scripts/compile_v2.py fit-many /content/fits17.txt
