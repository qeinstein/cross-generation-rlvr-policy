P="--pair 7b_1.7b --arm port --like port --seeds 42 123 456 --pass-tokens 0"
{ printf '%s\n' "$P --name sharpen --shift sharpen" "$P --name shuffled --shift shuffled"; for r in 2 4 8 16; do echo "$P --name port_r$r --rank $r"; done; } > /content/fits27.txt
python -u scripts/compile_v2.py fit-many /content/fits27.txt
