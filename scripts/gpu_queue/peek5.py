import subprocess as s
print(s.run("cat /content/history /content/current; L=/content/logs/$(cut -d' ' -f1 /content/current).log; grep 'adapter check' $L | cut -c1-230; tr '\\r' '\\n' < $L | grep -v '^$' | tail -2 | cut -c1-250; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader",shell=True,capture_output=True,text=True).stdout)
