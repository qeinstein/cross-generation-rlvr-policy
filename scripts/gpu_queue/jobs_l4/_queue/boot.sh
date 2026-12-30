cd /content; [ -x venv/bin/python ] || { pip install -q uv; uv venv -q venv --python 3.12; }
uv pip install -q --python venv/bin/python vllm==0.35.0 datasets sympy psutil && uv pip install -q --python venv/bin/python --no-deps accelerate==1.16.0
venv/bin/python -c "import vllm,torch,transformers,accelerate;print(vllm.__version__,torch.__version__,transformers.__version__)"
touch booted; exec bash queue.sh
