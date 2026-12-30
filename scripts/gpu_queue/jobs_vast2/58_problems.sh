# downloads the problem sets once; the later jobs run offline. Waits for the models they need
python -c "
import sys; sys.path[:0]=['scripts','.']
import compile_v2 as cv, step1_teacher_eval_audit as a
print(len(a.load_problems('dev',300,42)), [len(cv.calibration_problems(s)) for s in (42,123,456)])"
while pgrep -f "hf download (Qwen|hkust-nlp/Qwen)" >/dev/null; do sleep 3; done
