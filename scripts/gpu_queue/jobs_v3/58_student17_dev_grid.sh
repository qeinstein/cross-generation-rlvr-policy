for p in simplerl harness; do python -u scripts/step1_teacher_eval_audit.py gen --model student_1.7b --stage dev --settings $p:0 $p:0.3 $p:0.5 $p:0.7 $p:1.0; done
