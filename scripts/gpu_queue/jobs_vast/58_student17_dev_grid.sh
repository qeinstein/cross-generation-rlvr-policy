python -u scripts/step1_teacher_eval_audit.py gen --model student_1.7b --stage dev --settings $(for p in simplerl harness; do for t in 0 0.3 0.5 0.7 1.0; do echo $p:$t; done; done)
