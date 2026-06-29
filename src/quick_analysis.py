import json
from pathlib import Path

reports_dir = Path("runtime/eval_reports")
latest = max(reports_dir.glob("eval_report_*.json"), key=lambda p: p.stat().st_mtime)

with open(latest, encoding='utf-8') as f:
    data = json.load(f)

summary = data["summary"]

print("\n" + "="*70)
print("RAG EVAL ANALYSIS")
print("="*70)

print("\n[RETRIEVAL]")
baseline_hit = summary['baseline_retrieval_hit_rate'] * 100
hyde_hit = summary['hyde_retrieval_hit_rate'] * 100
print(f"Baseline: {baseline_hit:.1f}%, HyDE: {hyde_hit:.1f}%, Delta: {hyde_hit - baseline_hit:+.1f}%")

print("\n[ANSWER GENERATION]")
baseline_ans = summary['baseline_answer_pass_rate'] * 100
step_ans = summary['step_answer_pass_rate'] * 100
print(f"Baseline: {baseline_ans:.1f}%, StepDecompose: {step_ans:.1f}%, Delta: {step_ans - baseline_ans:+.1f}%")

print("\n[DIAGNOSIS]")
if hyde_hit == baseline_hit:
    print("HyDE retrieval: NO improvement (0%)")
    print("ROOT CAUSES:")
    print("  1. Knowledge base too small (12 docs only)")
    print("  2. Distribution shift problem not significant")
    print("  3. Hypothetical doc quality issues")
else:
    improvement = hyde_hit - baseline_hit
    print(f"HyDE retrieval: {improvement:+.1f}% improvement")

if step_ans > baseline_ans:
    improvement = step_ans - baseline_ans
    print(f"\nStepDecompose answer: {improvement:+.1f}% improvement")
    print("SOURCE: Multi-hop problem decomposition helps")
    print("BUT: May include LLM knowledge, not just retrieval")

print("\n[NEXT STEPS]")
print("1. Use complex_corpus_v2.txt (expanded KB)")
print("2. Use eval_questions_v2.json (improved eval set)")
print("3. Run: python src/9_eval_compare.py --data data/complex_corpus_v2.txt --dataset data/eval_questions_v2.json --runs 3")
print("4. Compare results to establish if improvements are real")

print("\n" + "="*70 + "\n")
