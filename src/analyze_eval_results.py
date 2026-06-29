#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分析评估结果，诊断HyDE和StepDecompose的表现"""

import json
import sys
import os
from pathlib import Path
from collections import defaultdict

# 设置UTF-8输出
if sys.platform == 'win32':
    os.system('chcp 65001 > nul')

def analyze_report(json_path):
    """分析单个评估报告"""
    with open(json_path, encoding='utf-8') as f:
        data = json.load(f)

    summary = data["summary"]
    retrieval = data["retrieval_rows"]
    answer = data["answer_rows"]

    print("\n" + "="*80)
    print("RAG 评估诊断分析")
    print("="*80)

    # 1. 检索效果分析
    print("\n【1】检索效果分析")
    print(f"\nBaseline 检索命中率: {summary['baseline_retrieval_hit_rate']*100:.1f}%")
    print(f"HyDE 检索命中率:     {summary['hyde_retrieval_hit_rate']*100:.1f}%")
    print(f"提升幅度: {(summary['hyde_retrieval_hit_rate'] - summary['baseline_retrieval_hit_rate'])*100:.1f}%")

    if summary['hyde_retrieval_hit_rate'] == summary['baseline_retrieval_hit_rate']:
        print("\n[WARNING] HyDE did not improve retrieval performance")
        print("Root Cause Analysis:")
        print("• KB too small (only 12 docs), semantic space too simple")
        print("• Distribution shift problem not significant (query & doc embeddings already aligned)")
        print("• Generated hypothetical docs poor quality or divergent from real docs")

    # 2. Answer generation analysis
    print(f"\n[2] Answer Generation Analysis")
    print(f"\nBaseline pass rate: {summary['baseline_answer_pass_rate']*100:.1f}%")
    print(f"StepDecompose pass rate: {summary['step_answer_pass_rate']*100:.1f}%")
    print(f"Improvement: +{(summary['step_answer_pass_rate'] - summary['baseline_answer_pass_rate'])*100:.1f}%")

    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    # 分析最新的报告
    reports_dir = Path("runtime/eval_reports")
    latest = max(reports_dir.glob("eval_report_*.json"), key=lambda p: p.stat().st_mtime)
    print(f"分析报告: {latest.name}")
    analyze_report(latest)
