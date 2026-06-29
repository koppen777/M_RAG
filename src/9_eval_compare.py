"""
Small benchmark for comparing baseline retrieval, HyDE retrieval,
and StepDecompose multi-hop answering on the local complex corpus.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

# 固定随机种子以确保结果可复现
torch.manual_seed(42)
random.seed(42)
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_PATH,
    LLM_MODEL_PATH,
    TEMPERATURE,
    TOP_K_RESULTS,
    VECTOR_DB_PATH,
)


def load_module_from_file(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hyde_mod = load_module_from_file("hyde_rag_eval", PROJECT_ROOT / "src" / "7_hyde_rag.py")
step_mod = load_module_from_file(
    "step_decompose_rag_eval", PROJECT_ROOT / "src" / "8_step_decompose_rag.py"
)
HyDERetriever = hyde_mod.HyDERetriever
StepDecomposeRAG = step_mod.StepDecomposeRAG
standard_rag_answer = step_mod.standard_rag_answer


ANSWER_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "请根据以下文档内容回答问题，答案尽量简洁，并优先使用文档中的关键信息。\n\n"
        "{context}\n\n问题：{question}\n\n答案："
    ),
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate baseline / HyDE / StepDecompose")
    parser.add_argument(
        "--dataset",
        default=str(PROJECT_ROOT / "data" / "eval_questions.json"),
        help="Path to evaluation dataset JSON",
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "complex_corpus.txt"),
        help="Path to corpus file",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K_RESULTS,
        help="Top-k retrieval size",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of eval cases",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of evaluation runs to assess stability (for answer evaluation only)",
    )
    return parser.parse_args()


def load_eval_cases(dataset_path: Path):
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    return cases


def load_section_documents(data_path: Path, exclude_doc_ids: set[int] | None = None):
    exclude_doc_ids = exclude_doc_ids or set()
    text = data_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^## 文档(\d+)：(.+?)\n\n(.*?)(?=^## 文档\d+：|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    documents = []
    for match in pattern.finditer(text):
        doc_id = int(match.group(1))
        if doc_id in exclude_doc_ids:
            continue
        title = match.group(2).strip()
        body = match.group(3).strip()
        documents.append(
            Document(page_content=body, metadata={"doc_id": doc_id, "title": title})
        )
    return documents


def build_eval_vectorstore(data_path: Path):
    documents = load_section_documents(data_path, exclude_doc_ids={12})
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    texts = splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    )
    vectorstore = FAISS.from_documents(texts, embeddings)
    return vectorstore, len(documents), len(texts)


def load_llm():
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=TEMPERATURE,  # 恢复为实际推理温度
        do_sample=True,  # 启用采样进行真实评估
        top_p=0.9,
    )
    return HuggingFacePipeline(pipeline=pipe)


def ordered_unique_doc_ids(docs):
    seen = set()
    ids = []
    for doc in docs:
        doc_id = doc.metadata.get("doc_id")
        if doc_id is None or doc_id in seen:
            continue
        seen.add(doc_id)
        ids.append(doc_id)
    return ids


def keyword_hits(text: str, keywords):
    normalized = text.lower()
    hits = [kw for kw in keywords if kw.lower() in normalized]
    return hits


def retrieval_coverage(retrieved_ids, expected_ids):
    if not expected_ids:
        return 0.0
    return len(set(retrieved_ids) & set(expected_ids)) / len(set(expected_ids))


def call_hyde_retriever(hyde_retriever, question: str):
    with contextlib.redirect_stdout(io.StringIO()):
        hypothetical_doc, docs = hyde_retriever.retrieve(question)
    return hypothetical_doc, docs


def answer_with_context(llm, docs, question: str):
    context = "\n".join(doc.page_content[:300] for doc in docs)
    chain = LLMChain(llm=llm, prompt=ANSWER_PROMPT)
    answer = chain.run(context=context, question=question).strip()
    return answer.split("\n")[0]


def keyword_overlap_ratio(keywords_list1, keywords_list2):
    """计算两个关键词列表的重叠比例（相似度指标）"""
    if not keywords_list1 and not keywords_list2:
        return 1.0
    if not keywords_list1 or not keywords_list2:
        return 0.0
    overlap = len(set(keywords_list1) & set(keywords_list2))
    total = len(set(keywords_list1) | set(keywords_list2))
    return overlap / total if total > 0 else 0.0


def evaluate(cases, vectorstore, llm, top_k: int, num_runs: int = 1):
    hyde = HyDERetriever(llm=llm, vectorstore=vectorstore, k=top_k)
    step_rag = StepDecomposeRAG(llm=llm, vectorstore=vectorstore, k=top_k)

    retrieval_rows = []
    answer_rows = []

    baseline_hit_count = 0
    hyde_hit_count = 0
    baseline_cov_sum = 0.0
    hyde_cov_sum = 0.0

    baseline_answer_pass = 0
    step_answer_pass = 0
    answer_case_count = 0

    # 用于追踪答案的方差（多次运行时）
    answer_variance = {"baseline": [], "step": []}
    category_counter = Counter()

    for case in cases:
        category_counter[case["category"]] += 1
        question = case["question"]
        expected_doc_ids = case["expected_doc_ids"]

        baseline_docs = vectorstore.similarity_search(question, k=top_k)
        _, hyde_docs = call_hyde_retriever(hyde, question)

        baseline_ids = ordered_unique_doc_ids(baseline_docs)
        hyde_ids = ordered_unique_doc_ids(hyde_docs)

        baseline_cov = retrieval_coverage(baseline_ids, expected_doc_ids)
        hyde_cov = retrieval_coverage(hyde_ids, expected_doc_ids)
        baseline_hit = baseline_cov > 0
        hyde_hit = hyde_cov > 0

        baseline_hit_count += int(baseline_hit)
        hyde_hit_count += int(hyde_hit)
        baseline_cov_sum += baseline_cov
        hyde_cov_sum += hyde_cov

        if hyde_cov > baseline_cov:
            winner = "HyDE"
        elif hyde_cov < baseline_cov:
            winner = "Baseline"
        else:
            winner = "Tie"

        retrieval_rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question": question,
                "expected_doc_ids": expected_doc_ids,
                "baseline_doc_ids": baseline_ids,
                "hyde_doc_ids": hyde_ids,
                "baseline_coverage": baseline_cov,
                "hyde_coverage": hyde_cov,
                "winner": winner,
            }
        )

        if not case.get("answer_eval", False):
            continue

        answer_case_count += 1
        expected_keywords = case["expected_keywords"]
        min_keyword_hits = case["min_keyword_hits"]

        # 多次运行以评估稳定性
        baseline_answers = []
        step_answers = []
        baseline_pass_counts = []
        step_pass_counts = []

        for run_idx in range(num_runs):
            baseline_answer = answer_with_context(llm, baseline_docs, question)
            step_answer = step_rag.run(question, verbose=False).split("\n")[0]

            baseline_answers.append(baseline_answer)
            step_answers.append(step_answer)

            baseline_hits = keyword_hits(baseline_answer, expected_keywords)
            step_hits = keyword_hits(step_answer, expected_keywords)

            baseline_pass = len(baseline_hits) >= min_keyword_hits
            step_pass = len(step_hits) >= min_keyword_hits

            baseline_pass_counts.append(int(baseline_pass))
            step_pass_counts.append(int(step_pass))

        # 统计多次运行的平均表现
        baseline_avg_pass = sum(baseline_pass_counts) / num_runs
        step_avg_pass = sum(step_pass_counts) / num_runs
        baseline_answer_pass += baseline_avg_pass
        step_answer_pass += step_avg_pass

        # 记录首次运行的详细结果，以及稳定性指标
        baseline_hits_first = keyword_hits(baseline_answers[0], expected_keywords)
        step_hits_first = keyword_hits(step_answers[0], expected_keywords)

        answer_rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question": question,
                "expected_keywords": expected_keywords,
                "baseline_answer": baseline_answers[0],
                "step_answer": step_answers[0],
                "baseline_hits": baseline_hits_first,
                "step_hits": step_hits_first,
                "baseline_pass": len(baseline_hits_first) >= min_keyword_hits,
                "step_pass": len(step_hits_first) >= min_keyword_hits,
                "baseline_pass_rate": baseline_avg_pass if num_runs > 1 else None,
                "step_pass_rate": step_avg_pass if num_runs > 1 else None,
                "num_runs": num_runs,
            }
        )

    total_cases = len(cases)
    summary = {
        "case_count": total_cases,
        "answer_case_count": answer_case_count,
        "top_k": top_k,
        "baseline_retrieval_hit_rate": baseline_hit_count / total_cases if total_cases else 0.0,
        "hyde_retrieval_hit_rate": hyde_hit_count / total_cases if total_cases else 0.0,
        "baseline_avg_doc_coverage": baseline_cov_sum / total_cases if total_cases else 0.0,
        "hyde_avg_doc_coverage": hyde_cov_sum / total_cases if total_cases else 0.0,
        "baseline_answer_pass_rate": (
            baseline_answer_pass / answer_case_count if answer_case_count else 0.0
        ),
        "step_answer_pass_rate": (
            step_answer_pass / answer_case_count if answer_case_count else 0.0
        ),
        "category_breakdown": dict(category_counter),
        "vector_db_path": VECTOR_DB_PATH,
    }
    return summary, retrieval_rows, answer_rows


def format_percent(value: float):
    return f"{value * 100:.1f}%"


def markdown_summary(summary):
    lines = [
        "## Summary",
        "",
        f"- Cases: {summary['case_count']}",
        f"- Answer-eval cases: {summary['answer_case_count']}",
        f"- Top-k: {summary['top_k']}",
        f"- Baseline retrieval hit rate: {format_percent(summary['baseline_retrieval_hit_rate'])}",
        f"- HyDE retrieval hit rate: {format_percent(summary['hyde_retrieval_hit_rate'])}",
        f"- Baseline average doc coverage: {format_percent(summary['baseline_avg_doc_coverage'])}",
        f"- HyDE average doc coverage: {format_percent(summary['hyde_avg_doc_coverage'])}",
        f"- Baseline answer pass rate: {format_percent(summary['baseline_answer_pass_rate'])}",
        f"- StepDecompose answer pass rate: {format_percent(summary['step_answer_pass_rate'])}",
        "",
    ]
    return "\n".join(lines)


def markdown_retrieval_table(rows):
    lines = [
        "## Retrieval Comparison",
        "",
        "| ID | Category | Expected | Baseline Top Docs | HyDE Top Docs | Winner |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {id} | {category} | {expected} | {baseline} | {hyde} | {winner} |".format(
                id=row["id"],
                category=row["category"],
                expected=row["expected_doc_ids"],
                baseline=row["baseline_doc_ids"],
                hyde=row["hyde_doc_ids"],
                winner=row["winner"],
            )
        )
    lines.append("")
    return "\n".join(lines)


def markdown_answer_table(rows):
    lines = [
        "## Answer Comparison",
        "",
        "| ID | Category | Baseline Pass | Step Pass | Baseline Hits | Step Hits |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {id} | {category} | {bp} | {sp} | {bh} | {sh} |".format(
                id=row["id"],
                category=row["category"],
                bp="Yes" if row["baseline_pass"] else "No",
                sp="Yes" if row["step_pass"] else "No",
                bh=", ".join(row["baseline_hits"]) or "-",
                sh=", ".join(row["step_hits"]) or "-",
            )
        )
    lines.append("")
    return "\n".join(lines)


def markdown_notes():
    return "\n".join(
        [
            "## Notes",
            "",
            "- This benchmark excludes `文档12` when building the evaluation vector store.",
            "- Reason: 文档12 itself is a question list and would leak evaluation hints into retrieval.",
            "- Retrieval uses expected source-document IDs as a simple hit/coverage metric.",
            "- Answer evaluation uses keyword coverage, which is lightweight but easy to explain in a demo.",
            "",
        ]
    )


def save_report(summary, retrieval_rows, answer_rows):
    report_dir = Path(VECTOR_DB_PATH).resolve().parent / "eval_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = report_dir / f"eval_report_{timestamp}.json"
    md_path = report_dir / f"eval_report_{timestamp}.md"

    payload = {
        "summary": summary,
        "retrieval_rows": retrieval_rows,
        "answer_rows": answer_rows,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# RAG Evaluation Report",
            "",
            markdown_summary(summary),
            markdown_retrieval_table(retrieval_rows),
            markdown_answer_table(answer_rows),
            markdown_notes(),
        ]
    )
    md_path.write_text(md, encoding="utf-8")
    return json_path, md_path


def print_summary(summary, json_path: Path, md_path: Path, num_runs: int = 1):
    print("=" * 72)
    print("RAG Evaluation Summary")
    print("=" * 72)
    runs_note = f" (averaged over {num_runs} runs)" if num_runs > 1 else ""
    print(f"Cases: {summary['case_count']} | Answer cases: {summary['answer_case_count']} | Top-k: {summary['top_k']}{runs_note}")
    print(f"Baseline retrieval hit rate : {format_percent(summary['baseline_retrieval_hit_rate'])}")
    print(f"HyDE retrieval hit rate     : {format_percent(summary['hyde_retrieval_hit_rate'])}")
    print(f"Baseline answer pass rate   : {format_percent(summary['baseline_answer_pass_rate'])}")
    print(f"StepDecompose pass rate     : {format_percent(summary['step_answer_pass_rate'])}")
    print("")
    if num_runs > 1:
        print(f"Note: Answer evaluation ran {num_runs} times to assess model stability.")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")
    print("=" * 72)


def main():
    args = parse_args()

    dataset_path = Path(args.dataset)
    data_path = Path(args.data)
    cases = load_eval_cases(dataset_path)
    if args.limit > 0:
        cases = cases[: args.limit]

    print("[1/4] Building evaluation vector store (excluding 文档12)...")
    vectorstore, doc_count, chunk_count = build_eval_vectorstore(data_path)
    print(f"       Source docs: {doc_count}, chunks: {chunk_count}")

    print("[2/4] Loading local LLM...")
    llm = load_llm()

    print("[3/4] Running comparisons...")
    summary, retrieval_rows, answer_rows = evaluate(cases, vectorstore, llm, args.top_k, num_runs=args.runs)

    print("[4/4] Saving report...")
    json_path, md_path = save_report(summary, retrieval_rows, answer_rows)
    print_summary(summary, json_path, md_path, num_runs=args.runs)


if __name__ == "__main__":
    main()
