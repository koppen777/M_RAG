"""
简化版 Agentic RAG 对比演示
使用规则判断代替 Agent 推理，更稳定可靠
"""
import sys
import os
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import time
import re
from config.config import (
    LLM_MODEL_PATH, EMBEDDING_MODEL_PATH,
    VECTOR_DB_PATH, TOP_K_RESULTS, TEMPERATURE
)

class SimpleAgenticRAG:
    """简化版 Agentic RAG - 使用规则判断是否需要检索"""

    def __init__(self, llm, vectorstore):
        self.llm = llm
        self.vectorstore = vectorstore
        self.retrieval_count = 0

        # 创建传统 RAG 链
        retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_RESULTS})
        self.rag_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )

    def needs_retrieval(self, question: str) -> tuple[bool, str]:
        """判断是否需要检索知识库"""
        question_lower = question.lower().strip()

        # 简单问候和礼貌用语
        greetings = ['你好', '您好', 'hello', 'hi', '谢谢', '感谢', '再见', 'bye']
        if any(g in question_lower for g in greetings) and len(question) < 10:
            return False, "简单问候/礼貌用语"

        # 闲聊
        chitchat = ['天气', '心情', '今天', '明天', '吃饭', '睡觉']
        if any(c in question_lower for c in chitchat) and '?' not in question and '？' not in question:
            return False, "日常闲聊"

        # 简单数学计算
        if re.search(r'\d+\s*[\+\-\*\/]\s*\d+', question):
            return False, "简单计算"

        # 专业技术关键词 - 需要检索
        tech_keywords = [
            'rag', 'langchain', '向量', 'vector', 'embedding', '检索',
            '数据库', 'faiss', 'chroma', 'agent', 'llm', '模型',
            '什么是', '如何', '怎么', '为什么', '介绍', '原理'
        ]
        if any(kw in question_lower for kw in tech_keywords):
            return True, "专业知识问题"

        # 包含问号的问题，默认需要检索
        if '?' in question or '？' in question:
            return True, "疑问句"

        # 其他情况，默认不检索
        return False, "其他"

    def query(self, question: str) -> tuple[str, bool, str]:
        """查询问题"""
        needs_ret, reason = self.needs_retrieval(question)

        if needs_ret:
            # 需要检索，使用 RAG
            self.retrieval_count += 1
            result = self.rag_chain({"query": question})
            answer = result['result'].strip()
            if '\n\n' in answer:
                answer = answer.split('\n\n')[0]
            return answer, True, reason
        else:
            # 不需要检索，直接回答
            simple_responses = {
                "简单问候/礼貌用语": "你好！有什么我可以帮助你的吗？",
                "日常闲聊": "是的，今天天气不错！",
                "简单计算": self._calculate(question),
            }
            answer = simple_responses.get(reason, "好的，我明白了。")
            return answer, False, reason

    def _calculate(self, question: str) -> str:
        """简单计算"""
        match = re.search(r'(\d+)\s*([\+\-\*\/])\s*(\d+)', question)
        if match:
            a, op, b = match.groups()
            try:
                result = eval(f"{a}{op}{b}")
                return f"计算结果是 {result}"
            except:
                pass
        return "这是一个计算问题"


def load_models():
    """加载模型"""
    print("正在加载模型...")

    # Embedding
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

    # 向量库
    try:
        vectorstore = FAISS.load_local(
            VECTOR_DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
    except TypeError:
        vectorstore = FAISS.load_local(VECTOR_DB_PATH, embeddings)

    # LLM
    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL_PATH,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=200,
        temperature=TEMPERATURE,
        do_sample=True,
        top_p=0.9,
    )

    llm = HuggingFacePipeline(pipeline=pipe)
    print("模型加载完成！\n")

    return llm, vectorstore


def main():
    print("="*80)
    print("简化版 Agentic RAG 对比演示")
    print("="*80 + "\n")

    # 加载模型
    llm, vectorstore = load_models()

    # 创建传统 RAG
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_RESULTS})
    traditional_rag = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    # 创建 Agentic RAG
    agentic_rag = SimpleAgenticRAG(llm, vectorstore)

    # 测试问题
    test_questions = [
        ("你好", "简单问候"),
        ("什么是RAG技术？", "专业知识"),
        ("今天天气不错", "闲聊"),
        ("LangChain支持哪些向量数据库？", "专业知识"),
        ("谢谢你的帮助", "礼貌用语"),
        ("向量数据库的作用是什么？", "专业知识"),
    ]

    results = []
    trad_retrieval_count = 0
    trad_total_time = 0
    agent_total_time = 0

    print("开始对比测试...\n")

    for i, (question, q_type) in enumerate(test_questions, 1):
        print(f"{'='*80}")
        print(f"测试 {i}/{len(test_questions)}: {question}")
        print(f"问题类型: {q_type}")
        print(f"{'='*80}\n")

        # 传统 RAG
        print("[传统RAG] 执行中...")
        start = time.time()
        trad_result = traditional_rag({"query": question})
        trad_time = time.time() - start
        trad_answer = trad_result['result'].strip()
        if '\n\n' in trad_answer:
            trad_answer = trad_answer.split('\n\n')[0]
        trad_retrieval_count += 1
        trad_total_time += trad_time

        print(f"回答: {trad_answer[:80]}...")
        print(f"耗时: {trad_time:.2f}秒")
        print(f"检索: ✓ (强制检索)\n")

        # Agentic RAG
        print("[Agentic RAG] 执行中...")
        start = time.time()
        agent_answer, retrieval_used, reason = agentic_rag.query(question)
        agent_time = time.time() - start
        agent_total_time += agent_time

        print(f"回答: {agent_answer[:80]}...")
        print(f"耗时: {agent_time:.2f}秒")
        print(f"检索: {'✓ (智能检索)' if retrieval_used else '✗ (直接回答)'}")
        print(f"判断: {reason}\n")

        results.append({
            'question': question,
            'type': q_type,
            'trad_time': trad_time,
            'agent_time': agent_time,
            'retrieval_used': retrieval_used,
            'reason': reason
        })

        print(f"{'-'*80}\n")

    # 总结
    print("\n" + "="*80)
    print("对比总结")
    print("="*80 + "\n")

    agent_retrieval_count = agentic_rag.retrieval_count

    print("【检索效率对比】")
    print(f"  传统RAG:     {trad_retrieval_count}/{len(test_questions)} 次检索 (100%)")
    print(f"  Agentic RAG: {agent_retrieval_count}/{len(test_questions)} 次检索 ({agent_retrieval_count/len(test_questions)*100:.1f}%)")
    print(f"  效率提升:    减少 {trad_retrieval_count - agent_retrieval_count} 次不必要的检索 (节省 {(1-agent_retrieval_count/trad_retrieval_count)*100:.1f}%)\n")

    print("【时间对比】")
    trad_avg = trad_total_time / len(test_questions)
    agent_avg = agent_total_time / len(test_questions)
    print(f"  传统RAG平均:     {trad_avg:.2f}秒/问题")
    print(f"  Agentic RAG平均: {agent_avg:.2f}秒/问题")
    if agent_avg < trad_avg:
        print(f"  速度提升:       {(1-agent_avg/trad_avg)*100:.1f}%\n")
    else:
        print(f"  速度变化:       +{(agent_avg/trad_avg-1)*100:.1f}% (因为包含判断逻辑)\n")

    print("【详细结果】")
    print(f"{'序号':<4} {'问题':<25} {'类型':<8} {'传统RAG':<10} {'Agentic':<12} {'判断依据':<15}")
    print("-"*80)

    for i, r in enumerate(results, 1):
        q_short = r['question'][:23] + ".." if len(r['question']) > 25 else r['question']
        retrieval_mark = "✗ 跳过" if not r['retrieval_used'] else "✓ 检索"
        print(f"{i:<4} {q_short:<25} {r['type']:<8} {'✓ 检索':<10} {retrieval_mark:<12} {r['reason']:<15}")

    print("\n" + "="*80)
    print("核心优势")
    print("="*80)
    print("\n【Agentic RAG 的智能决策】")
    print(f"  ✓ 简单问候/礼貌用语 → 直接回答，节省检索")
    print(f"  ✓ 日常闲聊 → 直接回答，避免不相关检索")
    print(f"  ✓ 专业知识问题 → 智能检索，保证质量")
    print(f"  ✓ 总体效率提升 {(1-agent_retrieval_count/trad_retrieval_count)*100:.0f}%\n")

    print("【实际应用价值】")
    print("  • 降低向量数据库负载")
    print("  • 减少计算成本")
    print("  • 简单问题快速响应")
    print("  • 复杂问题精准检索\n")

    print("="*80 + "\n")


if __name__ == "__main__":
    main()
