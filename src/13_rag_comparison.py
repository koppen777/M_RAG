"""
RAG对比演示：传统RAG vs Agentic RAG
直观展示两种方案的差异和优势
"""
import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from langchain.chains import RetrievalQA
from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain_community.llms import HuggingFacePipeline
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import time
from config.config import (
    LLM_MODEL_PATH, EMBEDDING_MODEL_PATH,
    VECTOR_DB_PATH, TOP_K_RESULTS, TEMPERATURE
)

class RAGComparison:
    """RAG对比测试类"""

    def __init__(self):
        self.llm = None
        self.vectorstore = None
        self.embeddings = None
        self.traditional_rag = None
        self.agentic_rag = None

        # 统计数据
        self.stats = {
            'traditional': {'retrieval_count': 0, 'total_time': 0},
            'agentic': {'retrieval_count': 0, 'total_time': 0}
        }

    def load_models(self):
        """加载模型和向量库"""
        print("正在加载模型...")

        # 加载Embedding
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_PATH,
            model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
        )

        # 加载向量库
        try:
            self.vectorstore = FAISS.load_local(
                VECTOR_DB_PATH,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
        except TypeError:
            self.vectorstore = FAISS.load_local(VECTOR_DB_PATH, self.embeddings)

        # 加载LLM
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

        self.llm = HuggingFacePipeline(pipeline=pipe)
        print("模型加载完成！\n")

    def setup_traditional_rag(self):
        """设置传统RAG - 每次都检索"""
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": TOP_K_RESULTS}
        )

        self.traditional_rag = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )

    def setup_agentic_rag(self):
        """设置Agentic RAG - Agent决策是否检索"""

        # 检索工具
        def knowledge_retrieval(query: str) -> str:
            self.stats['agentic']['retrieval_count'] += 1
            docs = self.vectorstore.similarity_search(query, k=TOP_K_RESULTS)
            if not docs:
                return "未找到相关信息"
            context = "\n".join([doc.page_content[:200] for doc in docs])
            return f"检索结果：{context}"

        tools = [
            Tool(
                name="KnowledgeRetrieval",
                func=knowledge_retrieval,
                description="从知识库检索LangChain、RAG等技术信息。仅在需要专业知识时使用。"
            )
        ]

        # Agent提示模板
        template = """你是智能助手，可以使用工具回答问题。

{tools}

规则：
1. 简单问候、常识问题直接回答，不使用工具
2. 专业技术问题才使用KnowledgeRetrieval工具
3. 使用工具后基于结果回答

格式：
Question: 问题
Thought: 分析是否需要工具
Action: 工具名 [{tool_names}]
Action Input: 输入
Observation: 结果
Thought: 得出结论
Final Answer: 最终答案

或直接：
Thought: 可以直接回答
Final Answer: 答案

Question: {input}
Thought: {agent_scratchpad}"""

        prompt = PromptTemplate(
            template=template,
            input_variables=["tools", "tool_names", "input", "agent_scratchpad"]
        )

        agent = create_react_agent(self.llm, tools, prompt)
        self.agentic_rag = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=False,
            max_iterations=3,
            handle_parsing_errors=True
        )

    def test_traditional_rag(self, question):
        """测试传统RAG"""
        self.stats['traditional']['retrieval_count'] += 1  # 每次都检索

        start_time = time.time()
        try:
            result = self.traditional_rag({"query": question})
            answer = result['result'].strip()
            # 截取第一段
            if '\n\n' in answer:
                answer = answer.split('\n\n')[0]
        except Exception as e:
            answer = f"错误: {str(e)}"

        elapsed = time.time() - start_time
        self.stats['traditional']['total_time'] += elapsed

        return answer, elapsed

    def test_agentic_rag(self, question):
        """测试Agentic RAG"""
        retrieval_before = self.stats['agentic']['retrieval_count']

        start_time = time.time()
        try:
            result = self.agentic_rag.invoke({"input": question})
            answer = result.get('output', '无回答')
        except Exception as e:
            answer = f"错误: {str(e)}"

        elapsed = time.time() - start_time
        self.stats['agentic']['total_time'] += elapsed

        retrieval_used = self.stats['agentic']['retrieval_count'] > retrieval_before

        return answer, elapsed, retrieval_used

    def run_comparison(self):
        """运行对比测试"""
        print("="*80)
        print("RAG技术对比：传统RAG vs Agentic RAG")
        print("="*80 + "\n")

        # 加载模型
        self.load_models()
        self.setup_traditional_rag()
        self.setup_agentic_rag()

        # 测试问题集
        test_questions = [
            ("你好", "简单问候"),
            ("什么是RAG技术？", "专业知识"),
            ("今天天气不错", "闲聊"),
            ("LangChain支持哪些向量数据库？", "专业知识"),
            ("谢谢你的帮助", "礼貌用语"),
            ("向量数据库的作用是什么？", "专业知识"),
        ]

        results = []

        print("开始对比测试...\n")

        for i, (question, q_type) in enumerate(test_questions, 1):
            print(f"{'='*80}")
            print(f"测试 {i}/{len(test_questions)}: {question}")
            print(f"问题类型: {q_type}")
            print(f"{'='*80}\n")

            # 测试传统RAG
            print("[传统RAG] 执行中...")
            trad_answer, trad_time = self.test_traditional_rag(question)
            print(f"回答: {trad_answer[:100]}...")
            print(f"耗时: {trad_time:.2f}秒")
            print(f"检索: ✓ (强制检索)\n")

            # 测试Agentic RAG
            print("[Agentic RAG] 执行中...")
            agent_answer, agent_time, retrieval_used = self.test_agentic_rag(question)
            print(f"回答: {agent_answer[:100]}...")
            print(f"耗时: {agent_time:.2f}秒")
            print(f"检索: {'✓ (智能检索)' if retrieval_used else '✗ (直接回答)'}\n")

            results.append({
                'question': question,
                'type': q_type,
                'trad_time': trad_time,
                'agent_time': agent_time,
                'retrieval_used': retrieval_used
            })

            print(f"{'-'*80}\n")

        # 输出总结
        self.print_summary(results, test_questions)

    def print_summary(self, results, test_questions):
        """打印对比总结"""
        print("\n" + "="*80)
        print("对比总结")
        print("="*80 + "\n")

        total_questions = len(test_questions)
        trad_retrievals = self.stats['traditional']['retrieval_count']
        agent_retrievals = self.stats['agentic']['retrieval_count']

        print("【检索效率对比】")
        print(f"  传统RAG:   {trad_retrievals}/{total_questions} 次检索 (100%)")
        print(f"  Agentic RAG: {agent_retrievals}/{total_questions} 次检索 ({agent_retrievals/total_questions*100:.1f}%)")
        print(f"  效率提升:   减少 {trad_retrievals - agent_retrievals} 次不必要的检索 (节省 {(1-agent_retrievals/trad_retrievals)*100:.1f}%)\n")

        print("【时间对比】")
        trad_avg = self.stats['traditional']['total_time'] / total_questions
        agent_avg = self.stats['agentic']['total_time'] / total_questions
        print(f"  传统RAG平均:   {trad_avg:.2f}秒/问题")
        print(f"  Agentic RAG平均: {agent_avg:.2f}秒/问题")
        if agent_avg < trad_avg:
            print(f"  速度提升:     {(1-agent_avg/trad_avg)*100:.1f}%\n")
        else:
            print(f"  速度变化:     {(agent_avg/trad_avg-1)*100:.1f}%\n")

        print("【详细结果】")
        print(f"{'序号':<4} {'问题':<25} {'类型':<8} {'传统RAG':<10} {'Agentic':<10} {'智能决策':<10}")
        print("-"*80)

        for i, r in enumerate(results, 1):
            q_short = r['question'][:23] + ".." if len(r['question']) > 25 else r['question']
            retrieval_mark = "✗ 跳过" if not r['retrieval_used'] else "✓ 检索"
            print(f"{i:<4} {q_short:<25} {r['type']:<8} {'✓ 检索':<10} {retrieval_mark:<10} {'智能':<10}")

        print("\n" + "="*80)
        print("核心优势总结")
        print("="*80)
        print("\n【传统RAG的问题】")
        print("  ✗ 每个问题都强制检索，无论是否需要")
        print("  ✗ 对简单问候、常识问题也浪费检索资源")
        print("  ✗ 增加响应延迟和计算成本")
        print("  ✗ 可能引入不相关的检索噪声\n")

        print("【Agentic RAG的优势】")
        print("  ✓ Agent智能判断是否需要检索")
        print("  ✓ 简单问题直接回答，节省资源")
        print("  ✓ 专业问题精准检索，保证质量")
        print("  ✓ 降低延迟和成本，提升用户体验")
        print("  ✓ 支持多工具协同（检索+计算+实时信息）\n")

        print("【适用场景】")
        print("  • 传统RAG:   问题类型单一，都需要知识库支持")
        print("  • Agentic RAG: 问题类型多样，需要智能决策和多工具协同\n")

        print("="*80 + "\n")

def main():
    comparison = RAGComparison()
    comparison.run_comparison()

if __name__ == "__main__":
    main()
