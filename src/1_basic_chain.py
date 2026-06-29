"""
示例1：基础链式调用
演示LangChain的基本Prompt模板和LLM调用
"""
import sys
sys.path.append('..')

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from config.config import LLM_MODEL_PATH, MAX_LENGTH, TEMPERATURE

def load_local_llm():
    """加载本地LLM模型"""
    print(f"正在加载模型: {LLM_MODEL_PATH}")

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
        max_length=MAX_LENGTH,
        temperature=TEMPERATURE,
        top_p=0.95,
        repetition_penalty=1.1
    )

    llm = HuggingFacePipeline(pipeline=pipe)
    print("模型加载完成！")
    return llm

def main():
    # 加载模型
    llm = load_local_llm()

    # 创建提示模板
    template = """你是一个专业的AI助手。请回答以下问题：

问题：{question}

回答："""

    prompt = PromptTemplate(
        input_variables=["question"],
        template=template
    )

    # 创建链
    chain = LLMChain(llm=llm, prompt=prompt)

    # 测试问题
    questions = [
        "什么是LangChain？",
        "RAG技术的主要优势是什么？"
    ]

    print("\n" + "="*50)
    print("基础链式调用演示")
    print("="*50 + "\n")

    for q in questions:
        print(f"问题：{q}")
        response = chain.run(question=q)
        print(f"回答：{response}\n")
        print("-"*50 + "\n")

if __name__ == "__main__":
    main()
