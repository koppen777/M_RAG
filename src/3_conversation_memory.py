"""
示例3：对话记忆功能
演示如何维持多轮对话的上下文
"""
import sys
sys.path.append('..')

from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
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
        max_new_tokens=256,  # 只限制新生成的token数量
        temperature=TEMPERATURE,
    )

    return HuggingFacePipeline(pipeline=pipe)

def main():
    print("="*50)
    print("对话记忆功能演示")
    print("="*50 + "\n")

    # 加载模型
    llm = load_local_llm()

    # 创建对话记忆
    memory = ConversationBufferMemory()

    # 创建对话链
    conversation = ConversationChain(
        llm=llm,
        memory=memory,
        verbose=True
    )

    # 模拟多轮对话
    conversations = [
        "你好，我叫小明",
        "我喜欢研究人工智能",
        "你还记得我的名字吗？",
        "我喜欢研究什么？"
    ]

    print("开始多轮对话：\n")

    for user_input in conversations:
        print(f"用户：{user_input}")
        response = conversation.predict(input=user_input)
        print(f"助手：{response}\n")
        print("-"*50 + "\n")

    # 显示对话历史
    print("\n对话历史：")
    print(memory.buffer)

if __name__ == "__main__":
    main()
