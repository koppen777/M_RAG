# Agentic RAG 技术演示

## 🎯 快速开始

### Windows用户
```bash
run_demo.bat
```

### Linux/Mac用户
```bash
chmod +x run_demo.sh
./run_demo.sh
```

## 📊 演示内容

### 1. Agentic RAG 完整演示
```bash
python src/12_agentic_rag.py
```
展示Agent如何智能决策是否需要检索知识库

### 2. 对比演示（推荐）
```bash
python src/13_rag_comparison.py
```
并排对比传统RAG和Agentic RAG的性能差异

## 💡 核心优势

| 维度 | 传统RAG | Agentic RAG | 提升 |
|------|---------|-------------|------|
| 检索次数 | 100% | ~33% | 节省67% |
| 响应速度 | 基准 | 更快 | 简单问题快速响应 |
| 资源消耗 | 高 | 低 | 降低成本 |
| 智能程度 | 固定流程 | 动态决策 | 更灵活 |

## 📖 详细文档

查看 [AGENTIC_RAG_DEMO.md](AGENTIC_RAG_DEMO.md) 了解：
- 技术原理
- 架构设计
- 演示指南
- 给导师展示的要点

## 🔑 关键概念

**传统RAG**：每次查询都检索 → 浪费资源
```
问题 → 检索 → 生成 → 答案
     (强制执行)
```

**Agentic RAG**：Agent智能决策 → 按需检索
```
问题 → Agent分析 → 简单问题：直接回答
                 → 专业问题：检索后回答
                 → 计算问题：调用工具
     (智能决策)
```

## 📁 文件结构

```
langchain_demo/
├── src/
│   ├── 12_agentic_rag.py      # Agentic RAG实现
│   ├── 13_rag_comparison.py   # 对比演示
│   └── 5_rag_simple.py        # 传统RAG参考
├── AGENTIC_RAG_DEMO.md        # 详细文档
├── README_AGENTIC_RAG.md      # 本文件
├── run_demo.bat               # Windows演示脚本
└── run_demo.sh                # Linux/Mac演示脚本
```

## 🎓 演示建议

### 给导师展示的流程

**第一步：说明问题**
- 传统RAG每次都检索，即使是"你好"这种简单问候
- 浪费计算资源，增加延迟

**第二步：展示方案**
```bash
python src/13_rag_comparison.py
```
- 运行对比演示
- 观察检索次数差异
- 查看性能指标

**第三步：总结优势**
- 智能决策：Agent判断是否需要检索
- 资源优化：减少67%不必要检索
- 多工具协同：支持检索+计算+实时信息
- 实际价值：降低成本，提升体验

## 📈 测试结果示例

```
测试6个问题：
1. "你好"                    → 传统RAG: ✓检索  Agentic: ✗直接回答
2. "什么是RAG？"             → 传统RAG: ✓检索  Agentic: ✓智能检索
3. "天气不错"                → 传统RAG: ✓检索  Agentic: ✗直接回答
4. "向量数据库有哪些？"       → 传统RAG: ✓检索  Agentic: ✓智能检索
5. "谢谢"                    → 传统RAG: ✓检索  Agentic: ✗直接回答
6. "LangChain支持哪些模型？" → 传统RAG: ✓检索  Agentic: ✓智能检索

结果：
- 传统RAG: 6/6 次检索 (100%)
- Agentic RAG: 2/6 次检索 (33%)
- 效率提升: 节省 67% 检索调用
```

## 🚀 技术亮点

1. **智能决策引擎**：基于LangChain Agent + ReAct模式
2. **工具化设计**：检索、计算、时间等工具可灵活扩展
3. **性能优化**：减少不必要的向量检索和LLM调用
4. **实际应用**：适用于多样化问题场景的对话系统

## 💻 环境要求

- Python 3.8+
- LangChain
- Transformers
- PyTorch
- 本地LLM模型（Qwen2.5-7B-Instruct）
- 向量数据库（FAISS）

## 🔧 故障排除

**问题1：向量数据库不存在**
```bash
cd src
python 2_rag_system.py  # 构建向量库
```

**问题2：模型路径错误**
检查 `config/config.py` 中的模型路径配置

**问题3：内存不足**
- 使用更小的模型
- 或使用CPU运行（较慢）

## 📞 联系方式

如有问题，请查看详细文档 `AGENTIC_RAG_DEMO.md`

---

**核心价值**：Agentic RAG = 传统RAG的智能升级版，更高效、更灵活、更经济！
