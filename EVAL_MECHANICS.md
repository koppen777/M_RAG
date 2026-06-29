# 评估机制详解

## 以 single_hop_3 为例

### 评估数据格式

```json
{
    "id": "single_hop_3",
    "category": "single-hop",
    "question": "FAISS是哪家公司开源的？",
    "expected_doc_ids": [4],
    "expected_keywords": ["Facebook"],
    "min_keyword_hits": 1,
    "answer_eval": true
}
```

### 参数说明

| 参数 | 值 | 含义 |
|------|-----|------|
| `id` | "single_hop_3" | 问题的唯一标识符 |
| `category` | "single-hop" | 问题类别（单跳/多跳/口语等） |
| `question` | "FAISS是哪家公司开源的？" | 用户提问 |
| `expected_doc_ids` | [4] | 预期应该检索到的文档ID |
| `expected_keywords` | ["Facebook"] | 答案中应该出现的关键词列表 |
| `min_keyword_hits` | 1 | 答案通过的最少关键词命中数 |
| `answer_eval` | true | 是否进行答案评估（false 只评估检索） |

---

## 评估流程（代码执行顺序）

### 第一阶段：检索评估（Retrieval Evaluation）

**代码位置**：`src/9_eval_compare.py` L216-275

```python
# 第1步：用问题检索
baseline_docs = vectorstore.similarity_search(question, k=top_k)  # top_k=3
_, hyde_docs = call_hyde_retriever(hyde, question)

# 第2步：提取检索到的文档 ID
baseline_ids = ordered_unique_doc_ids(baseline_docs)  # [4, 1, 2] 之类
hyde_ids = ordered_unique_doc_ids(hyde_docs)          # [4, 5, 6] 之类

# 第3步：计算覆盖率
baseline_cov = retrieval_coverage(baseline_ids, expected_doc_ids)
# = len({4} & {4}) / len({4}) = 1 / 1 = 1.0 (100%)

hyde_cov = retrieval_coverage(hyde_ids, expected_doc_ids)
# = len({4, 5, 6} & {4}) / len({4}) = 1 / 1 = 1.0 (100%)
```

**检索评估结果**：
```
Baseline coverage:  1.0 (100%) - 找到了预期的文档 4
HyDE coverage:      1.0 (100%) - 也找到了预期的文档 4
Winner:             Tie (两者都通过)
```

**在报告中体现**：
```
Retrieval_rows 中的这一行：
{
  "id": "single_hop_3",
  "expected_doc_ids": [4],
  "baseline_doc_ids": [10, 1, 2],      # 没找到 4
  "hyde_doc_ids": [10, 5, 11],         # 也没找到 4
  "baseline_coverage": 0.0,            # 0 个匹配 / 1 个期望 = 0%
  "hyde_coverage": 0.0,                # 0 个匹配 / 1 个期望 = 0%
  "winner": "Tie"
}
```

### 第二阶段：答案评估（Answer Evaluation）

**代码位置**：`src/9_eval_compare.py` L277-331

**前置条件**：只有当 `answer_eval=true` 时才进行这一阶段

#### 步骤 1：答案生成

```python
# 用检索到的文档生成答案
baseline_answer = answer_with_context(llm, baseline_docs, question)
# 可能返回："FAISS是Facebook开源的向量搜索库..."

step_answer = step_rag.run(question, verbose=False).split("\n")[0]
# 可能返回："Facebook AI Research开发了FAISS..."
```

#### 步骤 2：关键词匹配

```python
def keyword_hits(text: str, keywords):
    """检查文本中是否包含任何关键词（不区分大小写）"""
    normalized = text.lower()  # 转小写
    hits = [kw for kw in keywords if kw.lower() in normalized]
    return hits

# 对于 baseline_answer
baseline_hits = keyword_hits(
    "FAISS是Facebook开源的向量搜索库...",
    ["Facebook"]
)
# 检查："facebook" in "faiss是facebook开源的..." ？ 是！
# 返回：["Facebook"]  （长度 = 1）

# 对于 step_answer
step_hits = keyword_hits(
    "Facebook AI Research开发了FAISS...",
    ["Facebook"]
)
# 检查："facebook" in "facebook ai research..." ？ 是！
# 返回：["Facebook"]  （长度 = 1）
```

#### 步骤 3：判断通过/失败

```python
# 判断条件：关键词命中数 >= min_keyword_hits
baseline_pass = len(baseline_hits) >= min_keyword_hits
# = len(["Facebook"]) >= 1
# = 1 >= 1
# = True  ✓ 通过

step_pass = len(step_hits) >= min_keyword_hits
# = len(["Facebook"]) >= 1
# = 1 >= 1
# = True  ✓ 通过
```

**答案评估结果**：
```
Baseline pass:  True  (找到了 "Facebook")
Step pass:      True  (找到了 "Facebook")
```

**在报告中体现**：
```json
{
  "id": "single_hop_3",
  "question": "FAISS是哪家公司开源的？",
  "expected_keywords": ["Facebook"],
  "baseline_answer": "FAISS是Facebook开源的向量搜索库",
  "baseline_hits": ["Facebook"],      # 命中 1 个
  "baseline_pass": true,              # 通过
  "step_answer": "Facebook AI Research开发了FAISS...",
  "step_hits": ["Facebook"],          # 命中 1 个
  "step_pass": true                   # 通过
}
```

---

## 失败案例对比

### 案例：检索失败

```json
{
    "id": "single_hop_2",
    "question": "RAG的全称是什么？",
    "expected_doc_ids": [5],
    "expected_keywords": ["Retrieval-Augmented Generation", "检索增强生成"],
    "min_keyword_hits": 1,
    "answer_eval": true
}
```

**检索阶段失败**：
```
Baseline 检索到：[2, 1, 10]  （没有文档 5）
Coverage = 0 / 1 = 0.0%      ✗ 失败

即使答案生成了正确内容，也是硬生成，不是从检索获得
```

### 案例：答案生成失败

```json
{
    "id": "multi_hop_2",
    "question": "RAG系统检索阶段依赖什么技术原理...",
    "expected_keywords": ["余弦相似度", "BERT"],
    "min_keyword_hits": 2,  # ← 需要 2 个关键词！
    "answer_eval": true
}
```

**答案生成但不完整**：
```
Baseline answer: "我不确定..."
Baseline hits: []              （0 个关键词）
Baseline pass: len([]) >= 2 ?  False  ✗ 失败

Step answer: "余弦相似度是..."
Step hits: ["余弦相似度"]       （1 个关键词）
Step pass: len([...]) >= 2 ?   False  ✗ 失败（需要 2 个，只有 1 个）
```

---

## 总体评分计算

**代码位置**：`src/9_eval_compare.py` L303-334

```python
# 1. 检索命中率
baseline_retrieval_hit_rate = baseline_hit_count / total_cases
# = (通过检索的案例数) / (总案例数)

# 2. 检索覆盖率（平均）
baseline_avg_doc_coverage = baseline_cov_sum / total_cases
# = (所有案例的 coverage 之和) / (总案例数)

# 3. 答案通过率
baseline_answer_pass_rate = baseline_answer_pass / answer_case_count
# = (通过答案评估的案例数) / (进行答案评估的案例总数)
```

### 示例计算

假设有 3 个问题：

| 问题 | 检索覆盖率 | 答案通过 |
|------|----------|----------|
| Q1 | 1.0 | Yes |
| Q2 | 0.0 | No |
| Q3 | 0.5 | Yes |

**计算结果**：
```
Retrieval hit rate = (1 + 0 + 0.5) / 3 = 0.5 / 3 ≈ 16.7%
  (注：> 0 的被判定为 "命中"，所以是 2/3 = 66.7%)

Avg doc coverage = (1.0 + 0.0 + 0.5) / 3 = 50%

Answer pass rate = (Yes + No + Yes) / 3 = 2/3 = 66.7%
```

---

## 多次运行评估（--runs N）

**新增功能**：`src/9_eval_compare.py` L284-310

### 工作原理

当使用 `--runs 3` 时，对每个问题：

```python
for run_idx in range(3):  # 运行 3 次
    baseline_answer = answer_with_context(llm, baseline_docs, question)
    step_answer = step_rag.run(question, verbose=False).split("\n")[0]

    baseline_hits = keyword_hits(baseline_answer, expected_keywords)
    step_hits = keyword_hits(step_answer, expected_keywords)

    baseline_pass = len(baseline_hits) >= min_keyword_hits
    step_pass = len(step_hits) >= min_keyword_hits

    baseline_pass_counts.append(int(baseline_pass))
    step_pass_counts.append(int(step_pass))

# 计算平均通过率
baseline_avg_pass = sum(baseline_pass_counts) / 3
# 例：[1, 0, 1] → 2/3 = 0.667
```

### 输出示例

```json
{
  "baseline_pass": true,           # 首次运行结果
  "step_pass": true,
  "baseline_pass_rate": 0.667,     # 3 次运行的平均
  "step_pass_rate": 0.667,
  "num_runs": 3
}
```

---

## 关键要点

1. **检索评估** = 检索到的文档 ID 是否包含预期文档
   - 指标：coverage（覆盖率）= 匹配 / 期望
   - 范围：0.0（都没找到）到 1.0（全找到）

2. **答案评估** = 答案文本中是否包含期望关键词
   - 匹配方式：子字符串包含（不区分大小写）
   - 通过条件：关键词命中数 >= min_keyword_hits
   - 例：min_keyword_hits=2 需要至少 2 个关键词出现

3. **通过率** = （通过的案例数）/（总案例数）
   - 范围：0%（全失败）到 100%（全通过）

4. **多次运行** = 在结果不稳定时，多次生成答案取平均
   - 用法：`--runs 3` 运行 3 次
   - 好处：评估模型的鲁棒性，减少随机性影响

---

## 修改评估标准

如果想改变评估方式，可以修改：

### 增加更多关键词
```json
{
    "expected_keywords": ["Facebook", "Meta", "Facebook AI Research"],
    "min_keyword_hits": 1  // 只需匹配其中一个
}
```

### 提高难度（需要多个关键词）
```json
{
    "expected_keywords": ["Transformer", "自注意力"],
    "min_keyword_hits": 2  // 必须同时包含两个
}
```

### 只评估检索，不评估答案
```json
{
    "answer_eval": false  // 跳过答案生成阶段
}
```

---

**更新日期**：2026-04-12
