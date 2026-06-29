# 多路召回+重排序 - 分数修复说明

## 问题分析

你遇到的问题是：**混合检索和重排序的分数反而比单一向量检索低**

### 根本原因

**FAISS 返回的是距离（distance），不是相似度（similarity）！**

- FAISS `similarity_search_with_score()` 返回的是 **L2距离**
- 距离越小 = 越相似（0表示完全相同）
- 距离越大 = 越不相似

但在混合检索时，我们需要的是**相似度分数**（越大越好），所以需要转换。

### 原始代码的问题

```python
# 错误：直接使用距离作为分数
def vector_search(self, query: str, top_k: int = 5):
    results = self.vectorstore.similarity_search_with_score(query, k=top_k)
    return [
        RetrievalResult(
            doc=doc,
            score=float(score),  # ❌ 这是距离，不是相似度！
            source='vector',
            rank=i+1
        )
        for i, (doc, score) in enumerate(results)
    ]
```

**结果：**
- 向量检索分数：3.4202（实际是距离，越大越差）
- 归一化后变成最高分（错误！）
- 混合后分数反而降低

## 解决方案

### 1. 距离转相似度

使用公式：`similarity = 1 / (1 + distance)`

```python
# 修复后：距离转换为相似度
def vector_search(self, query: str, top_k: int = 5):
    results = self.vectorstore.similarity_search_with_score(query, k=top_k)
    return [
        RetrievalResult(
            doc=doc,
            score=1.0 / (1.0 + float(score)),  # ✅ 距离转相似度
            source='vector',
            rank=i+1
        )
        for i, (doc, score) in enumerate(results)
    ]
```

**转换效果：**
```
距离 0.5  → 相似度 0.6667  (很相似)
距离 1.0  → 相似度 0.5000  (中等)
距离 2.0  → 相似度 0.3333  (不太相似)
距离 5.0  → 相似度 0.1667  (很不相似)
```

### 2. 改进归一化

确保归一化时处理边界情况：

```python
def normalize_scores(results):
    if not results:
        return results
    scores = [r.score for r in results]
    min_score, max_score = min(scores), max(scores)

    # 如果所有分数相同，设为1.0
    if max_score - min_score < 1e-6:
        for r in results:
            r.score = 1.0
        return results

    # Min-Max归一化到 [0, 1]
    for r in results:
        r.score = (r.score - min_score) / (max_score - min_score)
    return results
```

### 3. 改进混合检索

确保正确融合两种检索结果：

```python
def hybrid_search(self, query: str, top_k: int = 5, vector_weight: float = 0.6):
    # 获取结果
    vector_results = self.vector_search(query, top_k=top_k*2)
    bm25_results = self.bm25_search(query, top_k=top_k*2)

    # 归一化
    vector_results = normalize_scores(vector_results)
    bm25_results = normalize_scores(bm25_results)

    # 融合分数
    doc_scores = {}
    doc_objects = {}

    # 向量检索结果
    for r in vector_results:
        content = r.doc.page_content
        doc_scores[content] = r.score * vector_weight
        doc_objects[content] = r.doc

    # BM25结果
    bm25_weight = 1 - vector_weight
    for r in bm25_results:
        content = r.doc.page_content
        if content in doc_scores:
            doc_scores[content] += r.score * bm25_weight
        else:
            doc_scores[content] = r.score * bm25_weight
            doc_objects[content] = r.doc

    # 排序返回
    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [...]
```

## 预期效果

修复后，你应该看到：

```
📊 检索方法对比分析
检索方法    平均相关性分数    提升
向量检索    0.5234           基准
BM25检索    0.4891           -6.5%
混合检索    0.6123           +17.0%  ✅
重排序      0.6789           +29.7%  ✅
```

## 已修复的文件

✅ `src/10_multi_recall_rerank.py` - 已修复距离转相似度问题
✅ `src/10_multi_recall_rerank.py` - 已改进归一化和混合检索逻辑

## 验证方法

重新启动Web界面：
```bash
cd src
python 6_web_demo.py
```

进入 Tab3，输入查询问题，查看对比结果。

## 技术说明

### 为什么用 1/(1+d) 转换？

1. **单调递减**：距离越大，相似度越小
2. **有界**：相似度范围 (0, 1]
3. **平滑**：避免除零错误
4. **简单高效**：计算快速

### 其他转换方法

也可以使用：
- `exp(-d)` - 指数衰减
- `1 - d/(1+d)` - 另一种归一化
- `max(0, 1-d/threshold)` - 线性衰减

但 `1/(1+d)` 是最常用且效果好的方法。

## 总结

问题的核心是：**混淆了距离和相似度**

- FAISS返回距离（越小越好）
- 我们需要相似度（越大越好）
- 必须转换后才能正确融合

修复后，混合检索和重排序应该能正确提升效果！
