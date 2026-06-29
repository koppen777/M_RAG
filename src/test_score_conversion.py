"""
测试脚本：验证分数转换是否正确
"""
import sys
sys.path.append('..')

# 模拟FAISS距离分数
faiss_distances = [0.5, 1.0, 2.0, 3.0, 5.0]

print("FAISS距离 -> 相似度转换测试")
print("=" * 50)
print(f"{'距离':<10} {'相似度 (1/(1+d))':<20} {'说明'}")
print("-" * 50)

for dist in faiss_distances:
    similarity = 1.0 / (1.0 + dist)
    print(f"{dist:<10.2f} {similarity:<20.4f} {'距离越小，相似度越高' if dist < 1 else ''}")

print("\n归一化测试")
print("=" * 50)

# 模拟相似度分数
similarities = [1.0 / (1.0 + d) for d in faiss_distances]
print(f"原始相似度: {[f'{s:.4f}' for s in similarities]}")

# Min-Max归一化
min_s, max_s = min(similarities), max(similarities)
normalized = [(s - min_s) / (max_s - min_s) for s in similarities]
print(f"归一化后:   {[f'{s:.4f}' for s in normalized]}")

print("\n混合检索权重测试")
print("=" * 50)
vector_weight = 0.6
bm25_weight = 0.4

vector_score = 0.8  # 归一化后的向量分数
bm25_score = 0.6    # 归一化后的BM25分数

hybrid_score = vector_score * vector_weight + bm25_score * bm25_weight
print(f"向量分数: {vector_score:.4f} (权重: {vector_weight})")
print(f"BM25分数: {bm25_score:.4f} (权重: {bm25_weight})")
print(f"混合分数: {hybrid_score:.4f}")
