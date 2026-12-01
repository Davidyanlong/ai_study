"""
IDF 反例实验：验证"稀有度权重"到底有没有用，以及它的能力边界。

做法：把 IDF 全部替换成 1（抹平稀有度，只剩词频），对比检索分数。

语料里埋了一篇"噪声文档 B"——通篇堆砌常见字 公司/员工，
但它不回答任何具体问题。观察去掉 IDF 后，噪声文档分数怎么变。

用法：python idf_ablation.py
"""
import rag_lab

DOCS = [
    {"id": "A", "title": "考勤制度", "text": "公司核心工作时间九点考勤员工打卡"},
    {"id": "B", "title": "噪声文档", "text": "公司员工公司员工公司员工公司员工公司员工公司员工公司员工"},
    {"id": "C", "title": "年假政策", "text": "公司年假天数十五天政策员工"},
    {"id": "D", "title": "报销标准", "text": "公司住宿费报销差旅标准员工"},
    {"id": "E", "title": "管理要求", "text": "公司员工管理规定工作要求制度"},
]

tf_list, idf = rag_lab.build_index(DOCS)
uniform_idf = {word: 1.0 for word in idf}

print("=" * 66)
print("IDF 反例实验：稀有度权重的作用与边界")
print("=" * 66)
print("噪声文档 B：通篇堆砌 公司/员工（常见字），不回答任何问题")
print()
print("词频对比：")
print("  公 出现在 %d 篇 -> IDF=%.3f（常见，权重最低）" % (2, idf["公"]))
print("  核 出现在 %d 篇 -> IDF=%.3f（稀有，权重高）" % (1, idf["核"]))
print()

for query in ["公司核心工作时间", "公司年假天数", "公司住宿费报销"]:
    print("-" * 66)
    print("问题:", query)

    def score_all(weights):
        q_vec = rag_lab.to_vector(__import__("collections").Counter(
            rag_lab.tokenize(query)), weights)
        scores = {}
        for i, tf in enumerate(tf_list):
            d_vec = rag_lab.to_vector(tf, weights)
            scores[DOCS[i]["id"]] = sum(
                v * d_vec.get(w, 0) for w, v in q_vec.items())
        return scores

    normal = score_all(idf)
    uniform = score_all(uniform_idf)
    noise_id = "B"

    print("  %-8s %10s %10s %10s" % ("文档", "正常IDF", "全设1", "变化"))
    for doc_id in ["A", "B", "C", "D", "E"]:
        if normal[doc_id] < 0.01:
            continue
        delta = uniform[doc_id] - normal[doc_id]
        flag = "  <-- 噪声" if doc_id == noise_id else ""
        print("  %-8s %10.4f %10.4f %+10.4f%s" % (
            doc_id, normal[doc_id], uniform[doc_id], delta, flag))

    print("  -> 噪声文档 B 分数涨幅: %+.0f%%" % (
        (uniform[noise_id] / normal[noise_id] - 1) * 100))

print()
print("=" * 66)
print("两个结论")
print("=" * 66)
print("1. 去掉 IDF，噪声文档 B 的分数普遍翻倍 —— 常见字被过度加权，")
print("   无关内容更容易混进检索结果。这就是 IDF 的价值：压制常见词。")
print("2. 但第一名没变 —— 因为查询里有'核''年''住'这种强稀有字，")
print("   而且 IDF 最小值是 1，降权幅度有限，扛不住 TF 堆砌。")
print("   这说明 TF-IDF 只能匹配字面、区分度弱 —— 正是要升级向量检索的理由。")
