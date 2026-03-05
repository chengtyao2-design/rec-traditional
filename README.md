# KDD Cup 2023 多语言购物 Session 推荐系统 — 技术文档详解

> **项目定位**：KDD Cup 2023 Amazon 多语言购物 Session 推荐比赛 Task 1 解决方案  
> **核心任务**：给定用户浏览历史（session 中的 prev_items），预测下一个购买的商品（next_item）  
> **技术路线**：多路召回 → 特征工程 → LightGBM LambdaRank 精排 → RRF 模型融合  
> **目标市场**：DE（德国）、JP（日本）、UK（英国）

---

## 目录

- [一、项目整体架构](#一项目整体架构)
- [二、数据预处理（Preprocess）](#二数据预处理preprocess)
- [三、多路候选召回（Candidates Generation）](#三多路候选召回candidates-generation)
  - [3.1 共现矩阵召回（Co-Visit Matrix）](#31-共现矩阵召回co-visit-matrix)
  - [3.2 Item2Vec 向量召回](#32-item2vec-向量召回)
  - [3.3 隐式矩阵分解召回（iMF / ALS）](#33-隐式矩阵分解召回imf--als)
  - [3.4 BPR 贝叶斯排序召回](#34-bpr-贝叶斯排序召回)
  - [3.5 ProNE 图嵌入召回](#35-prone-图嵌入召回)
  - [3.6 相似商品召回（TF-IDF）](#36-相似商品召回tf-idf)
- [四、特征工程（Feature Generation）](#四特征工程feature-generation)
- [五、排序模型（Ranking）](#五排序模型ranking)
- [六、模型融合（Ensemble）](#六模型融合ensemble)
- [七、完整数据流与执行顺序](#七完整数据流与执行顺序)
- [八、超参数总表](#八超参数总表)
- [九、业界技术对标与演进](#九业界技术对标与演进)
- [十、项目增强方向](#十项目增强方向)

---

## 一、项目整体架构

### 1.1 系统流水线

```
原始数据 (data/raw/)
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│  Stage 1: 数据预处理 (preprocess/)                           │
│  products_train.csv → product_04.parquet（价格清洗+汇率转换） │
│  sessions_train.csv → train_task1.parquet（Session 解析）     │
└──────────────────────────┬──────────────────────────────────┘
                           │
    ┌──────────────────────┼──────────────────────┐
    ▼                      ▼                      ▼
┌─────────┐        ┌─────────────┐        ┌─────────────┐
│ Stage 2  │        │  Stage 3    │        │  Stage 3    │
│ 多路召回  │        │ Session特征  │        │ Product特征  │
│ ×10通道  │        │ (17维)      │        │ (22维)      │
└────┬────┘        └──────┬──────┘        └──────┬──────┘
     │                    │                      │
     └────────────────────┼──────────────────────┘
                          ▼
              ┌──────────────────────┐
              │ Stage 4: 数据拼接     │
              │ exp115_process_data  │
              │ 10路候选 + 特征 + 标签│
              │ → 120维特征/候选对    │
              └──────────┬───────────┘
                         ▼
              ┌──────────────────────┐
              │ Stage 5: LightGBM    │
              │ LambdaRank 精排      │
              │ ×4实验 ×3折          │
              └──────────┬───────────┘
                         ▼
              ┌──────────────────────┐
              │ Stage 6: RRF 融合    │
              │ 4模型排名加权融合     │
              │ → Top-100 最终提交   │
              └──────────────────────┘
```

### 1.2 技术栈

| 组件 | 技术选型 |
|------|---------|
| 数据处理 | **Polars**（主力）+ Pandas |
| 向量学习 | Gensim Word2Vec、implicit（ALS/BPR） |
| 图嵌入 | ProNE（自实现）+ NetworkX + Annoy |
| 文本相似 | scikit-learn TF-IDF + 余弦相似度 |
| 排序模型 | **LightGBM LambdaRank** |
| 向量计算 | NumPy + Numba（@njit 加速） |
| 运行环境 | Google Colab + 本地 |

### 1.3 数据规模

| 数据 | 说明 |
|------|------|
| products_train.csv | 商品表，含 id, locale, title, price, brand, color, size, model, material, author, desc |
| sessions_train.csv | 训练集 Session，含 session_id, prev_items（变长列表）, next_item, locale |
| sessions_test_task1.csv | 测试集 Session（无 next_item） |
| 市场分布 | DE（德国）、JP（日本）、UK（英国） |

---

## 二、数据预处理（Preprocess）

### 2.1 商品预处理链

```
product_train.csv
    ↓ preprocess_common_01.ipynb（异常价格清洗：40000000.07 → null）
product.parquet
    ↓ preprocess_common_03.ipynb（计算 available_locales：同一商品可售卖的市场列表）
product_03.parquet
    ↓ preprocess_common_04.ipynb（日元统一转换：price_JP / 140 → 欧元）
product_04.parquet ← 最终版本，供后续所有模块使用
```

**核心代码**：

```python
# 异常价格处理 (preprocess_common_01)
product = product.with_columns(
    pl.when(product['price'] == 40000000.07).then(None)
      .otherwise(product['price']).alias("price")
)

# 日元汇率转换 (preprocess_common_04)
EURJPY = 140
product = product.with_columns(
    pl.when(pl.col("locale") == "JP")
      .then(pl.col("price") / EURJPY)
      .otherwise(pl.col("price"))
      .alias("price")
)
```

### 2.2 Session 预处理

```
sessions_train.csv / sessions_test_task1_*.csv
    ↓ preprocess_task1_02.ipynb（解析 prev_items 字符串 → 列表，分配唯一 session_id）
train_task1.parquet / test_task1_phase1.parquet / test_task1_phase2.parquet
```

**核心代码**：

```python
# 字符串列表解析
def str2list(s):
    s = s.replace("[", "").replace("]", "").replace("'", "")
        .replace("\n", " ").replace("\r", " ")
    s = s.split()
    return s

# Session ID 格式："train_0", "test_phase1_0", "test_phase2_0" ...
# 按 locale 过滤为 DE, UK, JP
```

### 2.3 跨任务数据复用

Task2（FR/ES/IT）和 Task3 的 session 数据也被预处理，作为 Task1 共现矩阵的**补充训练数据**，扩大统计量：

```python
train1 = pl.read_parquet("train_task1.parquet")
train2 = pl.read_parquet("train_task2.parquet")
train1 = train1.with_columns(
    (pl.col("session_id") + "_from_task1").alias("session_id")  # 防ID冲突
)
train = pl.concat([train1, train2])
```

---

## 三、多路候选召回（Candidates Generation）

本项目采用 **10 路召回**，覆盖 5 种算法类型：

| # | 召回通道 | 算法类型 | join_key | TOP_N | 输出特征 |
|---|---------|---------|----------|-------|---------|
| 1 | covisit_matrix_25 | 共现矩阵 | item | 200 | co_visit_weight, co_visit_rank |
| 2 | covisit_matrix_30 | 共现矩阵+Lift | item | 200 | lift, lift_rank |
| 3 | covisit_matrix_29 | 连续窗口=1 | item | 100 | consective_1_weight, consective_1_rank |
| 4 | covisit_matrix_27 | 连续窗口=3 | item | 100 | consective_3_weight, consective_3_rank |
| 5 | covisit_matrix_28 | 连续窗口=5 | item | 100 | consective_5_weight, consective_5_rank |
| 6 | similar_products_13 | TF-IDF 文本相似 | item | 200 | similarity_score, similarity_rank |
| 7 | similar_products_19 | TF-IDF/BERT | item | 200 | bert_distance, bert_rank |
| 8 | bpr_01 | BPR 矩阵分解 | session | 50 | bpr_score, bpr_rank |
| 9 | imf_15 | ALS 矩阵分解 | session | 200 | imf_score, imf_rank |
| 10 | proNE_03 | ProNE 图嵌入 | item | 25 | prone_distance, prone_rank |

> **item 级 vs session 级**：item 级召回根据 session 最后 1/2/3 个商品分别查找候选；session 级召回直接按 session_id 查找。

### 3.1 共现矩阵召回（Co-Visit Matrix）

#### 3.1.1 算法原理

统计同一 session 内商品对的加权共现频次。核心假设：**用户依次浏览的商品之间存在转移关系，相邻越近的商品关联越强。**

#### 3.1.2 算法流程

```
Step 1: Session 展开 — explode(prev_items) + 添加 sequence_num
Step 2: Self-Join — 同 session 内商品两两配对
Step 3: 位置差 diff = seq_right - seq_left，过滤 |diff| ≤ window
Step 4: 按位置差查表分配权重
Step 5: 聚合求和 → 共现矩阵
Step 6: (v30) Lift 归一化 —— 消除热门商品偏差
Step 7: 按 locale 过滤 + 取 Top-N
```

#### 3.1.3 关键超参数

```python
# covisit_matrix_30.ipynb
TOP_N = 200
WINDOW_N = 10
WEIGHTS = {
    -10:0.01, -9:0.01, -8:0.01, -7:0.01, -6:0.01,
    -5:0.05, -4:0.05, -3:0.1, -2:0.25, -1:0.5,
    1:3, 2:0.5, 3:0.25, 4:0.1, 5:0.05,
    6:0.01, 7:0.01, 8:0.01, 9:0.01, 10:0.01
}
```

> **权重设计直觉**：`diff=+1`（正向紧邻，即 A 之后立刻浏览了 B）权重 3.0 为最大值，因为这代表最强的转移意图。

#### 3.1.4 版本差异

| 版本 | 特点 | 窗口 | 归一化 |
|------|------|------|--------|
| v25 | 双向窗口 + 位置权重衰减 | 10 | 无 |
| v27 | 单向连续 3 步 | 3 | 无 |
| v28 | 单向连续 5 步 | 5 | 无 |
| v29 | 单向连续 1 步（转移概率） | 1 | 无 |
| v30 | 双向窗口 + **Lift 归一化** | 10 | lift = weight / √(count_i × count_j) |

#### 3.1.5 Lift 公式

$$\text{lift}(i, j) = \frac{\text{co\_visit\_weight}(i, j)}{\sqrt{\text{count}(i)} \cdot \sqrt{\text{count}(j)}}$$

作用：抑制热门商品对共现矩阵的主导效应。等价于 ItemCF 的余弦相似度归一化。

#### 3.1.6 业界对标

| 本项目方法 | 业界演进版本 |
|-----------|------------|
| 共现频次 | 最基础的 ItemCF |
| 带位置权重的共现 | Session-based ItemCF |
| Lift 归一化 | 余弦归一化 / Jaccard |
| —— | **Swing**（阿里 2020，惩罚重叠用户群） |
| —— | **SimHash + 倒排索引**（大规模工程优化） |

---

### 3.2 Item2Vec 向量召回

#### 3.2.1 算法原理

将 NLP 中的 Word2Vec **迁移到推荐场景**：session 中的商品序列 ≈ 句子中的单词序列。通过 Skip-gram + 负采样学习商品嵌入向量。

**核心目标函数**：

$$L = -\sum_{(c, t) \in D^+} \log \sigma(\mathbf{v}'_t \cdot \mathbf{v}_c) - \sum_{(c, t) \in D^-} \log \sigma(-\mathbf{v}'_t \cdot \mathbf{v}_c)$$

其中 $D^+$ 是正样本对（上下文窗口内），$D^-$ 是负采样对。

#### 3.2.2 关键超参数

```python
# item2vec_05_for_train.ipynb
Word2Vec(
    sentences=session_sequences,  # 每个 session 的商品列表
    vector_size=128,   # 嵌入维度
    epochs=25,         # 训练轮数
    min_count=1,       # 不过滤低频商品
    sg=1,              # Skip-gram（非 CBOW）
    negative=5,        # 每正样本配 5 个负样本
    window=5,          # 上下文窗口大小
    sample=1e-3,       # 高频商品下采样
    workers=8,
    seed=42,
)
TOP_N = 25  # 近邻检索 Top-K
```

#### 3.2.3 设计要点

- **分 locale 独立训练**：DE/JP/UK 各一个模型，避免跨市场行为干扰
- **Skip-gram > CBOW**：对长尾商品表示更好（推荐场景商品服从幂律分布）
- **近邻检索**：`wv.most_similar(item, topn=25)` → 余弦相似度 Top-25

#### 3.2.4 模型输出文件

```
models/task1/item2vec_{locale}_05_for_train_or_eval.model     # 模型元数据
models/task1/item2vec_{locale}_05_for_train_or_eval.model.wv.vectors.npy  # 商品向量 [N, 128]
models/task1/item2vec_{locale}_05_for_train_or_eval.model.syn1neg.npy     # 负采样输出向量
```

---

### 3.3 隐式矩阵分解召回（iMF / ALS）

#### 3.3.1 算法原理

来自 Hu et al., 2008 *"Collaborative Filtering for Implicit Feedback Datasets"*。

将 session-item 交互矩阵 $R$ 分解为：$R \approx P \times Q^T$

引入**置信度机制**处理隐式反馈：

$$\min_{P, Q} \sum_{i,j} c_{ij}(p_{ij} - \mathbf{p}_i^T \mathbf{q}_j)^2 + \lambda(||\mathbf{P}||^2 + ||\mathbf{Q}||^2)$$

其中 $c_{ij} = 1 + \alpha \cdot r_{ij}$（有交互时置信度高，无交互时置信度=1）。

使用 **ALS（交替最小二乘法）** 求解——固定一方解析求解另一方，交替迭代。

#### 3.3.2 关键超参数

```python
# imf_15_JP.ipynb
implicit.als.AlternatingLeastSquares(
    factors=64,       # 隐向量维度
    alpha=50000,      # 置信度系数（极大值，强化正样本信号）
    iterations=15,    # ALS 迭代次数
    regularization=0.01,  # L2 正则化
    calculate_training_loss=True,
    random_state=42,
)
TOP_N = 200
```

> **α=50000 极大值的含义**：`confidence = 1 + 50000 × interaction`。有交互的位置置信度 50001，无交互仅 1——模型极度重视已知交互信号。

#### 3.3.3 核心代码

```python
def train_and_generate_candidates(df):
    # 1. 构建稀疏交互矩阵 (session × item)
    matrix = lil_matrix((n_sessions, n_items))
    for _, row in df.iterrows():
        matrix[user_id2index[row["session_id"]], item_id2index[row["prev_items"]]] = 1.0
    matrix = matrix.tocsr()

    # 2. ALS 训练
    model = implicit.als.AlternatingLeastSquares(...)
    model.fit(matrix)

    # 3. 为每个 session 推荐 Top-200
    for user_id, user_index in user_id2index.items():
        item_indexes, scores = model.recommend(
            user_index, matrix[user_index], N=TOP_N,
            filter_already_liked_items=True  # 过滤已浏览商品
        )
```

---

### 3.4 BPR 贝叶斯排序召回

#### 3.4.1 算法原理

来自 Rendle et al., 2009。**不预测绝对分数，而是学习成对排序**：

$$L_{BPR} = -\sum_{(u,i,j)} \ln \sigma(\hat{r}_{ui} - \hat{r}_{uj}) + \lambda ||\Theta||^2$$

对每个三元组 $(session, 正样本商品, 负样本商品)$，要求正样本分数高于负样本。

#### 3.4.2 关键超参数

```python
# bpr_01_DE.ipynb
implicit.bpr.BayesianPersonalizedRanking(
    factors=50,          # 隐向量维度
    regularization=0.01, # L2 正则化
    iterations=500,      # SGD 迭代次数
    random_state=42,
)
TOP_N = 50
```

#### 3.4.3 iMF vs BPR 对比

| 维度 | iMF (ALS) | BPR |
|------|-----------|-----|
| 优化目标 | Pointwise（逐点预测误差） | Pairwise（成对排序） |
| 损失函数 | 加权均方误差 | BPR Loss（sigmoid of score diff） |
| 求解方法 | 交替最小二乘（解析解） | 随机梯度下降 |
| 隐向量维度 | 64 | 50 |
| TOP_N | 200 | 50 |
| 适合场景 | 交互次数有区分度 | 只有 0/1 交互 |

---

### 3.5 ProNE 图嵌入召回

#### 3.5.1 算法原理

来自 Zhang et al., 2019。将商品共现关系建模为图，通过**稀疏矩阵分解 + 谱传播**学习节点嵌入。

**两步算法**：
1. **Pre-factorization**：对归一化邻接矩阵做 Randomized SVD → 初始嵌入
2. **Chebyshev Gaussian Spectral Propagation**：基于 Chebyshev 多项式的谱域滤波 → 传播高阶邻居信号

$$\text{增强嵌入} = \text{filter}(\mathbf{L}) \times \text{初始嵌入}$$
$$\text{filter}(\mathbf{L}) \approx I + \mu_1\mathbf{L} + \mu_2\mathbf{L}^2 + \cdots$$

#### 3.5.2 关键超参数

```python
# proNE_task1_03.ipynb
EMB_DIM = 1024   # 嵌入维度（远高于其他方法）
N_EPOCH = 10     # 谱传播迭代步数
MU = 0.0         # 传播参数
THETA = 0.5      # 衰减系数
TOP_N = 25       # Annoy 近邻检索 Top-K
```

#### 3.5.3 近邻索引

使用 **Annoy**（Approximate Nearest Neighbors Oh Yeah）建立向量索引：

```python
from annoy import AnnoyIndex
index = AnnoyIndex(EMB_DIM, 'angular')  # angular distance = 1 - cosine_sim
for i in range(n_items):
    index.add_item(i, embeddings[i])
index.build(50)  # 50 棵树
```

#### 3.5.4 ProNE 的独特价值

ProNE 是**唯一能捕获多跳（高阶）关联**的召回通道：

```
共现矩阵：只看直接共现（1 阶）
Item2Vec：窗口内共现（1-5 阶，弱）
矩阵分解：全局模式（隐式多阶）
ProNE：显式谱传播（1-10 阶，强）← 独特优势
```

---

### 3.6 相似商品召回（TF-IDF）

#### 3.6.1 算法原理

将商品的全部属性（title, brand, color, size, model, material, author, desc）**拼接为文本** → TF-IDF 向量化 → 余弦相似度检索。

#### 3.6.2 核心代码

```python
# similar_products_10_DE.ipynb
text_data = df["title"].fillna("") + " " + df["color"].fillna("") + " " + \
            df["size"].fillna("") + " " + df["model"].fillna("") + " " + \
            df["material"].fillna("") + " " + df["author"].fillna("") + " " + \
            df["brand"].fillna("") + " " + df["desc"].fillna("")

tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(text_data)

# 对每个商品计算与全部商品的余弦相似度，取 Top-200
similarity = cosine_similarity(tfidf_matrix, query_vec).flatten()
```

#### 3.6.3 设计巧妙之处

| 特性 | 说明 |
|------|------|
| **属性权重自动学习** | IDF 自动给稀有属性值（如具体型号）更高权重 |
| **缺失值自然处理** | `fillna("")` → 缺失属性不产生词 → 不影响相似度 |
| **跨属性匹配** | title 中的品牌名和 brand 字段拼接后成为同一个词，TF 翻倍 |
| **部分匹配** | "iPhone 14" 和 "iPhone 14 Pro" 共享 2 个词，有部分相似度 |

#### 3.6.4 独特价值：冷启动

相似商品召回是 **5 种算法中唯一不依赖用户行为数据** 的方法：

```
共现矩阵 / Item2Vec / 矩阵分解 / ProNE → 全部需要行为数据
TF-IDF 相似商品 → 只需要商品自身属性 → 新品冷启动的唯一解
```

---

## 四、特征工程（Feature Generation）

### 4.1 特征体系总览

最终排序模型使用 **约 120 维特征**，分为 5 大类：

| 类别 | 数量 | 前缀 | 来源 |
|------|------|------|------|
| 召回通道特征 | ~50 | 无统一前缀 | 10 路召回的 score + rank × last1/2/3 |
| Session 特征 | ~17 | S_ | session_feature_06.ipynb |
| Product 特征 | ~22 | P_ | product_feature_08.ipynb |
| 交叉特征 | ~26 | SP_ | exp115_process_data.ipynb |
| 嵌入相似度 | ~8 | 无统一前缀 | exp115_process_data.ipynb |

### 4.2 Session 特征（S_*）

| 特征 | 公式/逻辑 | 业务含义 |
|------|----------|---------|
| S_locale | LabelEncode(locale) | 市场编码 |
| S_session_length | count(prev_items) | 浏览深度 |
| S_nunique_item | nunique(prev_items) | 浏览广度 |
| S_nunique_brand | nunique(brand in session) | 品牌探索度 |
| S_ratio_repurchase | (length - nunique) / length | 重复浏览率 → 购买意愿强度 |
| S_ratio_unique_brand | nunique_brand / length | 品牌忠诚度 |
| S_mean/max/min/std_price | 统计量(price in session) | 消费水平与价格敏感度 |
| S_total_amount | sum(price) | 总浏览金额 |
| S_last_item_price | price of last item | 当前消费意图 |
| S_{attr}_not_null_count | count(attr is not null) | 品类推断（如 author>0 → 图书用户） |
| S_{attr}_last{1,2,3} | 最后 N 个商品的属性值 | 最近意图锚点 |

### 4.3 Product 特征（P_*）

| 特征 | 公式/逻辑 | 业务含义 |
|------|----------|---------|
| P_price | 商品价格（日元已转换） | 价格信号 |
| P_purchase_count | locale 内该商品在所有 session 中出现次数 | 商品热度 |
| P_purchase_count_global | 全 locale 出现次数 | 全局热度 |
| P_total_amount | price × purchase_count | 商品销售额 |
| P_brand_{mean/max/min/std}_price | 品牌内价格统计 | 品牌定位 |
| P_price_diff_to_avg_brand_price | price - brand_mean_price | 品牌内价格定位 |
| P_n_unique_locale | 商品上架的市场数 | 国际化程度 |
| P_is_{attr}_null | 属性是否缺失 | 信息完整度 |
| P_purchase_count_ratio_to_locale | count / locale_total | 市场内份额 |
| P_purchase_count_ratio_to_brand | count / brand_total | 品牌内份额 |

### 4.4 交叉特征（SP_*）—— 精排的灵魂

在 `exp115_process_data.ipynb` 中构建：

**价格匹配特征**：
```python
SP_price_diff_to_mean_price = P_price - S_mean_price    # 候选价格 vs 用户平均
SP_price_diff_to_last_price = P_price - S_last_item_price  # 候选价格 vs 最后浏览
SP_brand_price_diff_to_mean_price = P_brand_mean_price - S_mean_price
```

**属性匹配特征**：
```python
SP_same_brand_last1 = (P_brand == S_brand_last1) ? 1 : 0  # 候选品牌 == 最后浏览品牌？
SP_same_brand_last2 = (P_brand == S_brand_last2) ? 1 : 0
SP_same_brand_last3 = (P_brand == S_brand_last3) ? 1 : 0
SP_same_brand_sum = SP_same_brand_last1 + last2 + last3  # session 中同品牌总数
# ...同理 color, size, model, material, author
```

> **核心价值**：这些手工交叉特征等价于 DIN 模型中注意力层自动学到的 query-key 匹配信号。

### 4.5 嵌入相似度特征

在 `exp115_process_data.ipynb` 中**实时计算**（非预存）：

```python
@njit()
def calc_cos_sim(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
```

| 特征 | 计算方式 | 缺失值填充 |
|------|---------|-----------|
| imf_similarity | IMF user_factor · item_factor | 0 |
| bpr_similarity | BPR user_factor · item_factor | 0 |
| i2v_similarity_last{1,2,3} | Item2Vec(last_item) · Item2Vec(candidate) | -1 |
| graph_emb_similarity_last{1,2,3} | ProNE(last_item) · ProNE(candidate) | -1 |

> **与召回分数的区别**：召回分数只在"被该通道召回的候选"上有值；嵌入相似度对**所有候选**都能计算（即使不是通过该通道召回的），提供更完整的信息。

### 4.6 训练/推理数据差异

| | 训练版 (for_train_or_eval) | 推理版 (for_inference) |
|---|---|---|
| 训练集 prev_items | 原始（**不含** next_item） | 追加 next_item 到末尾 |
| 统计特征 | 基于不含答案的数据 | 基于全量已知数据 |
| 目的 | 避免数据泄露 | 最大化信息利用 |

---

## 五、排序模型（Ranking）

### 5.1 数据处理管线（exp115_process_data）

这是整个项目最复杂的模块，负责将 10 路召回候选 + 所有特征拼装成排序训练数据：

```
输入：
  ├── 10 路召回候选（parquet）
  ├── Session 特征（parquet）
  ├── Product 特征（parquet）
  ├── 各模型文件（用于实时计算嵌入相似度）
  └── 训练/测试集（parquet）

处理：
  1. generate_candidates()
     ├── item 级候选：session 的 last_{1,2,3} item × 8 个 item 矩阵 = 24 轮 join
     ├── session 级候选：session_id × 2 个 session 矩阵 = 2 轮 join
     └── 合并去重 → 每 session 约 200-500 候选
  2. add_label()：candidate == next_item ? 1 : 0
  3. filter_null()：去除全空候选
  4. filter_session_not_include_positive()：丢弃无正样本的 session
  5. negative_sample(fraction=0.1)：10% 负采样
  6. add_features()：
     ├── join session_feature
     ├── join product_feature
     ├── 计算 SP_ 交叉特征
     └── 计算嵌入相似度特征

输出：
  data/interim/for_ranker/task1/train_chunk_exp115_{idx}.parquet（每 50000 行）
  data/interim/for_ranker/task1/test_chunk_exp115_{idx}.parquet（每 15000 行）
  列 = ["session_id", "candidate_item", "label"] + USE_FEATURES
```

### 5.2 负采样策略

```python
def negative_sample(df):
    negatives = df.filter(df["label"] == 0)
    negatives = negatives.sample(fraction=0.1, seed=SEED)  # 保留 10% 负样本
    df = pl.concat([df.filter(df["label"] > 0), negatives])  # 全部正样本 + 采样负样本
    return df
```

> **原因**：每 session 约 1 个正样本 vs 499 个负样本（1:499）。10% 采样后变为 1:50，缓解极端不平衡。

### 5.3 LightGBM LambdaRank 模型

#### 5.3.1 为什么选择 LambdaRank？

| 方案 | 目标 | 问题 |
|------|------|------|
| 二分类 (logloss) | 预测 P(click) | 不直接优化排序质量 |
| **LambdaRank (NDCG)** | **直接优化排序指标** | **正样本排在越前面越好** ← 选择 |

LambdaRank 的梯度设计：交换排名第 i 和第 j 的候选后 NDCG 变化多少 → 变化越大的候选对，梯度越大。

#### 5.3.2 四组实验超参数

| 实验 | K_FOLDS | num_leaves | max_depth | learning_rate | 定位 |
|------|---------|-----------|-----------|--------------|------|
| exp115 | 2 | 50 | 10 | 0.1 | 基线（快速验证） |
| exp116 | 3 | 64 | 13 | 0.1 | 大容量（强拟合） |
| exp117 | 3 | 32 | 7 | 0.1 | 小容量（强泛化） |
| exp123 | 3 | 50 | 10 | 0.05 | 慢学习率（精细搜索） |

**公共参数**：

```python
PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "boosting": "gbdt",
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "min_data_in_leaf": 30,
    "eval_at": [20],                     # 评估 NDCG@20
    "lambdarank_truncation_level": 40,   # 只优化前 40 名排序
    "deterministic": True,
}
```

#### 5.3.3 训练流程

```python
def train_lgb_model(train):
    gkf = GroupKFold(n_splits=K_FOLDS)  # 按 session_id 分组！

    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(train, train["label"], groups=train["session_id"])
    ):
        # 同 session 的全部候选只能在 train 或 val 一侧
        train_tmp.sort_values("session_id", inplace=True)  # LambdaRank 要求连续排列
        train_baskets = train_tmp.groupby("session_id")["candidate_item"].count().values

        lgb_train = lgb.Dataset(X_train, y_train, group=train_baskets)
        model = lgb.train(PARAMS, lgb_train,
            num_boost_round=10000,
            callbacks=[lgb.early_stopping(stopping_rounds=50)])

        joblib.dump(model, f'models/task1/{EXP_NAME}_{fold+1}.pkl')
```

#### 5.3.4 推理流程

```python
# exp123_infer.ipynb
def predict(df):
    preds = np.zeros((df.shape[0],))
    for fold in range(K_FOLDS):
        model = pickle.load(open(f'models/task1/{EXP_NAME}_{fold+1}.pkl', "rb"))
        preds += model.predict(df[USE_FEATURES])
    preds /= K_FOLDS                    # 多折平均
    df["pred"] = preds
    # 按 session 排序取 Top-100
    result = df.sort_values(["session_id", "pred"], ascending=[True, False])
    result = result.groupby("session_id").head(100)
```

---

## 六、模型融合（Ensemble）

### 6.1 融合算法

使用 **加权 Reciprocal Rank Fusion (RRF)** 变体：

$$\text{score}(v) = \sum_{m=1}^{4} \frac{W_m}{\text{rank}_m(v) + \text{base}}$$

```python
# ensamble/task1/exp120.ipynb
def cust_blend(dt, W=[1,1,1,1], base=4):
    REC = [dt[f'labels{i}'] for i in range(len(W))]
    res = {}
    for M in range(len(REC)):
        for n, v in enumerate(REC[M]):  # n=排名(0-indexed), v=商品ID
            if v in res:
                res[v] += (W[M] / (n + base))
            else:
                res[v] = (W[M] / (n + base))
    res = list(dict(sorted(res.items(), key=lambda item: -item[1])).keys())
    return res[:100]

WEIGHTS = [1.0, 1.0, 1.0, 1.0]  # 等权
base = 4                          # 排名衰减基数
```

### 6.2 融合参数分析

```
base=4 时的排名→分数映射：
  rank 1:   1/(0+4) = 0.2500
  rank 2:   1/(1+4) = 0.2000  (差值 0.05)
  rank 5:   1/(4+4) = 0.1250
  rank 10:  1/(9+4) = 0.0769
  rank 50:  1/(49+4) = 0.0189
  rank 100: 1/(99+4) = 0.0097

→ base=4 较激进：头部排名差异大，首位优势明显
→ 对比标准 RRF (base=60)：头部差异被压缩，更"民主"
```

### 6.3 融合效果来源

| 模型 | 特点 | 可能的偏差 |
|------|------|-----------|
| exp115 | 2 折，数据利用率 50% | 训练数据少，可能欠拟合 |
| exp116 | 深树（64 叶/深度 13） | 拟合能力最强，过拟合风险 |
| exp117 | 浅树（32 叶/深度 7） | 最泛化，但可能遗漏复杂模式 |
| exp123 | 慢学习率 0.05 | 最精细，收敛最好 |

**融合降低方差**：方差 $\approx$ 单模型方差 / N，同时保持偏差不变。

---

## 七、完整数据流与执行顺序

### 7.1 执行顺序

```bash
# ====== Phase 1: 数据预处理 ======
preprocess/common/preprocess_common_01.ipynb
preprocess/common/preprocess_common_03.ipynb
preprocess/common/preprocess_common_04.ipynb
preprocess/task1/preprocess_task1_02.ipynb
preprocess/task2/preprocess_task2_05.ipynb   # Task2 数据供 co-visit 使用
preprocess/task3/preprocess_task3_02.ipynb   # Task3 数据供 co-visit 使用

# ====== Phase 2: 多路召回（可并行） ======
candidates_generation/task1/co_visit_matrix/covisit_matrix_25.ipynb
candidates_generation/task1/co_visit_matrix/covisit_matrix_27.ipynb
candidates_generation/task1/co_visit_matrix/covisit_matrix_28.ipynb
candidates_generation/task1/co_visit_matrix/covisit_matrix_29.ipynb
candidates_generation/task1/co_visit_matrix/covisit_matrix_30.ipynb
candidates_generation/task1/item2vec/item2vec_05_for_train.ipynb
candidates_generation/task1/item2vec/item2vec_05_for_inference.ipynb
candidates_generation/task1/matrix_factorization/imf_15_DE.ipynb
candidates_generation/task1/matrix_factorization/imf_15_JP.ipynb
candidates_generation/task1/matrix_factorization/imf_15_UK.ipynb
candidates_generation/task1/matrix_factorization/imf_15.ipynb      # 合并 3 个 locale
candidates_generation/task1/matrix_factorization/bpr_01_DE.ipynb
candidates_generation/task1/matrix_factorization/bpr_01_JP.ipynb
candidates_generation/task1/matrix_factorization/bpr_01_UK.ipynb
candidates_generation/task1/matrix_factorization/bpr_01.ipynb      # 合并 3 个 locale
candidates_generation/task1/proNE/proNE_task1_03.ipynb
candidates_generation/task1/similar_products/similar_products_10_DE.ipynb
candidates_generation/task1/similar_products/similar_products_10_JP.ipynb
candidates_generation/task1/similar_products/similar_products_10_UK.ipynb
candidates_generation/task1/similar_products/similar_products_13.ipynb
candidates_generation/task1/similar_products/similar_products_19_DE.ipynb
candidates_generation/task1/similar_products/similar_products_19_JP.ipynb
candidates_generation/task1/similar_products/similar_products_19_UK.ipynb
candidates_generation/task1/similar_products/similar_products_19.ipynb

# ====== Phase 3: 特征工程（可并行） ======
feature_generation/task1/session_feature/session_feature_06.ipynb
feature_generation/task1/product_feature/product_feature_08.ipynb

# ====== Phase 4: 数据拼接 ======
experiments/task1/exp115_process_data.ipynb   # 候选合并 + 特征拼接 + 负采样

# ====== Phase 5: 排序训练（可并行 4 个实验） ======
experiments/task1/exp115_train.ipynb
experiments/task1/exp116_train.ipynb
experiments/task1/exp117_train.ipynb
experiments/task1/exp123_train.ipynb

# ====== Phase 6: 排序推理（可并行） ======
experiments/task1/exp115_infer.ipynb
experiments/task1/exp116_infer.ipynb
experiments/task1/exp117_infer.ipynb
experiments/task1/exp123_infer.ipynb

# ====== Phase 7: 融合 ======
ensamble/task1/exp120.ipynb
```

### 7.2 文件依赖图

```
data/raw/*.csv
    ↓
data/preprocessed/common/product_04.parquet
data/preprocessed/task1/train_task1.parquet
data/preprocessed/task1/test_task1_phase2.parquet
    ↓
data/interim/candidates/task1/
    ├── co_visit_matrix_{25,27,28,29,30}_for_*.parquet
    ├── nns_matrix_05_for_*.parquet (Item2Vec)
    ├── imf_15_for_*.parquet
    ├── bpr_01_for_*.parquet
    ├── prone_03_for_*.parquet
    ├── similar_products_{10,13,19}_*.parquet
    └── (共 ~30 个 parquet 文件)
data/interim/features/task1/
    ├── session_feature_06.parquet
    └── product_feature_{train,test}_08.parquet
models/task1/
    ├── imf_15_*_model_for_*.npz + pickle 文件
    ├── bpr_01_*_model_for_*.npz + pickle 文件
    ├── item2vec_*_05_for_*.model + npy 文件
    └── graph_embedding_03_*_for_*.npy
    ↓
data/interim/for_ranker/task1/
    ├── train_chunk_exp115_*.parquet (~120 列)
    └── test_chunk_exp115_*.parquet
    ↓
models/task1/exp{115,116,117,123}_{1,2,3}.pkl (LightGBM 模型)
    ↓
data/output/task1/exp{115,116,117,123}.parquet (各实验预测)
    ↓
data/output/task1/exp120.parquet (最终融合结果)
```

---

## 八、超参数总表

| 模块 | 参数 | 值 |
|------|------|-----|
| **Co-Visit Matrix v30** | WINDOW_N | 10 |
| | WEIGHTS[+1] (正向紧邻) | 3.0 |
| | TOP_N | 200 |
| | 归一化 | Lift |
| **Item2Vec v05** | vector_size | 128 |
| | epochs | 25 |
| | sg | 1 (Skip-gram) |
| | negative | 5 |
| | window | 5 |
| | sample | 1e-3 |
| | TOP_N | 25 |
| **iMF v15 (ALS)** | factors | 64 |
| | alpha | 50000 |
| | iterations | 15 |
| | regularization | 0.01 |
| | TOP_N | 200 |
| **BPR v01** | factors | 50 |
| | iterations | 500 |
| | regularization | 0.01 |
| | TOP_N | 50 |
| **ProNE v03** | EMB_DIM | 1024 |
| | N_EPOCH | 10 |
| | MU / THETA | 0.0 / 0.5 |
| | TOP_N | 25 |
| **Similar Products v10** | TOP_N | 200 |
| | TfidfVectorizer | 默认参数 |
| **LightGBM (exp123)** | objective | lambdarank |
| | num_leaves | 50 |
| | max_depth | 10 |
| | learning_rate | 0.05 |
| | eval_at | [20] |
| | lambdarank_truncation_level | 40 |
| | early_stopping | 50 rounds |
| | K_FOLDS | 3 |
| **Ensemble (exp120)** | W | [1.0, 1.0, 1.0, 1.0] |
| | base | 4 |

---

## 九、业界技术对标与演进

### 9.1 推荐系统整体架构（工业级）

```
用户请求 → 召回(Recall) → 粗排(Pre-Ranking) → 精排(Ranking) → 重排(Re-Ranking) → 展示
           亿级→千级      千级→百级           百级→十级        十级→最终

本项目覆盖范围：
     [召回] ──────────── [精排] ────── [融合]
     (省略了粗排和重排阶段)
```

### 9.2 各模块的业界技术演进对照

#### 9.2.1 召回层演进

```
【协同过滤召回】
UserCF (1994) → ItemCF (2001) → 共现矩阵(本项目) → Swing (阿里2020)
                                                     → SimHash 倒排

【向量召回】
MF/SVD (2006) → BPR (2009) → Item2Vec (2016) → 双塔模型 (YouTube 2019)
 ← 本项目 →                    ← 本项目 →       → DSSM → 兴趣多塔

【图召回】
DeepWalk (2014) → Node2Vec (2016) → ProNE (2019) → PinSage → LightGCN (2020)
                                     ← 本项目 →

【内容召回】
TF-IDF (本项目) → BERT 语义匹配 → 多模态 (图片+文本+属性)
```

#### 9.2.2 排序层演进

```
LR (2010s) → GBDT/XGBoost (2014) → LightGBM LambdaRank → Wide&Deep (2016)
                                      ← 本项目 →
→ DeepFM (2017) → DIN (2018) → DIEN (2019) → BST/SIM → MMOE/PLE (多目标)
```

#### 9.2.3 融合层演进

```
Score Averaging (基础) → Stacking (Kaggle 经典) → RRF (本项目)
→ Knowledge Distillation (工业级：多 Teacher → 1 Student)
→ MMOE 内部隐式融合 (一个模型内多个 Expert Tower)
```

### 9.3 本项目方法 vs 业界深度学习方法

| 维度 | 本项目 (传统 ML) | 业界深度模型 |
|------|-----------------|-------------|
| **特征工程** | 手工构造 ~120 维特征 | Embedding 自动交叉 |
| **序列建模** | 只取 last1/2/3 属性 | RNN/Transformer 编码完整序列 |
| **交叉特征** | SP_ 手工匹配 | DIN Attention 自动学习 |
| **多目标** | 单目标 NDCG | MMOE/PLE 多目标联合优化 |
| **在线更新** | 离线全量重训 | 增量学习/在线学习 |
| **训练成本** | 分钟级 (CPU) | 小时级 (GPU) |
| **适用场景** | 比赛 / 小规模 / 冷启动 | 大规模工业系统 |

### 9.4 本项目在业界的真实应用价值

| 项目组件 | 直接对应的业界系统 |
|---------|-----------------|
| 共现矩阵召回 | 淘宝 ItemCF / "看了又看" |
| Item2Vec | Spotify Discover Weekly / Airbnb Listing Embedding |
| ALS / BPR | Netflix 推荐 / Spotify 音乐推荐 |
| ProNE 图嵌入 | Pinterest PinSage / 美团图召回 |
| TF-IDF 相似商品 | Amazon "Similar Items" / 新品冷启动 |
| LightGBM 精排 | 微软 Bing 搜索排序 / 各大厂粗排 |
| RRF 融合 | 搜索引擎多系统融合 / Kaggle 竞赛标配 |

---

## 十、项目增强方向

### 10.1 召回层增强

| 方向 | 方法 | 预期收益 |
|------|------|---------|
| **Swing 替代 ItemCF** | 惩罚重叠用户群的共现 | 抑制热门偏差 |
| **双塔模型** | User Tower + Item Tower, Faiss ANN 检索 | 个性化召回能力大幅提升 |
| **GNN 召回** | LightGCN / GraphSAGE | 替代 ProNE，端到端可训练 |
| **跨域召回** | 利用 Task2/3 的商品跨域 Embedding | 冷启动增强 |

### 10.2 排序层增强

| 方向 | 方法 | 预期收益 |
|------|------|---------|
| **DIN (Deep Interest Network)** | Attention 加权用户历史序列 | 自动交叉替代 SP_ 特征 |
| **BST (Behavior Sequence Transformer)** | Transformer 编码完整 session | 捕获复杂序列模式 |
| **SASRec / BERT4Rec** | Self-Attention 序列推荐 | 端到端序列建模 |
| **XGBoost / CatBoost 融合** | 不同 GBDT 实现 | 增加模型多样性 |
| **深度交叉网络 (DCN)** | 自动高阶特征交叉 | 减少手工特征工程 |

### 10.3 特征工程增强

| 方向 | 方法 | 预期收益 |
|------|------|---------|
| **时间特征** | Session 内浏览时间间隔 | 购买意图时序信号 |
| **Target Encoding** | 品牌/品类的历史转化率编码 | 强统计特征 |
| **Embedding 作为特征** | 将 Item2Vec/ProNE 向量直接输入 LightGBM | 隐式语义信号 |
| **用户长期画像** | 跨 session 用户偏好累积 | 个性化增强 |

### 10.4 工程优化

| 方向 | 方法 | 预期收益 |
|------|------|---------|
| **Faiss / ScaNN** | 替代暴力近邻检索 | 召回速度提升 100x |
| **特征平台 (Feature Store)** | Redis / Feast | 在线服务化 |
| **模型压缩** | Knowledge Distillation | 4 模型 → 1 模型 |
| **增量训练** | 支持新数据在线更新 | 时效性提升 |

---

## 附录：核心公式汇总

| 方法 | 公式 |
|------|------|
| **共现权重** | $w(i,j) = \sum_s \text{WEIGHTS}[\text{pos}_j - \text{pos}_i]$ |
| **Lift** | $\text{lift}(i,j) = \frac{w(i,j)}{\sqrt{c(i)} \cdot \sqrt{c(j)}}$ |
| **Skip-gram** | $L = -\sum_{(c,t) \in D^+} \log\sigma(\mathbf{v}'_t \cdot \mathbf{v}_c) - \sum_{(c,t) \in D^-} \log\sigma(-\mathbf{v}'_t \cdot \mathbf{v}_c)$ |
| **iMF (ALS)** | $\min_{P,Q} \sum_{i,j} c_{ij}(p_{ij} - \mathbf{p}_i^T\mathbf{q}_j)^2 + \lambda(\|\|P\|\|^2 + \|\|Q\|\|^2)$ |
| **BPR** | $L = -\sum_{(u,i,j)} \ln\sigma(\hat{r}_{ui} - \hat{r}_{uj}) + \lambda\|\|\Theta\|\|^2$ |
| **ProNE 谱传播** | $H' = \text{filter}(L) \cdot H = (I + \mu_1 L + \mu_2 L^2 + \cdots) \cdot H$ |
| **TF-IDF** | $\text{tfidf}(t,d) = \text{TF}(t,d) \times \log\frac{N}{\text{DF}(t)+1}$ |
| **RRF 融合** | $\text{score}(v) = \sum_{m=1}^{M} \frac{W_m}{\text{rank}_m(v) + \text{base}}$ |
| **NDCG@K** | $\text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}} = \frac{\sum_{i=1}^{K} \frac{2^{rel_i}-1}{\log_2(i+1)}}{\text{IDCG@K}}$ |

---

> **总结**：本项目是一个完整的、工程化的推荐系统解决方案，采用多路召回 + LightGBM LambdaRank 精排 + RRF 融合的经典 pipeline。每个模块的设计都与业界最佳实践高度吻合，同时保持了实现的简洁性。理解这个项目后，向深度学习推荐系统（DIN/DIEN/BST 等）的演进路径将非常清晰。