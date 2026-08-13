# -*- coding: utf-8 -*-
"""
Karrierewege 数据集 -> DAT_TGN 所需 pickle 文件的预处理脚本
输出文件（均放在 dataset/ 目录下）：
  1. long_term/train_data.pickle
  2. long_term/test_data.pickle
  3. long_term/quad.pickle
  4. long_term/neg_and_app.pickle
  5. long_term/TKG.npz（边列表，无需 DGL）

使用方法：
  python preprocess_karrierewege.py
"""

import os
import re
import json
import pickle
import warnings
import pandas as pd
import numpy as np
from collections import defaultdict
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else []

warnings.filterwarnings('ignore')

# ============================================================
# 0. Configuration. DAT_TGN_DATA_DIR overrides the default dataset directory.
# ============================================================
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [
    os.path.normpath(os.path.join(_SCRIPT_DIR, '..', 'dataset')),
    os.path.join(_SCRIPT_DIR, 'dataset'),
]
DATA_DIR = None
_env_data_dir = os.environ.get('DAT_TGN_DATA_DIR')
if _env_data_dir:
    DATA_DIR = os.path.normpath(_env_data_dir)
else:
    for _p in _CANDIDATES:
        if os.path.isfile(os.path.join(_p, '01_people.csv')):
            DATA_DIR = _p
            break
if DATA_DIR is None:
    DATA_DIR = _CANDIDATES[0]
DATA_DIR = os.path.normpath(DATA_DIR)
OUT_DIR = os.path.normpath(os.environ.get('DAT_TGN_OUT_DIR', os.path.join(DATA_DIR, 'long_term')))
os.makedirs(OUT_DIR, exist_ok=True)

# 训练/测试时间切分：2015 年以前为训练，2015 年及以后为测试
TRAIN_SPLIT_YEAR = int(os.environ.get('DAT_TGN_TRAIN_SPLIT_YEAR', '2015'))
YEAR_BASE        = int(os.environ.get('DAT_TGN_YEAR_BASE', '1970'))   # time_id = year - YEAR_BASE（如 1970 -> 0）
DAT_TGN_MIN_YEAR   = int(os.environ.get('DAT_TGN_MIN_YEAR', '1970'))
DAT_TGN_MAX_YEAR   = int(os.environ.get('DAT_TGN_MAX_YEAR', '2025'))

# 过滤条件
MIN_CAREERS  = int(os.environ.get('DAT_TGN_MIN_CAREERS', '2'))    # 每个人最少要有几条职业记录
MAX_CAREERS  = int(os.environ.get('DAT_TGN_MAX_CAREERS', '30'))   # 截断最长的序列（防止内存问题）

# 数据清洗选项：
# - DAT_TGN_JOB_GRANULARITY=sub_major 会把 job 压到 ISCO 前两位类别；
# - DAT_TGN_COMPANY_VOCAB=train_seen 会生成 transductive 数据集，只保留训练期已出现公司。
JOB_GRANULARITY = os.environ.get('DAT_TGN_JOB_GRANULARITY', 'sub_major').strip().lower()
COMPANY_VOCAB = os.environ.get('DAT_TGN_COMPANY_VOCAB', 'all').strip().lower()
COMPANY_MIN_FREQ = int(os.environ.get('DAT_TGN_COMPANY_MIN_FREQ', '1'))
COMPANY_TOPK = int(os.environ.get('DAT_TGN_COMPANY_TOPK', '0'))
COMPANY_LOW_FREQ_MODE = os.environ.get('DAT_TGN_COMPANY_LOW_FREQ_MODE', 'keep').strip().lower()
COMPANY_NORMALIZE_LEVEL = os.environ.get('DAT_TGN_COMPANY_NORMALIZE_LEVEL', 'strong').strip().lower()
RARE_COMPANY_TOKEN = '<rare_company>'

# ============================================================
# 1. 读取原始 CSV
# ============================================================
print("=" * 60)
print("Step 1: 读取原始 CSV ...")
print(f"  使用数据目录: {DATA_DIR}")
_people_csv = os.path.join(DATA_DIR, '01_people.csv')
_exp_csv = os.path.join(DATA_DIR, '04_experience.csv')
if not os.path.isfile(_people_csv) or not os.path.isfile(_exp_csv):
    raise FileNotFoundError(
        f"未找到 CSV。已尝试目录: {DATA_DIR}\n"
        f"请将 Karrierewege 的 01_people.csv、04_experience.csv 等放到上述路径之一：\n"
        f"  - {_CANDIDATES[0]}\n  - {_CANDIDATES[1]}"
    )
people_df = pd.read_csv(_people_csv)
exp_df    = pd.read_csv(_exp_csv)
print(f"  人员数 : {len(people_df):,}")
print(f"  履历记录: {len(exp_df):,}")

# ============================================================
# 2. 清洗 experience 数据
# ============================================================
print("\nStep 2: 清洗数据 ...")

# 只保留有完整信息的记录
exp_df = exp_df.dropna(subset=['person_id', 'title', 'firm', 'start_date'])
exp_df['person_id'] = exp_df['person_id'].astype(int)

# 提取开始年份
def extract_year(date_str):
    if pd.isna(date_str):
        return None
    date_str = str(date_str).strip()
    # 匹配 MM/YYYY, MM/YY, YYYY, YYYY-MM 等格式
    m = re.search(r'(\d{1,2})/(\d{4})', date_str)
    if m:
        return int(m.group(2))
    m = re.search(r'(\d{4})', date_str)
    if m:
        return int(m.group(1))
    return None

exp_df['start_year'] = exp_df['start_date'].apply(extract_year)
exp_df = exp_df.dropna(subset=['start_year'])
exp_df['start_year'] = exp_df['start_year'].astype(int)

# 只保留合理年份范围（1970 ~ 2025）
exp_df = exp_df[
    (exp_df['start_year'] >= DAT_TGN_MIN_YEAR) &
    (exp_df['start_year'] <= DAT_TGN_MAX_YEAR)
]

_LEGAL_SUFFIXES = {
    'ab', 'ag', 'as', 'asa', 'bv', 'co', 'company', 'corp', 'corporation',
    'cv', 'eirl', 'ek', 'ev', 'gbr', 'gmbh', 'group', 'inc', 'incorporated',
    'kg', 'kgaa', 'limited', 'llc', 'llp', 'lp', 'ltd', 'nv', 'oy', 'plc',
    'pte', 'pty', 'pvt', 'sa', 'sarl', 'sas', 'se', 'sl', 'spa', 'spzoo',
    'srl', 'ug'
}
_TRAILING_COMPANY_CONNECTORS = {'and', 'und', 'the'}
_TRAILING_GEO_SUFFIXES = {
    'austria', 'belgium', 'canada', 'china', 'de', 'deutschland', 'france',
    'germany', 'global', 'india', 'international', 'italia', 'italy', 'nl',
    'schweiz', 'spain', 'switzerland', 'uk', 'usa'
}
_UMLAUT_TRANS = str.maketrans({
    'ä': 'ae', 'ö': 'oe', 'ü': 'ue', 'ß': 'ss',
    'á': 'a', 'à': 'a', 'â': 'a', 'ã': 'a', 'å': 'a',
    'é': 'e', 'è': 'e', 'ê': 'e',
    'í': 'i', 'ì': 'i', 'î': 'i',
    'ó': 'o', 'ò': 'o', 'ô': 'o', 'õ': 'o',
    'ú': 'u', 'ù': 'u', 'û': 'u',
    'ç': 'c', 'ñ': 'n',
})
_COMPANY_ALIASES = {
    'accenture technology solutions': 'accenture',
    'alphabet google': 'google',
    'bayerische motoren werke': 'bmw',
    'bayerische motoren werke bmw': 'bmw',
    'ernst and young': 'ey',
    'ernst young': 'ey',
    'hewlett packard': 'hp',
    'hp enterprise': 'hewlett packard enterprise',
    'international business machines': 'ibm',
    'j p morgan': 'jp morgan',
    'j p morgan chase': 'jp morgan chase',
    'jpmorgan': 'jp morgan',
    'jpmorgan chase': 'jp morgan chase',
    'at and t': 'att',
    'mckinsey and company': 'mckinsey',
    'price waterhouse coopers': 'pwc',
    'pricewaterhousecoopers': 'pwc',
    'procter and gamble': 'p and g',
}

def normalize_title(text):
    text = str(text).strip().lower()
    text = re.sub(r'[/_+-]+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def normalize_company(text):
    text = str(text).strip().lower()
    text = text.translate(_UMLAUT_TRANS)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'\([^)]*\)', ' ', text)
    text = text.replace('&', ' and ')
    text = re.sub(r'\b(j)\s*\.\s*(p)\s*\.\b', 'jp', text)
    text = re.sub(r'\b(s)\s*\.\s*(a)\s*\.\b', 'sa', text)
    text = re.sub(r'\b(s)\s*\.\s*(p)\s*\.\s*(a)\s*\.\b', 'spa', text)
    text = re.sub(r'\b(sp)\s*\.\s*(z)\s*\.\s*(o)\s*\.\s*(o)\s*\.\b', 'spzoo', text)
    text = re.sub(r'[/_+|]+', ' ', text)
    text = re.sub(r'[\-]+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = [t for t in re.sub(r'\s+', ' ', text).strip().split(' ') if t]
    if COMPANY_NORMALIZE_LEVEL == 'strong':
        tokens = [t for t in tokens if t not in {'formerly', 'former'}]
        while tokens and tokens[0] == 'the':
            tokens.pop(0)
        while tokens and tokens[-1] in _TRAILING_GEO_SUFFIXES and len(tokens) > 1:
            tokens.pop()
    while tokens and (tokens[-1] in _LEGAL_SUFFIXES or tokens[-1] in _TRAILING_COMPANY_CONNECTORS):
        tokens.pop()
    norm = ' '.join(tokens) if tokens else 'unknown_company'
    return _COMPANY_ALIASES.get(norm, norm)

# 文本标准化：title 用词级标准化，firm 额外去除常见法律后缀。
exp_df['title_norm'] = exp_df['title'].apply(normalize_title)
exp_df['firm_norm']  = exp_df['firm'].apply(normalize_company)
raw_firm_unique = int(exp_df['firm'].nunique())
norm_firm_unique = int(exp_df['firm_norm'].nunique())
firm_alias_examples = (
    exp_df.groupby('firm_norm')['firm']
    .nunique()
    .sort_values(ascending=False)
    .head(20)
    .astype(int)
    .to_dict()
)

print(f"  清洗后记录数: {len(exp_df):,}")

# ============================================================
# 3. 构建 ID 映射
# ============================================================
print("\nStep 3: 构建 ID 映射 ...")

# 3a. person_id 映射
print(
    f"  company normalization: level={COMPANY_NORMALIZE_LEVEL}, "
    f"raw_unique={raw_firm_unique:,}, normalized_unique={norm_firm_unique:,}"
)

all_person_ids = sorted(exp_df['person_id'].unique())
person2id = {pid: idx for idx, pid in enumerate(all_person_ids)}
id2person = {idx: pid for pid, idx in person2id.items()}
user_cnt = len(person2id)
print(f"  用户数 (user_cnt): {user_cnt:,}")

# 3b. firm -> company_id（与 user 共用实体空间，从 user_cnt 开始）
if COMPANY_VOCAB not in {'all', 'train_seen'}:
    raise ValueError("DAT_TGN_COMPANY_VOCAB must be 'all' or 'train_seen'.")
if COMPANY_LOW_FREQ_MODE not in {'keep', 'skip', 'other'}:
    raise ValueError("DAT_TGN_COMPANY_LOW_FREQ_MODE must be 'keep', 'skip', or 'other'.")

firm_source = exp_df if COMPANY_VOCAB == 'all' else exp_df[exp_df['start_year'] <= TRAIN_SPLIT_YEAR]
firm_counts = firm_source['firm_norm'].value_counts()
if COMPANY_MIN_FREQ > 1 and COMPANY_LOW_FREQ_MODE in {'skip', 'other'}:
    selected_firms = firm_counts[firm_counts >= COMPANY_MIN_FREQ]
else:
    selected_firms = firm_counts
if COMPANY_TOPK > 0:
    selected_firms = selected_firms.sort_values(ascending=False).head(COMPANY_TOPK)
all_firms = sorted(selected_firms.index.tolist())
if COMPANY_MIN_FREQ > 1 and COMPANY_LOW_FREQ_MODE == 'other':
    all_firms.append(RARE_COMPANY_TOKEN)

firm2id = {firm: user_cnt + idx for idx, firm in enumerate(all_firms)}
id2firm = {idx: firm for firm, idx in firm2id.items()}
comp_cnt = len(firm2id)
print(f"  公司数 (comp_cnt): {comp_cnt:,}")
print(
    f"  公司词表: {COMPANY_VOCAB}, min_freq={COMPANY_MIN_FREQ}, "
    f"topk={COMPANY_TOPK}, low_freq_mode={COMPANY_LOW_FREQ_MODE}"
)

def firm_to_id(firm):
    if firm in firm2id:
        return firm2id[firm]
    if COMPANY_MIN_FREQ > 1 and COMPANY_LOW_FREQ_MODE == 'other':
        return firm2id[RARE_COMPANY_TOKEN]
    return None

exp_df['company_id'] = exp_df['firm_norm'].apply(firm_to_id)
skipped_company_rows = int(exp_df['company_id'].isna().sum())
if skipped_company_rows:
    print(f"  跳过公司不在词表的记录: {skipped_company_rows:,}")
exp_df = exp_df.dropna(subset=['company_id']).copy()
exp_df['company_id'] = exp_df['company_id'].astype(int)

# ============================================================
# 3c. title -> job_id（基于 ISCO-08 官方分类，内嵌数据，无需外部文件）
#     从 ISCO-08 unit 级别分类（约 436 个类）映射职位名称，
#     再按 sub_major（ISCO 前2位）聚类为 ~130 个类，接近论文 ~96 类。
# ============================================================
import re as _re

try:
    from _isco08_embedded import _ISCO08 as _isco_src
    print(f"  ISCO-08 内嵌数据: {len(_isco_src)} 条记录")
except ImportError:
    raise RuntimeError(
        "找不到 _isco08_embedded.py，请确保该文件与 preprocess_karrierewege.py "
        "在同一目录下，或从 https://www.ilo.org/isco 重新下载 ISCO-08 CSV。"
    )

# 过滤有效的 ISCO-08 records（unit code 为纯数字）
isco_records = [(u, d, s, m) for u, d, s, m in _isco_src if u.isdigit()]

def _score_title_vs_isco(title: str, record) -> float:
    """计算 title 与某条 ISCO 记录的匹配分数（词重叠 + 包含关系）。"""
    unit_code, unit_desc, sub_major_desc, major_desc = record
    title_words = set(title.lower().split())
    desc_words = set(_re.sub(r'[^\w\s]', ' ', unit_desc + ' ' + sub_major_desc + ' ' + major_desc).split())
    desc_words = {w for w in desc_words if len(w) > 2}
    if not desc_words:
        return 0.0
    overlap = len(title_words & desc_words)
    full_match = 1.0 if unit_desc in title or title in unit_desc else 0.0
    sub_match = 0.3 if sub_major_desc in title else 0.0
    return overlap + full_match * 3 + sub_match

def _map_title_to_isco(title: str) -> str:
    """对单个职位 title 返回最匹配的 ISCO unit code。"""
    best_score = -1
    best_code = isco_records[0][0]
    for record in isco_records:
        score = _score_title_vs_isco(title, record)
        if score > best_score:
            best_score = score
            best_code = record[0]
    return best_code

# 对所有原始 title 做映射
all_titles = exp_df['title_norm'].unique()
title_to_isco = {t: _map_title_to_isco(t) for t in tqdm(all_titles, desc="  ISCO 映射")}

if JOB_GRANULARITY not in {'sub_major', 'unit', 'title'}:
    raise ValueError("DAT_TGN_JOB_GRANULARITY must be 'sub_major', 'unit', or 'title'.")

# 按 sub_major（ISCO 前2位）聚类，减少类别数，更接近论文的 ~96 类
if JOB_GRANULARITY == 'sub_major':
    title2id = {}
    isco_submajor_set = sorted(set(r[0][:2] for r in isco_records))
    isco_submajor_map = {sm: i for i, sm in enumerate(isco_submajor_set)}
    for t, isco_code in title_to_isco.items():
        title2id[t] = isco_submajor_map[isco_code[:2]]
    job_cnt = len(isco_submajor_set)
    print(f"  原始 title 数: {len(all_titles):,}")
    print(f"  按 ISCO sub-major 聚类后 job 数: {job_cnt:,}  (ISCO 前2位)")
elif JOB_GRANULARITY == 'unit':
    isco_unit_set = sorted(set(r[0] for r in isco_records))
    isco_unit_map = {u: i for i, u in enumerate(isco_unit_set)}
    title2id = {t: isco_unit_map[isco_code] for t, isco_code in title_to_isco.items()}
    job_cnt = len(isco_unit_set)
    print(f"  原始 title 数: {len(all_titles):,}")
    print(f"  ISCO unit 级别 job 数: {job_cnt:,}")
else:
    all_title_keys = sorted(all_titles)
    title2id = {t: i for i, t in enumerate(all_title_keys)}
    job_cnt = len(title2id)
    print(f"  使用原始 title 作为 job，job 数: {job_cnt:,}")

id2title = {i: t for t, i in title2id.items()}

# 3d. time_id = start_year - YEAR_BASE
min_year = exp_df['start_year'].min()
max_year = exp_df['start_year'].max()
time_cnt = max_year - YEAR_BASE + 1
print(f"  时间范围: {min_year} ~ {max_year}, time_cnt = {time_cnt}")
assert time_cnt > 0, "time_cnt 必须大于 0"

# ============================================================
# 4. 每个人按时间排序，构建职业轨迹
# ============================================================
print("\nStep 4: 构建每个人的职业轨迹 ...")

# 按 person_id 分组，再按 start_year 排序
exp_df = exp_df.sort_values(['person_id', 'start_year'])

# 为每个人取最早出现时间（app_times）
person_first_year = exp_df.groupby('person_id')['start_year'].min().to_dict()
app_times_user = {person2id[pid]: first_year - YEAR_BASE
                  for pid, first_year in person_first_year.items()
                  if pid in person2id}

# 构建 user_id -> 职业序列（按时间顺序）
user_sequences = defaultdict(list)  # user_id -> [(job_id, comp_id, time_id), ...]

for _, row in tqdm(exp_df.iterrows(), total=len(exp_df), desc="  构建轨迹"):
    uid = person2id[row['person_id']]
    jid = title2id[row['title_norm']]   # 直接用 ISCO 聚类后的 id
    cid = int(row['company_id'])
    tid = int(row['start_year']) - YEAR_BASE
    if tid < 0 or tid >= time_cnt:
        continue
    user_sequences[uid].append((jid, cid, tid))

# 过滤：保留至少有 MIN_CAREERS 条记录的用户
valid_users = [u for u in user_sequences if len(user_sequences[u]) >= MIN_CAREERS]
print(f"  有效用户数（>= {MIN_CAREERS} 条记录）: {len(valid_users):,}")

# 截断超长序列
for u in valid_users:
    if len(user_sequences[u]) > MAX_CAREERS:
        user_sequences[u] = user_sequences[u][:MAX_CAREERS]

# ============================================================
# 5. 时间切分：训练 / 测试
# ============================================================
train_until_tid = TRAIN_SPLIT_YEAR - YEAR_BASE  # 例如 2015-1970 = 45

print(f"\nStep 5: 时间切分（训练截止年份 = {TRAIN_SPLIT_YEAR}, time_id <= {train_until_tid}）")

train_users = []   # 所有在训练时间范围内有过职业记录的用户
test_users  = set()  # 在训练截止年后有记录的用户 -> 测试集

for uid in valid_users:
    seq = user_sequences[uid]
    has_train = any(tid <= train_until_tid for _, _, tid in seq)
    has_test  = any(tid >  train_until_tid for _, _, tid in seq)
    if has_train:
        train_users.append(uid)
    if has_test:
        test_users.add(uid)

print(f"  训练用户数: {len(train_users):,}")
print(f"  测试用户数: {len(test_users):,}")

# ============================================================
# 6. 构建四元组 quadruples
#    DAT_TGN 格式: (head=user, relation=job, tail=company, time)
# ============================================================
print("\nStep 6: 构建四元组 ...")

head_list = []   # u_id
tail_list = []   # c_id
rel_list  = []   # j_id (job)
time_list = []   # t_id
duration_list = []  # tenure duration for each career event
gap_list = []       # gap from previous career event

# company 也要加入 app_times（取最早出现时间）
company_first_year = exp_df.groupby('company_id')['start_year'].min().to_dict()
app_times_comp = {int(cid): int(first_year) - YEAR_BASE for cid, first_year in company_first_year.items()}

# 构建 app_times（两种格式都要）：
#   - app_times_by_time[t] = {entity_ids...}   （每个时间点有哪些 entity）
#   - app_times_list[eid] = [first_time_id]    （每个 entity 的最早时间，DAT_TGN 主代码用）
entity_first_time = {}  # entity_id -> first_time_id
for uid, first_tid in app_times_user.items():
    entity_first_time[uid] = first_tid
for cid, first_tid in app_times_comp.items():
    entity_first_time[cid] = first_tid

app_times_by_time = [dict() for _ in range(time_cnt)]
for eid, first_tid in entity_first_time.items():
    if 0 <= first_tid < time_cnt:
        app_times_by_time[first_tid][eid] = True

# 列表格式：app_times_list[eid] = [first_time_id]，兼容 DAT_TGN.py 中的 app_times[i][0]
app_times_list = [[] for _ in range(user_cnt + comp_cnt)]
for eid, first_tid in entity_first_time.items():
    app_times_list[eid] = [first_tid]
# 确保所有 entity_id 都有至少一个时间（空列表填充默认值 0，防止 DAT_TGN.py 访问 app_times[i][0] 报错）
for i in range(user_cnt + comp_cnt):
    if not app_times_list[i]:
        app_times_list[i] = [0]

# company entity 在全局图中的 id = cid（firm2id 返回的已经是 user_cnt+offset）
for uid in tqdm(valid_users, desc="  生成 quadruples"):
    seq = sorted(user_sequences[uid], key=lambda x: x[2])
    for idx, (jid, cid, tid) in enumerate(seq):
        if idx + 1 < len(seq):
            duration = max(seq[idx + 1][2] - tid, 1)
        else:
            duration = 1
        gap = 0 if idx == 0 else max(tid - seq[idx - 1][2], 0)
        head_list.append(uid)
        rel_list.append(jid)
        tail_list.append(cid)
        time_list.append(tid)
        duration_list.append(duration)
        gap_list.append(gap)

print(f"  四元组总数: {len(head_list):,}")

head_arr = np.array(head_list, dtype=np.int64)
tail_arr = np.array(tail_list, dtype=np.int64)
rel_arr  = np.array(rel_list,  dtype=np.int64)
time_arr = np.array(time_list,  dtype=np.int64)
duration_arr = np.array(duration_list, dtype=np.int64)
gap_arr = np.array(gap_list, dtype=np.int64)

# ============================================================
# 7. 保存 quad.pickle
# ============================================================
quad_path = os.path.join(OUT_DIR, 'quad.pickle')
quad_data = {
    'data': (
        head_arr.tolist(),
        tail_arr.tolist(),
        rel_arr.tolist(),
        time_arr.tolist(),
        user_cnt,
        comp_cnt,
        job_cnt,
        time_cnt,
        app_times_list
    )
}
with open(quad_path, 'wb') as f:
    pickle.dump(quad_data, f)
print(f"\nStep 7: quad.pickle 已保存 -> {quad_path}")

# ============================================================
# 8. 保存图边列表（TKG.npz，不依赖 DGL，避免 Windows 上 graphbolt DLL 缺失）
#    对每个 (user, job, company, time) 建两条边：
#      user -> company，关系 = job_id
#      company -> user，关系 = job_id + job_cnt（反向）
# ============================================================
print("\nStep 8: 保存 TKG.npz（边列表）...")

N = user_cnt + comp_cnt + 2   # +2 是 DAT_TGN 代码保留的垃圾节点
print(f"  图节点数: {N}  (user={user_cnt}, comp={comp_cnt}, 预留=2)")

u_nodes = head_arr
c_nodes = tail_arr
rels    = rel_arr
times   = time_arr
durations = duration_arr
gaps = gap_arr

src_all = np.concatenate([u_nodes, c_nodes])
dst_all = np.concatenate([c_nodes, u_nodes])
rel_all = np.concatenate([rels, rels + job_cnt])
time_all = np.concatenate([times, times])
duration_all = np.concatenate([durations, durations])
gap_all = np.concatenate([gaps, gaps])

npz_path = os.path.join(OUT_DIR, 'TKG.npz')
np.savez_compressed(
    npz_path,
    src=src_all.astype(np.int64),
    dst=dst_all.astype(np.int64),
    rel=rel_all.astype(np.int64),
    time=time_all.astype(np.int64),
    duration=duration_all.astype(np.int64),
    gap=gap_all.astype(np.int64),
    num_nodes=np.array([N], dtype=np.int64),
)
print(f"  TKG.npz 已保存 -> {npz_path}")
print(f"    边数: {len(src_all):,}")

# ============================================================
# 9. 构建 train_data.pickle
# ============================================================
print("\nStep 9: 构建 train_data.pickle ...")

train_job    = {}  # uid -> [job_id, ...]
train_comp   = {}  # uid -> [comp_id, ...]
train_dur    = {}  # uid -> [duration, ...]  (每段经历的时长/时间步数)
train_start  = {}  # uid -> [start_time_id, ...]

for uid in tqdm(valid_users, desc="  处理训练数据"):
    seq = user_sequences[uid]
    jids, cids, tids = zip(*seq)
    jids, cids, tids = list(jids), list(cids), list(tids)

    # 按时间排序（理论上已经排好，这里再确保一次）
    sorted_idx = sorted(range(len(tids)), key=lambda i: tids[i])
    jids  = [jids[i]  for i in sorted_idx]
    cids  = [cids[i]  for i in sorted_idx]
    tids  = [tids[i]  for i in sorted_idx]

    # 计算每段经历的持续时间（下一个 start_year - 当前 start_year）
    durations = []
    for i in range(len(tids)):
        if i + 1 < len(tids):
            dur = tids[i+1] - tids[i]
        else:
            dur = 1   # 最后一段默认持续 1 个时间步
        durations.append(dur)

    train_job[uid]   = jids
    train_comp[uid]  = cids
    train_dur[uid]   = durations
    train_start[uid] = tids

train_data = {
    'data': (
        user_cnt, comp_cnt, job_cnt, time_cnt,
        train_job, train_comp, train_dur, train_start,
        app_times_list
    )
}
train_pickle_path = os.path.join(OUT_DIR, 'train_data.pickle')
with open(train_pickle_path, 'wb') as f:
    pickle.dump(train_data, f)
print(f"  train_data.pickle 已保存 -> {train_pickle_path}")

# ============================================================
# 10. 构建 test_data.pickle
# ============================================================
print("\nStep 10: 构建 test_data.pickle ...")

# 只保留 test_users（且这些用户也必须在 train_users 里）
test_user_set = set(test_users) & set(train_users)
test_user_seed = [(uid, train_until_tid + 1) for uid in sorted(test_user_set)]

# user_future_companies: uid -> {time_id: set(company_ids)}
# user_future_jobs:      uid -> {time_id: set(job_ids)}
user_future_companies = defaultdict(lambda: defaultdict(set))
user_future_jobs       = defaultdict(lambda: defaultdict(set))

for uid in tqdm(test_user_set, desc="  构建测试标签"):
    seq = user_sequences[uid]
    for jid, cid, tid in seq:
        if tid > train_until_tid:
            user_future_companies[uid][tid].add(cid)
            user_future_jobs[uid][tid].add(jid)

test_data = {
    'data': (
        dict(user_future_companies),
        dict(user_future_jobs),
        test_user_seed
    )
}
test_pickle_path = os.path.join(OUT_DIR, 'test_data.pickle')
with open(test_pickle_path, 'wb') as f:
    pickle.dump(test_data, f)
print(f"  test_data.pickle 已保存 -> {test_pickle_path}")
print(f"  测试用户数: {len(test_user_seed):,}")

# ============================================================
# 11. 保存 neg_and_app.pickle（简化版）
#    DAT_TGN 原始代码中没有直接用到这些，但保留接口兼容
# ============================================================
print("\nStep 11: 保存 neg_and_app.pickle ...")

C_app_dict = defaultdict(set)
J_app_dict = defaultdict(set)
uc_dict    = defaultdict(set)
uj_dict    = defaultdict(set)
jc_dict    = defaultdict(set)
cj_dict    = defaultdict(set)

for uid in tqdm(valid_users, desc="  构建负采样数据"):
    seq = user_sequences[uid]
    for jid, cid, tid in seq:
        C_app_dict[cid].add(uid)
        J_app_dict[jid].add(uid)
        uc_dict[uid].add(cid)
        uj_dict[uid].add(jid)
        jc_dict[jid].add(cid)
        cj_dict[cid].add(jid)

neg_and_app = {
    'data': (
        dict(C_app_dict),
        dict(J_app_dict),
        dict(uc_dict),
        dict(uj_dict),
        dict(jc_dict),
        dict(cj_dict),
        app_times_list
    )
}
neg_path = os.path.join(OUT_DIR, 'neg_and_app.pickle')
with open(neg_path, 'wb') as f:
    pickle.dump(neg_and_app, f)
print(f"  neg_and_app.pickle 已保存 -> {neg_path}")

mapping_path = os.path.join(OUT_DIR, 'mappings.pickle')
with open(mapping_path, 'wb') as f:
    pickle.dump({
        'person2id': person2id,
        'id2person': id2person,
        'firm2id': firm2id,
        'id2firm': id2firm,
        'title2id': title2id,
        'id2title': id2title,
        'title_to_isco': title_to_isco,
        'company_normalize_level': COMPANY_NORMALIZE_LEVEL,
    }, f)
print(f"  mappings.pickle 已保存 -> {mapping_path}")

train_seen_companies = set()
train_seen_jobs = set()
future_companies_unique = set()
future_jobs_unique = set()
for uid in valid_users:
    for jid, cid, tid in user_sequences[uid]:
        if tid <= train_until_tid:
            train_seen_companies.add(cid)
            train_seen_jobs.add(jid)
        else:
            future_companies_unique.add(cid)
            future_jobs_unique.add(jid)

future_company_labels = sum(len(vals) for by_time in user_future_companies.values() for vals in by_time.values())
future_job_labels = sum(len(vals) for by_time in user_future_jobs.values() for vals in by_time.values())
meta = {
    'data_dir': DATA_DIR,
    'out_dir': OUT_DIR,
    'train_split_year': TRAIN_SPLIT_YEAR,
    'year_base': YEAR_BASE,
    'min_careers': MIN_CAREERS,
    'max_careers': MAX_CAREERS,
    'job_granularity': JOB_GRANULARITY,
    'company_vocab': COMPANY_VOCAB,
    'company_normalize_level': COMPANY_NORMALIZE_LEVEL,
    'company_raw_unique': raw_firm_unique,
    'company_normalized_unique': norm_firm_unique,
    'company_alias_examples': firm_alias_examples,
    'company_min_freq': COMPANY_MIN_FREQ,
    'company_topk': COMPANY_TOPK,
    'company_low_freq_mode': COMPANY_LOW_FREQ_MODE,
    'skipped_company_rows': skipped_company_rows,
    'user_cnt': user_cnt,
    'comp_cnt': comp_cnt,
    'job_cnt': job_cnt,
    'time_cnt': time_cnt,
    'valid_users': len(valid_users),
    'train_users': len(train_users),
    'test_users': len(test_user_seed),
    'quadruples': len(head_list),
    'graph_edges': len(src_all),
    'train_seen_companies': len(train_seen_companies),
    'train_seen_jobs': len(train_seen_jobs),
    'future_company_unique': len(future_companies_unique),
    'future_job_unique': len(future_jobs_unique),
    'future_company_unseen': len(future_companies_unique - train_seen_companies),
    'future_job_unseen': len(future_jobs_unique - train_seen_jobs),
    'future_company_labels': future_company_labels,
    'future_job_labels': future_job_labels,
}
meta_path = os.path.join(OUT_DIR, 'preprocess_meta.json')
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(
        meta,
        f,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        default=lambda o: int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else str(o),
    )
print(f"  preprocess_meta.json 已保存 -> {meta_path}")

# ============================================================
# 12. 汇总统计
# ============================================================
print("\n" + "=" * 60)
print("预处理完成！生成的文件：")
for fn in ['quad.pickle', 'TKG.npz', 'train_data.pickle', 'test_data.pickle', 'neg_and_app.pickle', 'mappings.pickle', 'preprocess_meta.json']:
    fpath = os.path.join(OUT_DIR, fn)
    size_mb = os.path.getsize(fpath) / 1024 / 1024
    print(f"  {fn:30s}  {size_mb:.2f} MB")

print("\n统计摘要：")
print(f"  user_cnt  = {user_cnt}")
print(f"  comp_cnt  = {comp_cnt}")
print(f"  job_cnt   = {job_cnt}")
print(f"  time_cnt  = {time_cnt}  (年份 {YEAR_BASE} ~ {YEAR_BASE + time_cnt - 1})")
print(f"  有效用户  = {len(valid_users):,}")
print(f"  训练用户  = {len(train_users):,}")
print(f"  测试用户  = {len(test_user_seed):,}")
print(f"  四元组数  = {len(head_list):,}")
print(f"  图边数    = {len(src_all):,}")
print(f"  训练期公司数 = {len(train_seen_companies):,}")
print(f"  未来测试公司数 = {len(future_companies_unique):,}, 未见过 = {len(future_companies_unique - train_seen_companies):,}")
print(f"  训练期 job 数 = {len(train_seen_jobs):,}")
print(f"  未来测试 job 数 = {len(future_jobs_unique):,}, 未见过 = {len(future_jobs_unique - train_seen_jobs):,}")
print(f"\n接下来请运行: python DAT_TGN.py")
