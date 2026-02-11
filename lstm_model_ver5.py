# ✅ 完整 LSTM 系统代码（一次性全部、每行注释、余弦相似度、修复 float32 报错）
# 包含：模型定义、KNN、训练集、训练、测试、realcase、DRL构建、main()

import os  # 操作文件路径
import json  # 读取保存 json 文件
import numpy as np  # 数值计算工具包
import random  # 随机工具
import torch  # PyTorch 框架
import torch.nn as nn  # 神经网络工具
from torch.utils.data import Dataset, DataLoader  # 自定义数据集与加载器
from sklearn.metrics.pairwise import cosine_similarity  # 用于计算余弦相似度

# ========== 配置参数 ==========
CONFIG = {
    "root_dir": "video_dataset",  # 原始数据目录
    "data_dir": "lstmdata",  # 输出保存目录
    "history_len": 3,  # 输入历史长度 H
    "predict_len": 1,  # 预测未来长度 P
    "max_samples": 10000,  # 最大样本数
    "train_ratio": 0.97,  # 训练比例
    "batch_size": 64,  # 批大小
    "hidden_size": 128,  # LSTM隐藏层维度
    "num_epochs": 200,  # 训练轮数
    "learning_rate": 0.001,  # 学习率
    "scale": 1000,  # 缩放因子
    "neighbor_k": 5,  # 最近邻数量
    "target_start_day": 5,  # 构建realcase起始时间
    "feature_path": "video_dataset/video_features.json"  # 视频特征文件路径
}
#min_pop_zipf = zipf_min_popularity(N=500, theta=0.271)/2
def zipf_min_popularity(N, theta):
    """
    计算 Zipf 分布中第 N 位（最小人气度）的视频归一化人气度。

    参数:
    - N: 视频总数（即第 N 名是最后一名）
    - theta: Zipf 分布参数

    返回:
    - 最末位（第 N 名）的视频人气度值
    """
    H_N_theta = sum(1 / (i ** theta) for i in range(1, N + 1))
    min_popularity = (1 / (N ** theta)) / H_N_theta
    return min_popularity

# ========== 模型定义 ==========
class LSTMDeltaPredictor(nn.Module):
    def __init__(self, input_size=CONFIG["history_len"], hidden_size=128, output_size=CONFIG["predict_len"]):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)  # LSTM网络
        self.fc = nn.Linear(hidden_size, output_size)  # 输出全连接层

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])  # 使用最后一个时间步隐藏状态输出预测

# ========== 自定义数据集 ==========
class LSTMDeltaDataset(Dataset):
    def __init__(self, path, scale=1):
        with open(path) as f:
            self.samples = json.load(f)
        self.scale = scale

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x = np.array(s["x"], dtype=np.float32)
        y = np.array(s["y"], dtype=np.float32)
        y0 = x[-1][1]  # 当前最后一天pop
        dy = (y - y0) * self.scale
        x[:, 1] *= self.scale
        return torch.tensor(x), torch.tensor(dy, dtype=torch.float32), s["video_id"]


def read_lstm_model(model_path='lstmdata/lstm_model.pth'):
    """
    从 lstm_model_ver4 中导入 LSTMDeltaPredictor 并加载权重。

    参数：
    - model_path: 保存的模型路径

    返回：
    - model: 加载好的模型（已设为 eval 模式）
    """
    model = LSTMDeltaPredictor()  # 从模块中实例化
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    return model

def read_global_video_data():
    with open(os.path.join(CONFIG["root_dir"], "day_popularity.json")) as f: r_global_pop = json.load(f)
    with open(os.path.join(CONFIG["root_dir"], "day_ages.json")) as f: r_global_ages = json.load(f)
    with open(os.path.join(CONFIG["root_dir"], "day_hint_levels.json")) as f: r_global_hints = json.load(f)
    with open(os.path.join(CONFIG["root_dir"], "video_id_map.json")) as f: r_global_vid_map = json.load(f)
    r_global_feature_map = load_feature_map(CONFIG["feature_path"])
    return r_global_vid_map, r_global_pop, r_global_ages, r_global_hints, r_global_feature_map

# ========== 加载视频特征 ==========
def load_feature_map(path):
    with open(path, 'r') as f:
        return json.load(f)

# ========== KNN相似邻居查找 ==========
def compute_all_cosine_neighbors(vid_map, feature_map, day, k):
    valid_ids = [vid for vid, seq in vid_map.items() if day < len(seq) and seq[day] >= 0]
    feats = [feature_map[str(vid)] for vid in valid_ids if str(vid) in feature_map]
    if not feats:
        return {}
    sim_matrix = cosine_similarity(np.array(feats))
    neighbors_map = {}
    for i, vid in enumerate(valid_ids):
        sims = list(enumerate(sim_matrix[i]))
        sims = sorted(sims, key=lambda x: -x[1])
        neighbors_map[vid] = [valid_ids[j] for j, _ in sims[1:k+1]]
    return neighbors_map

# ========== 构建输入序列 ==========
def fix_age(x):
    for i in range(len(x)):
        if x[i][0] == 0:
            for j in range(i): x[j][0] = j - i
            for j in range(i + 1, len(x)): x[j][0] = j - i
            break
    return x

def is_y_valid(id_seq, y_days):
    return all(0 <= id_seq[d] for d in y_days if d < len(id_seq))
"""
def find_similar_video_ids(vid, feature_map, k=5):
    if str(vid) not in feature_map:
        return []
    vid_feat = np.array([feature_map[str(vid)]])
    all_vids = [v for v in feature_map if v != str(vid)]
    all_feats = np.array([feature_map[v] for v in all_vids])
    sim_scores = cosine_similarity(vid_feat, all_feats)[0]
    sorted_vids = sorted(zip(all_vids, sim_scores), key=lambda x: -x[1])
    return [int(v) for v, _ in sorted_vids[:k]]
"""
def find_similar_video_ids(vid, feature_map, vid_map, start_day, window_len, k=5):
    """
    ✅ 找出与 vid 最相似、且在指定时间窗口内所有天都有效的前 k 个视频

    参数：
    - vid: 当前视频 ID
    - feature_map: 所有视频的特征向量字典 {video_id(str): feature_vector(list)}
    - vid_map: 所有视频的全局索引序列 {video_id(str): [idx0, idx1, ...]}
    - start_day: 当前窗口的起始 day（S）
    - window_len: 要求的视频索引序列连续有效的天数（通常为 H）
    - k: 返回的视频数量

    返回：
    - valid_neighbors: 满足条件的相似视频 ID 列表，最多 k 个
    """
    if str(vid) not in feature_map:
        return []  # 如果当前视频不在特征图中，直接返回空列表

    # 当前视频的特征向量，shape: (1, feature_dim)
    vid_feat = np.array([feature_map[str(vid)]])

    # 所有其他视频的 ID 列表（排除自身）
    all_vids = [v for v in feature_map if v != str(vid)]

    # 获取其他视频的特征矩阵，shape: (n_video-1, feature_dim)
    all_feats = np.array([feature_map[v] for v in all_vids])

    # 计算余弦相似度，返回 shape: (n_video-1,)
    sim_scores = cosine_similarity(vid_feat, all_feats)[0]

    # 对所有视频按相似度从高到低排序
    sorted_vids = sorted(zip(all_vids, sim_scores), key=lambda x: -x[1])

    valid_neighbors = []  # 存储最终满足条件的 video_id 列表

    # 遍历所有相似视频（按相似度排序）
    for v, _ in sorted_vids:
        if v not in vid_map:
            continue  # 如果视频不在视频索引映射中，跳过

        id_seq = vid_map[v]  # 当前相似视频的全局 index 序列

        if len(id_seq) < start_day + window_len:
            continue  # 如果长度不足以覆盖整个窗口，跳过

        # 检查从 start_day 到 start_day+window_len 的每一天是否有有效索引（即 >= 0）
        window_valid = all(id_seq[start_day + i] >= 0 for i in range(window_len))
        if window_valid:
            valid_neighbors.append(int(v))  # 满足条件则加入结果
        if len(valid_neighbors) >= k:
            break  # 找够 k 个了就停止

    return valid_neighbors  # 返回最终 k 个有效的相似视频




def fill_missing_by_similarity(missing_day, sim_vids, pop, ages, hints, vid_map):
    vals = []
    for sim_vid in sim_vids:
        if str(sim_vid) in vid_map and missing_day < len(vid_map[str(sim_vid)]):
            sim_idx = vid_map[str(sim_vid)][missing_day]
            if sim_idx >= 0:
                vals.append([ages[missing_day][sim_idx],
                             pop[missing_day][sim_idx],
                             hints[missing_day][sim_idx]])
    if not vals:
        return None
    return np.mean(vals, axis=0).tolist()



def construct_x_with_separated_functions(vid, id_seq, pop, ages, hints, x_days,S, H, feature_map, vid_map, k=5):
    """
    ✅ 使用分离逻辑：先找相似视频，再用其数据补齐缺失项

    参数：
    - vid: 当前视频 ID
    - id_seq: 当前视频每天的索引序列
    - pop, ages, hints: 全局原始数据
    - x_days: 当前窗口的时间序列（共 H 天）
    - H: 历史长度，用于 age 填充计算
    - feature_map: 所有视频特征向量
    - vid_map: 所有视频对应的索引序列
    - k: 相似视频个数

    返回：
    - x: 填充后的输入序列（长度 H，每项为 [age, pop, hint]），或 None（无法填充）
    """
    x = []
    sim_vids = find_similar_video_ids(vid, feature_map, vid_map, S, H, k=5)  # 找到 k 个相似视频

    for j, d in enumerate(x_days):
        if 0 <= d < len(id_seq) and id_seq[d] >= 0:  # 当前 day 有效，直接取值
            idx = id_seq[d]
            x.append([ages[d][idx], pop[d][idx], hints[d][idx]])
        else:
            # 缺失的 day，尝试用相似视频的均值填补
            filled = fill_missing_by_similarity(d, sim_vids, pop, ages, hints, vid_map)
            if not filled:
                return None  # 相似视频也无法填补，跳过该样本
            x.append([j - H, filled[1], filled[2]])  # age 用 j-H 表示时间位置偏移
    return fix_age(x)  # 归一化 age（遇到 age=0 时设置前面为负数）


def construct_y(id_seq, pop, y_days):
    return [pop[d][id_seq[d]] for d in y_days]

def extract_sample_at_time_updated(vid, id_seq, pop, ages, hints, H, P, S, feature_map, vid_map, k=5):
    """
    ✅ 用分离函数构造样本：用于训练集/realcase 构建

    参数：
    - vid: 当前视频 ID
    - id_seq: 当前视频索引序列 ["1234"] = [18, 21, 22, 23, 25, 28, -1, -1, -1, ...]
    - pop, ages, hints: 全局原始数据
    - H: 历史长度
    - P: 预测长度
    - S: 当前窗口起始时间
    - feature_map: 所有视频特征
    - vid_map: 全部 video_id 索引映射
    - k: 相似视频数量

    返回：
    - sample 字典或 None（无法构建）
    """
    if len(id_seq) < S + H + P:
        return None  # 当前视频生命周期不足，跳过

    x_days = list(range(S, S + H))  # 输入区间
    y_days = list(range(S + H, S + H + P))  # 预测区间

    if not is_y_valid(id_seq, y_days):  # y 不能有缺失
        return None

    x = construct_x_with_separated_functions(vid, id_seq, pop, ages, hints, x_days,S, H, feature_map, vid_map, k)
    if x is None:
        return None

    y = construct_y(id_seq, pop, y_days)  # 取目标值
    return {"video_id": int(vid), "x": x, "y": y}

def extract_sample_at_time(vid, id_seq, pop, ages, hints, H, P, S, feature_map, vid_map, k=5):
    """
    ✅ 用分离函数构造样本：用于训练集/realcase 构建

    参数：
    - vid: 当前视频 ID
    - id_seq: 当前视频索引序列 ["1234"] = [18, 21, 22, 23, 25, 28, -1, -1, -1, ...]
    - pop, ages, hints: 全局原始数据
    - H: 历史长度
    - P: 预测长度
    - S: 当前窗口起始时间
    - feature_map: 所有视频特征
    - vid_map: 全部 video_id 索引映射
    - k: 相似视频数量

    返回：
    - sample 字典或 None（无法构建）
    """

    x_days = list(range(S, S + H))  # 输入区间
    y_days = list(range(S + H, S + H + P))  # 预测区间

    if id_seq[S+H]<0:  # y 不能有缺失
        #print('y is not valid')
        return None

    x = construct_x_with_separated_functions(vid, id_seq, pop, ages, hints, x_days,S, H, feature_map, vid_map, k)
    if x is None:
        return None

    y = construct_y(id_seq, pop, y_days)  # 取目标值
    return {"video_id": int(vid), "x": x, "y": y}

# ========== JSON 写入 float 修复 ==========
def convert(o):
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, list): return [convert(i) for i in o]
    if isinstance(o, dict): return {k: convert(v) for k, v in o.items()}
    return o

# ========== 构建训练集 ==========
def build_train_dataset(cfg):
    with open(os.path.join(cfg["root_dir"], "day_popularity.json")) as f: pop = json.load(f)
    with open(os.path.join(cfg["root_dir"], "day_ages.json")) as f: ages = json.load(f)
    with open(os.path.join(cfg["root_dir"], "day_hint_levels.json")) as f: hints = json.load(f)
    with open(os.path.join(cfg["root_dir"], "video_id_map.json")) as f: vid_map = json.load(f)
    feature_map = load_feature_map(cfg["feature_path"])
    
    H, P, K = cfg["history_len"], cfg["predict_len"], cfg["neighbor_k"]
    all_samples = []

    for vid, id_seq in vid_map.items():
        valid_days = [i for i in range(len(id_seq)) if id_seq[i] >= 0]
        if len(valid_days) < H + P:
            continue
        for i in range(len(valid_days) - (H + P) + 1):
            s = valid_days[i]
            sample = extract_sample_at_time_updated(vid, id_seq, pop, ages, hints, H, P, s, feature_map, vid_map, K)
            if sample:
                all_samples.append(sample)

    random.shuffle(all_samples)
    all_samples = all_samples[:cfg["max_samples"]]
    n_train = int(len(all_samples) * cfg["train_ratio"])

    os.makedirs(cfg["data_dir"], exist_ok=True)
    json.dump(all_samples[:n_train], open(os.path.join(cfg["data_dir"], "train.json"), "w"), indent=2)
    json.dump(all_samples[n_train:], open(os.path.join(cfg["data_dir"], "test.json"), "w"), indent=2)
    print(f"✅ 构建训练集完成：训练 {n_train} 条，测试 {len(all_samples) - n_train} 条")


# ========== 模型训练 ==========
def train_model(cfg):
    loader = DataLoader(LSTMDeltaDataset(os.path.join(cfg["data_dir"], "train.json"), scale=cfg["scale"]),
                        batch_size=cfg["batch_size"], shuffle=True)
    model = LSTMDeltaPredictor(input_size=cfg["history_len"], hidden_size=cfg["hidden_size"], output_size=cfg["predict_len"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    loss_fn = nn.MSELoss()
    penalty_lambda = 10.0
    for epoch in range(1, cfg["num_epochs"] + 1):
        model.train()
        total_loss = 0
        for x, dy, _ in loader:
            pred = model(x)
            loss = loss_fn(pred, dy)
            penalty = 0.0
            base = x[:, -1, 1]
            pop = base.clone()
            for t in range(cfg["predict_len"]):
                delta = pred[:, t]
                pop += delta
                penalty += torch.relu(-pop).mean()
            total = loss + penalty_lambda * penalty
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
            total_loss += total.item() * len(x)
        print(f"[Epoch {epoch}] Loss+Penalty: {total_loss / len(loader.dataset):.6f}")
    torch.save(model.state_dict(), os.path.join(cfg["data_dir"], "lstm_model.pth"))
    print("✅ 模型训练完成")

# ========== 构建realcase ==========
def build_realcase_data(cfg):

    # ✅ 1. 加载全局原始数据
    with open(os.path.join(cfg["root_dir"], "day_popularity.json")) as f:
        pop = json.load(f)
    with open(os.path.join(cfg["root_dir"], "day_ages.json")) as f:
        ages = json.load(f)
    with open(os.path.join(cfg["root_dir"], "day_hint_levels.json")) as f:
        hints = json.load(f)
    with open(os.path.join(cfg["root_dir"], "video_id_map.json")) as f:
        vid_map = json.load(f)
    feature_map = load_feature_map(cfg["feature_path"])

    # ✅ 2. 参数初始化
    S = cfg["target_start_day"]
    H, P, K = cfg["history_len"], cfg["predict_len"], cfg["neighbor_k"]
    target_day = S + H  # 第 H 天结束后要预测的起始天
    real_samples = []

    # ✅ 3. 提前筛选出在第 S+H 天有有效索引的视频
    valid_vids = [
        vid for vid, id_seq in vid_map.items()
        if len(id_seq) > target_day and id_seq[target_day] >= 0
    ]

    # ✅ 4. 对筛选出的视频构建样本
    for vid in valid_vids:
        id_seq = vid_map[vid]
        sample = extract_sample_at_time(
            vid=int(vid),
            id_seq=id_seq,
            pop=pop,
            ages=ages,
            hints=hints,
            H=H, P=P, S=S,
            feature_map=feature_map,
            vid_map=vid_map,
            k=K
        )
        if isinstance(sample, dict):  # 只保留构建成功的
            real_samples.append(sample)

    # ✅ 5. 保存结果
    os.makedirs(cfg["data_dir"], exist_ok=True)
    out_path = os.path.join(cfg["data_dir"], "realcase_data.json")
    json.dump(real_samples, open(out_path, "w"), indent=2)

    # ✅ 6. 输出统计信息
    print(f"✅ realcase 构建完成，共 {len(real_samples)} 条（S={S}, target_day={target_day}）")



# ========== 测试 realcase ==========
def test_on_realcase(cfg):
    scale = cfg["scale"]
    with open(os.path.join(cfg["data_dir"], "realcase_data.json")) as f:
        samples = json.load(f)
    model = LSTMDeltaPredictor(input_size=cfg["history_len"], hidden_size=cfg["hidden_size"], output_size=cfg["predict_len"])
    model.load_state_dict(torch.load(os.path.join(cfg["data_dir"], "lstm_model.pth")))
    model.eval()
    results = []
    with torch.no_grad():
        for s in samples:
            x = np.array(s["x"], dtype=np.float32)
            x[:, 1] *= scale
            x_tensor = torch.tensor(x).unsqueeze(0)
            delta_pred = model(x_tensor).squeeze(0).numpy() / scale
            base_pop = x[-1][1] / scale
            pred_pop = []
            for delta in delta_pred:
                delta = max(delta, -base_pop)
                base_pop += delta
                pred_pop.append(base_pop)
            results.append({"video_id": s["video_id"], "ground_truth": s["y"], "prediction": pred_pop})
    json.dump([convert(r) for r in results], open(os.path.join(cfg["data_dir"], "realcase_predictions.json"), "w"), indent=2)
    print("✅ realcase 测试完成")


def build_drl_scenario_data(cfg):
    """
    ✅ 构建 DRL scenario 数据集（基于 intelligent 补全）：
    - 对每个时间窗口内所有视频：
        - 前 H 天调用 extract_sample_at_time_updated 进行智能补全
        - 后 P 天保持原始数据，不做补全
        - 补不上或缺失统一填 -3
    """

    # === 读取配置参数 ===
    root = cfg["root_dir"]
    H, P, K = cfg["history_len"], cfg["predict_len"], cfg["neighbor_k"]
    window_size = H + P  # 每个 scenario 的时间长度

    # === 加载原始数据文件 ===
    with open(os.path.join(root, "day_popularity.json")) as f: pop = json.load(f)
    with open(os.path.join(root, "day_ages.json")) as f: ages = json.load(f)
    with open(os.path.join(root, "day_hint_levels.json")) as f: hints = json.load(f)
    with open(os.path.join(root, "video_id_map.json")) as f: vid_map = json.load(f)
    with open(cfg["feature_path"], "r") as f: feature_map = json.load(f)

    total_days = len(pop)
    scenario_by_day = []  # 存放所有窗口的结果

    # === 遍历所有起始时间 S ===
    for S in range(total_days - window_size + 1):
        video_entries = []  # 当前窗口所有视频条目

        for vid_str, id_seq in vid_map.items():
            vid = int(vid_str)

            # 跳过生命周期不足的视频
            if len(id_seq) < S + window_size:
                continue

            # 默认填 -3（失败时使用）
            age_list, pop_list, hint_list = [-3]*window_size, [-3.0]*window_size, [-3]*window_size

            # 尝试补全前 H 天（调用 sample 构造）
            sample = extract_sample_at_time_updated(
                vid=vid,
                id_seq=id_seq,
                pop=pop,
                ages=ages,
                hints=hints,
                H=H, P=P, S=S,
                feature_map=feature_map,
                vid_map=vid_map,
                k=K
            )

            # === Step 1: 补全前 H 天 ===
            if sample:
                for t in range(H):
                    age_list[t] = sample["x"][t][0]
                    pop_list[t] = sample["x"][t][1]
                    hint_list[t] = sample["x"][t][2]

            # === Step 2: 后 P 天直接从原始数据中提取 ===
            for t in range(H, window_size):
                day = S + t
                idx = id_seq[day]
                if idx >= 0:
                    age_list[t] = ages[day][idx]
                    pop_list[t] = pop[day][idx]
                    hint_list[t] = hints[day][idx]

            # === Step 3: 构造当前视频条目 ===
            video_entries.append({
                "video_id": vid,
                "ages": age_list,
                "popularity": pop_list,
                "hints": hint_list,
                "features": feature_map[str(vid)]
            })

        # === 当前窗口加入 scenario 列表 ===
        scenario_by_day.append({
            "start_day": S,
            "videos": video_entries
        })

    # === 保存输出 JSON 文件 ===
    os.makedirs(cfg["data_dir"], exist_ok=True)
    out_path = os.path.join(cfg["data_dir"], "drl_scenario_data.json")
    with open(out_path, "w") as f:
        json.dump(scenario_by_day, f, indent=2)

    # === 打印统计信息 ===
    total_video_entries = sum(len(s["videos"]) for s in scenario_by_day)
    avg_per_window = total_video_entries / len(scenario_by_day) if scenario_by_day else 0

    print(f"📊 总窗口数：{len(scenario_by_day)}")
    print(f"📦 视频总数：{total_video_entries}")
    print(f"📈 每窗口平均视频数：{avg_per_window:.2f}")
    print("✅ DRL scenario 数据构建完成（含智能补全）")



def evaluate_realcase_predictions(
    pred_file='lstmdata/realcase_predictions.json',
    print_top_n=10
):
    """
    ✅ 仅计算每个视频 P=1 的第一天的预测误差（差值 & 相对百分比）

    参数：
    - pred_file: 预测结果文件路径
    - print_top_n: 显示误差最严重的前 N 个视频

    返回：
    - results: 每个视频的第一天误差和误差百分比
    - avg_rel_error: 平均相对误差（第一天）
    """
    import json
    import numpy as np

    with open(pred_file, 'r') as f:
        data = json.load(f)

    results = []
    total_rel_error = 0.0
    total_count = 0

    for entry in data:
        vid = entry['video_id']
        y_true = entry['ground_truth'][0]
        y_pred = entry['prediction'][0]
        diff = y_pred - y_true

        if abs(y_true) > 1e-6:
            rel_error = abs(diff) / abs(y_true)
        else:
            rel_error = 0.0

        results.append({
            "video_id": vid,
            "diff": diff,
            "rel_error_percent": rel_error * 100
        })

        print(f"🟢 Video {vid}: Diff = {diff:.6f}, Relative = {rel_error * 100:.2f}%")
        if(rel_error<0):
            rel_error*=-1
        total_rel_error += rel_error
        total_count += 1

    avg_rel_error = total_rel_error / total_count if total_count > 0 else 0.0
    print(f"\n📊 第一预测天的平均相对误差：{avg_rel_error * 100:.2f}%")

    # 按差值绝对值排序
    results_sorted = sorted(results, key=lambda x: -abs(x['diff']))
    print(f"\n🔥 差值最大前 {print_top_n} 个视频：")
    for i in range(min(print_top_n, len(results_sorted))):
        r = results_sorted[i]
        print(f"🔴 Video {r['video_id']}: Diff = {r['diff']:.6f}, Relative = {r['rel_error_percent']:.2f}%")

    return results, avg_rel_error







# ========== 主流程入口 ==========
def main(cfg):
    build_train_dataset(cfg)
    train_model(cfg)
    build_realcase_data(cfg)
    test_on_realcase(cfg)
    build_drl_scenario_data(cfg)
    print("✅ 所有流程执行完成")
    evaluate_realcase_predictions()


#main(CONFIG)