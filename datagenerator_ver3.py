import json
import numpy as np
import random
"""
此版本添加了 视频的特征赋予代码，特征由movielens 数据集提取
"""
num_day=50
num_video_init=500
num_ver=7
num_server=10
num_remove=50
#global_bitrates=np.array([0.75, 1.05, 1.75, 2.35, 3.0, 4.3, 5.8][:num_ver], dtype=np.float32) #netflix
#global_bitrates=np.array([0.3, 0.7, 1.5, 2.5, 4.0, 8.0, 12.0][:num_ver], dtype=np.float32) #ibm
#270 360 480 540 720 1080 4k
global_bitrates=np.array([1, 1.5, 2.5, 4, 5, 6.5, 8][:num_ver], dtype=np.float32) #YouTuBe

def generate_video_feature_vectors(video_id_map, feature_dim=20, seed=42,
                                   movielens_json_path="movie_genre_multihot.json",
                                   max_items=20000):
    """
    为每个 video_id 从 MovieLens 的多热编码中随机分配一个特征向量。

    参数：
    - video_id_map: dict，系统中所有视频 ID 映射
    - feature_dim: int，特征维度，默认为 MovieLens 的 20 维
    - seed: int，随机种子
    - movielens_json_path: str，包含 "movie_multihot" 的 JSON 路径
    - max_items: int，最多从 MovieLens 数据中读取的数量

    返回：
    - feature_map: dict，{video_id: 多热向量列表}
    """
    with open(movielens_json_path, 'r') as f:
        data = json.load(f)

    all_items = list(data["movie_multihot"].items())
    random.seed(seed)
    random.shuffle(all_items)
    selected = all_items[:max_items]
    feature_pool = [v for _, v in selected]

    np.random.seed(seed)
    feature_map = {}
    for vid in video_id_map.keys():
        idx = np.random.randint(0, len(feature_pool))
        feature_map[vid] = feature_pool[idx]

    return feature_map


def save_video_features(feature_map, save_dir="video_dataset", filename="video_features.json"):
    """
    保存视频特征向量为 JSON 文件。

    参数：
    - feature_map: dict，视频 ID 到特征向量的映射
    - save_dir: str，保存目录
    - filename: str，保存文件名
    """
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    with open(path, 'w') as f:
        json.dump(feature_map, f, indent=2)
    print(f"✅ 已保存视频特征向量文件: {path}")

import numpy as np

def generate_version_pop(n_video, n_days, n_ver, sigma_ratio=0.15, alpha_scale=20, seed=1):
    """
    使用高斯分布生成版本人气度张量 [n_video, n_days, n_ver]，中间版本最热门。

    参数：
    - n_video: 视频数量
    - n_days: 天数
    - n_ver: 版本数量
    - sigma_ratio: σ/版本数，用于控制集中程度，默认 0.25 → σ = n_ver/4
    - alpha_scale: Dirichlet α 缩放系数，控制采样集中程度
    - seed: 随机种子

    返回：
    - version_popularity_tensor: shape = [n_video, n_days, n_ver]
    """
    np.random.seed(seed)
    
    # 构造高斯 base weight
    HPV=n_ver-1
    MPV=(n_ver+1) //2
    LPV=1
    center = HPV
    sigma = 1#n_ver * sigma_ratio
    x = np.arange(n_ver)
    
    #base_weights = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    #base_weights /= base_weights.sum()

    base_weights = (1 / (sigma * np.sqrt(2 * np.pi))) * \
               np.exp(-0.5 * ((x - center) / sigma) ** 2)
    # Dirichlet 参数 α
    alpha = base_weights * alpha_scale

    # 执行 Dirichlet 采样
    total_samples = n_video * n_days
    samples = np.random.dirichlet(alpha, size=total_samples)
    version_popularity_tensor = samples.reshape(n_video, n_days, n_ver)

    return version_popularity_tensor




def get_server_info(n_servers=10, total_storage_budget=10000, bandwidth_per_server=500):
    """
    生成服务器的存储限制和带宽限制
    """
    np.random.seed(1)
    weights = np.random.uniform(0.5, 2, size=n_servers)
    weights /= weights.sum()
    storage_limits = total_storage_budget * weights
    total_bandwidth_budget=bandwidth_per_server*n_servers
    bw_weights=np.full(n_servers,0.1)#np.random.uniform(0.5, 2, size=n_servers)#
    bw_weights /= bw_weights.sum()
    bandwidth_limits = total_bandwidth_budget*bw_weights
    return storage_limits, bandwidth_limits

def generate_video_info(n_video, n_ver=7):
    """
    生成每个视频的基础信息，包括：
    - 每个版本的比特率（单位 Mbps）
    - 每个视频的时长（单位 秒）
    - 每个版本的带宽需求（单位 Mbps）
    - 每个版本的存储需求（单位 GB）

    参数：
    - n_video: 视频总数
    - n_ver: 每个视频的版本数（不同码率），默认为 7

    返回：
    - bitrates: 各版本比特率数组，shape = (n_ver,)
    - video_length: 每个视频的时长数组，shape = (n_video,)
    - bandwidth_usage: 每个视频各版本的码率矩阵，shape = (n_video, n_ver)
    - storage_size: 每个视频各版本的存储需求，shape = (n_video, n_ver)，单位为 GB
    """

    # 1️⃣ 设置版本比特率：按常用码率从低到高列出，截断为 n_ver 个
    bitrates = global_bitrates
    # 示例：n_ver=5 时，bitrates = [0.3, 0.7, 1.5, 2.5, 5.0]
    np.random.seed(1)
    # 2️⃣ 为每个视频生成一个播放时长，单位为秒，范围为 120~10800 秒（1分钟到2小时）
    video_length = np.random.uniform(600, 10800, n_video).astype(np.float32)
    # 示例：n_video=3 时，可能得到 [3200.4, 870.6, 10233.8]

    # 3️⃣ 构造每个视频的码率矩阵：复制 bitrates 为 n_video 行
    #     得到每个视频每个版本的码率（单位 Mbps），shape = (n_video, n_ver)
    bandwidth_usage = np.tile(bitrates, (n_video, 1))
    # 示例（n_video=2, n_ver=3）:
    # [[0.3, 0.7, 1.5],
    #  [0.3, 0.7, 1.5]]

    # 4️⃣ 计算每个视频每个版本的存储大小（单位：GB）#     存储公式 = (码率 Mbps × 时长 秒) / (8 × 1024)
    #     - 先转换成 Mbit: Mbps × 秒 #     - 再转为 GB: 除以 (8 × 1024) → 因为 1 GB = 8 × 1024 Mbit
    storage_size = (bandwidth_usage * video_length[:, np.newaxis]) / (8 * 1024)
    # video_length[:, np.newaxis] 使其变为 shape=(n_video,1)，与 bandwidth_usage 广播乘法

    return bitrates, video_length, bandwidth_usage, storage_size




"""
def generate_vmaf_matrix(bitrates, num_videos, vmaf_max=100.0, vmaf_min=27.0, noise_std=1.0, seed=None):
"""
"""
    基于等间距 base + noise 生成 VMAF 分数矩阵，并强制每个视频的最高版本为100。

    参数：
    - bitrates: 一维 array，只用于确定版本数
    - num_videos: 视频数量
    - vmaf_max/vmaf_min: VMAF 范围
    - noise_std: 扰动标准差
    - seed: 随机种子

    返回：
    - vmaf_matrix: [num_videos, num_ver]
"""
"""
    if seed is not None:
        np.random.seed(seed)

    num_ver = len(bitrates)
    base_vmaf = np.linspace(vmaf_min, vmaf_max, num_ver)

    vmaf_matrix = np.tile(base_vmaf, (num_videos, 1))  # [num_videos, num_ver]
    noise = np.random.normal(loc=0.0, scale=noise_std, size=vmaf_matrix.shape)
    vmaf_matrix += noise
    vmaf_matrix = np.clip(vmaf_matrix, vmaf_min, vmaf_max)

    # 保证递增排序后最高版本为100.0
    vmaf_matrix = np.sort(vmaf_matrix, axis=1)
    vmaf_matrix[:, -1] = vmaf_max  # 强制最高版本为满分

    return vmaf_matrix
"""



import numpy as np

def generate_vmaf_matrix(bitrates, num_videos, vmaf_max=100.0, vmaf_min=30.0, noise_std=1.0, seed=None):

    """
    为每个视频生成逐版本 VMAF 分数，满足：
    - 每行递增：v_0 <= v_1 <= ... <= v_5 <= 100
    - 每个版本采样值 ∈ [mean - 7, mean + 7] 范围
    - 每个视频单独控制，不做排序或跨视频检查
    - 参数保留不动，用于接口兼容

    返回：
    - vmaf_matrix: [num_videos, num_ver]，每行递增，最后一列为 100
    """

    if seed is not None:
        np.random.seed(seed)
    np.random.seed(1)
    num_ver = len(bitrates)
    assert num_ver == 7, "当前版本数必须为7（最后一个为100）"
    mean_template = [52, 58, 72, 79, 85, 91] #YouTuBe
    #mean_template = [27, 44, 57, 63, 84, 91] #ibm
    #mean_template = [43, 57, 68, 78, 81, 88] #netflix
    std_dev = 14.0

    vmaf_matrix = np.zeros((num_videos, num_ver))
    vmaf_matrix[:, -1] = 100.0  # 最后一列直接设为100

    for i in range(num_videos):
        for j in range(num_ver - 2, -1, -1):  # 从 v5 到 v0 依次生成
            upper_bound = vmaf_matrix[i, j + 1]
            mean = mean_template[j]
            lower_limit = mean - std_dev
            upper_limit = min(mean + std_dev, upper_bound)

            # 防止无法采样（极端情况）
            if lower_limit > upper_limit:
                lower_limit = upper_bound - 0.1  # 小范围 fallback

            while True:
                val = np.random.normal(loc=mean, scale=std_dev)
                if lower_limit <= val <= upper_limit:
                    vmaf_matrix[i, j] = val
                    break

    return vmaf_matrix




def generate_video_popularity(n_video, zipf_param=0.5):
    """
    基于 Zipf 分布生成人气度
    """
    ranks = np.arange(1, n_video + 1)
    weights = ranks ** (-zipf_param)
    return weights / weights.sum()

def compute_past_avg_request(video_popularity, n_ver):
    """
    根据人气度生成每个视频的版本请求比例
    """
    base_weights = np.array([0.3, 0.25, 0.2, 0.15, 0.07, 0.03, 0.005, 0.002])
    version_weights = base_weights[:n_ver]
    version_weights /= version_weights.sum()
    norm_pop = video_popularity / (np.sum(video_popularity) + 1e-8)
    past_avg_request = norm_pop[:, None] * version_weights[None, :]
    past_avg_request /= np.sum(past_avg_request, axis=1, keepdims=True)
    return past_avg_request

def generate_new_video_info(n_new, bitrates):
    """
    새로운 비디오 생성：길이、비트율 사용、存储大小（所有版本）
    """
    n_ver = len(bitrates)
    video_length = np.random.uniform(120, 10800, n_new).astype(np.float32)
    bandwidth_usage = np.tile(bitrates, (n_new, 1))
    storage_size = (bandwidth_usage * video_length[:, None]) / (8 * 1024)
    return video_length, bandwidth_usage, storage_size

def generate_new_video_popularity(n_new):
    ranks = np.arange(1, n_new + 1)
    zipf_tail = 1.0 / (ranks ** 1.2)
    zipf_tail += np.random.uniform(0, 0.05, size=n_new)  # 添加轻微扰动
    zipf_tail /= zipf_tail.sum()

    total_new_pop = np.random.uniform(0.05, 0.12)  # 当日新视频总人气度
    new_pop = zipf_tail * total_new_pop

    # Hint level
    thresholds = np.percentile(new_pop, [66, 90])
    new_hint = []
    for p in new_pop:
        if p >= thresholds[1]:
            new_hint.append(2)
        elif p >= thresholds[0]:
            new_hint.append(1)
        else:
            new_hint.append(0)
    return new_pop.astype(np.float32), np.array(new_hint, dtype=np.int32)



def generate_new_video_trend_and_age(n_new):
    """
    初始 trend = 0, age = 0
    """
    return np.zeros(n_new, dtype=np.int32), np.zeros(n_new, dtype=np.float32)

def generate_request(video_popularity, video_length, bandwidth_usage, n_ver=7,
                     n_scenarios=1, n_hours=1, utilization_ratio_range=(1.3, 1.5)):
    """
    生成请求矩阵：precomputed_requests_scenarios [scenario, hour, video, version]
    """
    n_video = len(video_popularity)
    version_weights = np.exp(-np.square(np.arange(n_ver) - (n_ver - 1) / 2) / (2 * 1.5 ** 2))
    version_weights /= version_weights.sum()
    
    request_weight = video_popularity * video_length
    request_weight /= request_weight.sum()
    
    utilization_ratio = np.clip(
        np.random.normal(loc=1.0, scale=0.2, size=(n_scenarios, n_hours)),
        utilization_ratio_range[0], utilization_ratio_range[1]
    )
    total_bandwidth = 500 * 10
    total_requested_bandwidth_scenarios = total_bandwidth * utilization_ratio
    
    precomputed_requests_scenarios = np.zeros((n_scenarios, n_hours, n_video, n_ver), dtype=np.float32)

    for s in range(n_scenarios):
        for h in range(n_hours):
            total_bw = total_requested_bandwidth_scenarios[s, h]
            video_requests = total_bw * request_weight
            for v in range(n_video):
                version_requests = video_requests[v] * version_weights
                precomputed_requests_scenarios[s, h, v, :] = version_requests / (bandwidth_usage[v, :] + 1e-6)
    
    return precomputed_requests_scenarios


def update_video_set(day, video_id_counter, video_id_map,
                     popularity, ages, trends, lengths, bandwidth_usage, storage_size, hint_levels,
                     bitrates, n_remove=20, n_add=20):
    """
    更新视频集：
    - 删除人气度最低的 n_remove 个
    - 添加 n_add 个新视频（并补齐 video_id_map 的历史天数）
    - 所有视频的 index 映射遵循：
      * 被删除：当天及以后填 -1
      * 新增视频：加入前为 -2，加入当天开始写 index
    """

    # 1. 记录被删除视频的位置
    remove_indices = np.argsort(popularity)[:n_remove]
    keep_mask = np.ones(len(popularity), dtype=bool)
    keep_mask[remove_indices] = False

    # 2. 保留未被删除的视频
    popularity = popularity[keep_mask]
    ages = ages[keep_mask]
    trends = trends[keep_mask]
    lengths = lengths[keep_mask]
    bandwidth_usage = bandwidth_usage[keep_mask]
    storage_size = storage_size[keep_mask]
    hint_levels = hint_levels[keep_mask]

    # 3. 更新已有 video 的 id → index 映射
    updated_map = {}
    for vid, idx_list in video_id_map.items():
        prev_index = idx_list[-1]
        if prev_index == -1:
            # 之前已被删除，继续填 -1
            idx_list.append(-1)
        elif prev_index in remove_indices:
            # 当前被删除
            idx_list.append(-1)
        else:
            # 当前仍保留，计算新位置
            new_index = np.sum(keep_mask[:prev_index])
            idx_list.append(int(new_index))
        updated_map[vid] = idx_list

    # 4. 添加新视频
    new_ids = list(range(video_id_counter, video_id_counter + n_add))
    new_lengths, new_bw, new_storage = generate_new_video_info(n_add, bitrates)
    new_pop, new_hint = generate_new_video_popularity(n_add)
    new_ages, new_trends = generate_new_video_trend_and_age(n_add)

    for i, vid in enumerate(new_ids):
        # 前 day 天为 -2，第 day 天为当前 index
        index_list = [-2] * (day) + [len(popularity) + i]
        updated_map[vid] = index_list

    video_id_counter += n_add

    # 5. 合并属性
    popularity = np.concatenate([popularity, new_pop])
    ages = np.concatenate([ages, new_ages])
    trends = np.concatenate([trends, new_trends])
    lengths = np.concatenate([lengths, new_lengths])
    bandwidth_usage = np.vstack([bandwidth_usage, new_bw])
    storage_size = np.vstack([storage_size, new_storage])
    hint_levels = np.concatenate([hint_levels, new_hint])
    popularity /= (popularity.sum() + 1e-8)
    return (video_id_counter, updated_map,
            popularity, ages, trends, lengths, bandwidth_usage, storage_size, hint_levels)
"""
def corrected_trend_shape(age, peak_age=5, rise_width=2, fall_width=2, fall_penalty=0.7):
"""
    #双高斯趋势函数，保留结构，但加强 peak ≈ 5 的控制
"""
    rise = np.exp(-((age - peak_age) ** 2) / (2 * rise_width ** 2))
    fall = np.exp(-((age - peak_age) ** 2) / (2 * fall_width ** 2)) * fall_penalty
    return np.maximum(rise, fall)
"""
def update_video_popularity_once_with_strict_decrease(
    video_popularity, video_ages, day, zipf_param, n_ver,
    video_id_map, videoid_daily_popularity,
    peak_age=5
):
    np.random.seed(day)

    # ✅ age+1 提前执行
    video_ages[video_ages >= 0] += 1

    # ✅ 衰减（age > peak）
    decay_rate = 0.1
    age_decay = np.ones_like(video_ages, dtype=np.float32)
    decay_mask = video_ages > peak_age
    age_decay[decay_mask] = np.exp(-decay_rate * (video_ages[decay_mask] - peak_age))
    video_popularity *= age_decay

    # ✅ 只允许 age ∈ [3, 4, 5] 增长（防止提前爆发）
    boost_mask = (video_ages >= peak_age - 2) & (video_ages <= peak_age)
    video_popularity[boost_mask] *= np.random.uniform(1.02, 1.05, size=boost_mask.sum())

    # ✅ cold-start boost 改为轻微
    cold_mask = video_ages <= 2
    cold_indices = np.where(cold_mask)[0]
    if len(cold_indices) > 0:
        k = max(1, int(len(cold_indices) * 0.1))
        top_k = cold_indices[np.argsort(video_popularity[cold_indices])[-k:]]
        video_popularity[top_k] *= np.random.uniform(1.05, 1.10, size=k)

    # ✅ 强制递减逻辑（原样保留）
    if day >= 1:
        for vid, idx_list in video_id_map.items():
            if day >= len(idx_list): continue
            idx_today = idx_list[day]
            idx_yesterday = idx_list[day - 1]
            if idx_today < 0: continue
            if video_ages[idx_today] <= peak_age: continue

            yesterday_list = videoid_daily_popularity.get(vid, [])
            if idx_yesterday < 0 or len(yesterday_list) <= day - 1:
                video_popularity[idx_today] = min(
                    video_popularity[idx_today],
                    video_popularity[idx_today]
                )
            else:
                yesterday_pop = yesterday_list[day - 1]
                if yesterday_pop is not None:
                    video_popularity[idx_today] = min(
                        video_popularity[idx_today],
                        yesterday_pop
                    )

    video_popularity = np.clip(video_popularity, 0.0005, 1.0)
    video_popularity /= (video_popularity.sum() + 1e-8)
    return video_popularity.copy(), video_ages.copy(), zipf_param


    
def generate_multi_day_dataset(n_day=5, n_video_init=500, n_ver=7, n_server=10, n_remove=20):
    bitrates, lengths, bandwidth_usage, storage_size = generate_video_info(n_video_init, n_ver)
    popularity = generate_video_popularity(n_video_init)
    ages = np.random.randint(2, 6, size=n_video_init, dtype=np.int32)
    trends = np.zeros(n_video_init, dtype=np.float32)
    hint_levels = np.zeros(n_video_init, dtype=np.int32)

    video_id_counter = 0
    video_id_map = {}
    video_ranking_map = {}
    videoid_daily_popularity = {}

    for i in range(n_video_init):
        video_id_map[video_id_counter] = [i]
        video_id_counter += 1

    # 每日记录项
    day_popularity_list = []
    day_request_list = []
    day_video_length_list = []
    day_bandwidth_usage_list = []
    day_hint_level_list = []
    day_age_list = []
    videoid_popularity_per_day = []
    valid_videoids_per_day = []

    zipf_param = 0.5

    for day in range(n_day):
        if day == 0:
            init_pop = popularity.copy()
            init_age_mask = ages > 5
        day_age_list.append(ages.copy())
        # ✅ 先进行人气度更新（包含递减判断）
        popularity, ages, zipf_param = update_video_popularity_once_with_strict_decrease(
            popularity, ages, day, zipf_param, n_ver,
            video_id_map, videoid_daily_popularity
        )

        # ✅ 再记录更新后人气度
        for vid, idx_list in video_id_map.items():
            if day >= len(idx_list): continue
            idx = idx_list[day]
            if vid not in videoid_daily_popularity:
                videoid_daily_popularity[vid] = []
            if idx >= 0:
                videoid_daily_popularity[vid].append(float(popularity[idx]))
            else:
                videoid_daily_popularity[vid].append(None)

        # ✅ 记录 video_id → 人气度 的当天 snapshot 和有效 ID
        vid_pop_map = {}
        valid_ids = []
        for vid, idx_list in video_id_map.items():
            if day >= len(idx_list): continue
            idx = idx_list[day]
            if idx >= 0:
                vid_pop_map[int(vid)] = float(popularity[idx])
                valid_ids.append(int(vid))
        videoid_popularity_per_day.append(vid_pop_map)
        valid_videoids_per_day.append(valid_ids)

        # 记录其他属性
        day_popularity_list.append(popularity.copy())
        #day_video_length_list.append(lengths.copy())
        #day_bandwidth_usage_list.append(bandwidth_usage.copy())
        day_hint_level_list.append(hint_levels.copy())
        

        # 请求矩阵（当前天作为 scenario）
        """
        requests = generate_request(
            popularity, lengths, bandwidth_usage, n_ver=n_ver,
            n_scenarios=1, n_hours=24
        )
        day_request_list.append(requests[0])
        """
        # 视频排名（可选）
        rank_array = np.argsort(np.argsort(-popularity))
        for vid, idx_list in video_id_map.items():
            if vid not in video_ranking_map:
                video_ranking_map[vid] = []
            current_index = idx_list[-1]
            video_ranking_map[vid].append(rank_array[current_index] if current_index >= 0 else -1)

        # 新一天视频更新（除最后一天）
        if day < n_day - 1:
            
            (video_id_counter, video_id_map,
             popularity, ages, trends, lengths,
             bandwidth_usage, storage_size, hint_levels) = update_video_set(
                day + 1, video_id_counter, video_id_map,
                popularity, ages, trends, lengths,
                bandwidth_usage, storage_size, hint_levels,
                bitrates, n_remove=n_remove, n_add=n_remove
            )

    print('✅ video_id_map 完成，样例:', list(video_id_map.items())[:2])

    return {
        "day_popularity": day_popularity_list,
        #"day_requests": day_request_list,
        #"day_lengths": day_video_length_list,
        #"day_bandwidth_usage": day_bandwidth_usage_list,
        "day_hint_levels": day_hint_level_list,
        "day_ages": day_age_list,
        "video_id_map": video_id_map,
        "video_ranking_map": video_ranking_map,
        "final_video_count": len(popularity),
        "videoid_popularity_per_day": videoid_popularity_per_day,
        "videoid_daily_popularity": videoid_daily_popularity,
        "valid_videoids_per_day": valid_videoids_per_day
    }

import json
import os

def save_dataset_separately(data, save_dir="video_dataset0.5"):
    os.makedirs(save_dir, exist_ok=True)

    def save_json(name, obj):
        filepath = os.path.join(save_dir, f"{name}.json")
        try:
            with open(filepath, "w") as f:
                json.dump(convert_ndarray_to_list(obj), f, indent=2)
            print(f"✅ 已保存文件: {filepath}")
        except Exception as e:
            print(f"❌ 保存失败: {filepath}，原因: {e}")

    save_json("day_popularity", data["day_popularity"])
    #save_json("day_requests", data["day_requests"])
    #save_json("day_lengths", data["day_lengths"])
    #save_json("day_bandwidth_usage", data["day_bandwidth_usage"])
    save_json("day_hint_levels", data["day_hint_levels"])
    save_json("video_id_map", data["video_id_map"])
    save_json("final_video_count", data["final_video_count"])
    save_json("video_ranking_map", data["video_ranking_map"])
    save_json("day_ages",data["day_ages"])
    save_json("videoid_popularity_per_day", data["videoid_popularity_per_day"])
    save_json("videoid_daily_popularity", data["videoid_daily_popularity"])
    save_json("valid_videoids_per_day",data["valid_videoids_per_day"])
    


    print(f"\n📂 所有数据应已保存在目录：{os.path.abspath(save_dir)}\n")


def convert_ndarray_to_list(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.int32, np.int64, np.int_)):
        return int(obj)
    elif isinstance(obj, (np.float32, np.float64, np.float_)):
        return float(obj)
    elif isinstance(obj, dict):
        return {convert_ndarray_to_list(k): convert_ndarray_to_list(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_ndarray_to_list(v) for v in obj]
    else:
        return obj


def main():
    data = generate_multi_day_dataset(n_day=50, n_video_init=num_video_init, n_ver=num_ver, n_server=num_server, n_remove=num_remove)
    save_dataset_separately(data)
     # ⭐ 为所有视频生成特征向量
    video_id_map = data["video_id_map"]
    feature_map = generate_video_feature_vectors(video_id_map, feature_dim=32)
    save_video_features(feature_map, save_dir="video_dataset0.5")

#main()