import gymnasium as gym
from gymnasium import spaces
import random
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
import os
import json
from numpy.linalg import norm
import numpy as np
import torch
import datagenerator_ver3 as dg
import lstm_model_ver5
from lstm_model_ver5 import LSTMDeltaPredictor
from lstm_model_ver5 import CONFIG
from lstm_model_ver5 import read_global_video_data
from lstm_model_ver5 import find_similar_video_ids, fill_missing_by_similarity
import baseline_ver2

from baseline_ver2 import update_server_qoe
#print("📂 Loaded datagenerator from:", datagenerator_ver2.__file__)
#from lstm_model_ver3 import LSTMDeltaPredictor  # 确保该类定义存在
# ==== 全局变量与索引定义 ====
state_len = 273
H = CONFIG["history_len"] 
P = CONFIG["predict_len"]
LSTM_scale=CONFIG["scale"]

num_new_video=dg.num_remove
num_video_per_day=dg.num_video_init
num_day=dg.num_day
num_server=dg.num_server
num_ver=dg.num_ver
num_scenario=0
num_hours=24


# index 설정
idx_expected_bw_load_ratio = 0       # 0–239
idx_used_storage_ratio = idx_expected_bw_load_ratio+num_server*num_hours # 240–249
idx_predicted_pop = idx_used_storage_ratio+num_server      # 250
idx_version_pop = idx_predicted_pop+P       # 251–257
idx_version_storage = idx_version_pop+num_ver    # 258–264
idx_tot_storage_ratio = idx_version_storage+num_ver                         # 265
idx_version_vmaf=idx_tot_storage_ratio+1 #266-272

#idx_server_bandwidth_limit=idx_server_storage_limit+num_server
#idx_hint = 38                       # 1


LSTM_MODEL=lstm_model_ver5.read_lstm_model()

global_vid_map, day_pop, day_ages, day_hints, day_feature_map=read_global_video_data()
num_video_id=len(global_vid_map)
print('num_video_id',num_video_id)

global_bitrates, global_video_length_vector, _, global_video_storage_size_vector=dg.generate_video_info(num_video_id,num_ver)
global_total_storage_gb = global_video_storage_size_vector.sum()*0.4
global_video_vmaf=dg.generate_vmaf_matrix(global_bitrates, num_video_id)
print(f"모든 비디오를 저장하기 위해 필요한 공간 ：{global_total_storage_gb:.2f} GB")
global_video_vers_pops=dg.generate_version_pop(num_video_id,num_day, num_ver)
#print(global_video_length_vector[0])
print(global_video_storage_size_vector[0])
global_server_storage_vector,global_server_bandwidth_limit_vector=dg.get_server_info(n_servers=10, total_storage_budget=5000, bandwidth_per_server=1000);
global_total_server_bandwidth=global_server_bandwidth_limit_vector.sum()
print('server_storage_limit',global_server_storage_vector)
print('server_bandwidth_limit',global_server_bandwidth_limit_vector)

def read_scenario_data(
    scenario_file='lstmdata/drl_scenario_data.json',
    valid_ids_file='video_dataset/valid_videoids_per_day.json'
):
    with open(scenario_file, 'r') as f:
        scenarios = json.load(f)

    with open(valid_ids_file, 'r') as f:
        valid_videoids_per_day = json.load(f)


    num_day_window = H + P
    num_scenario = len(scenarios)
    feature_dim = 20  # 假设 features 长度为 20

    scenario_video_ids_map = np.full((num_scenario, num_day_window, num_video_per_day), '', dtype=object)
    scenario_popularity = np.full((num_scenario, num_day_window, num_video_per_day), -3.0, dtype=np.float32)
    scenario_hint = np.full((num_scenario, num_day_window, num_video_per_day), -3, dtype=np.int32)
    scenario_ages = np.full((num_scenario, num_day_window, num_video_per_day), -3, dtype=np.int32)
    scenario_features = np.full((num_scenario, num_day_window, num_video_per_day, feature_dim), -1.0, dtype=np.float32)
    scenario_start_days = np.zeros(num_scenario, dtype=np.int32)

    for i, scenario in enumerate(scenarios):
        start_day = scenario['start_day']
        video_data_dict = {v['video_id']: v for v in scenario['videos']}
        scenario_start_days[i] = start_day

        #print(f"\n📦 Scenario {i}: start_day = {start_day}")
        for t in range(num_day_window):
            real_day = start_day + t
            if real_day >= len(valid_videoids_per_day):
                print(f"⚠️  Day {real_day} 超出 valid_videoids_per_day 范围，跳过")
                continue

            valid_ids_today = valid_videoids_per_day[real_day][:num_video_per_day]
            for j, vid in enumerate(valid_ids_today):
                scenario_video_ids_map[i, t, j] = vid
                if vid in video_data_dict:
                    video_entry = video_data_dict[vid]
                    scenario_popularity[i, t, j] = video_entry['popularity'][t]
                    scenario_hint[i, t, j] = video_entry['hints'][t]
                    scenario_ages[i, t, j] = video_entry['ages'][t]
                    if 'features' in video_entry:
                        scenario_features[i, t, j] = video_entry['features']

    print("\n✅ 数据填充完成！")
    return (
        scenario_video_ids_map,
        scenario_popularity,
        scenario_hint,
        scenario_ages,
        scenario_features,
        scenario_start_days
    )

#scenarios_video_ids_map, scenarios_popularity, scenarios_hint, scenarios_age, scenarios_feature,scenario_start_days=read_scenario_data()



def generate_scenario_data_for_episode(
    all_video_ids,         # 所有 scenario 的视频 ID（shape: n_scenario x (H+P) x num_video）
    all_popularity,        # 所有 scenario 的人气度
    all_hint,              # 所有 scenario 的 hint 信息
    all_age,               # 所有 scenario 的 age 信息
    all_features,          # 所有 scenario 的 feature 向量
    scenario_start_days,   # 每个 scenario 的起始全局 day（shape: n_scenario）
    H, P,                  # 历史长度和预测长度
    k=5,                   # 相似视频数量
    selected_scenario_no=None              # 随机种子（可选）
):
    import numpy as np
    import random
    from lstm_model_ver5 import extract_sample_at_time_updated  # 补全 x 的函数

    # ✅ Step 1: 设置随机种子 & 随机抽一个 scenario 索引
    n_scenario = all_video_ids.shape[0]
    
    #random.seed(1)
    scenario_index = random.randint(5, n_scenario//3)
    if(selected_scenario_no!=None):
        scenario_index=selected_scenario_no
        
    

    # ✅ Step 2: 获取当前 scenario 的起始 day
    S = scenario_start_days[scenario_index]  # 对应全局数据的起点

    # ✅ Step 3: 拷贝当前 scenario 的所有矩阵（维度: H+P × num_video）
    video_ids = np.copy(all_video_ids[scenario_index])      # 每天每列一个 video ID
    popularity = np.copy(all_popularity[scenario_index])
    hint = np.copy(all_hint[scenario_index])
    age = np.copy(all_age[scenario_index])
    features = np.copy(all_features[scenario_index])
    num_video = video_ids.shape[1]

    # ✅ Step 4: 初始化统计量
    match_count = 0      # sample["video_id"] 与 video_ids[H][j] 匹配的数量
    mismatch_count = 0   # 无法构造或构造后 video_id 不一致的数量

    # ✅ Step 5: 遍历每个视频列 j，补全前 H 天的 x 信息
    for j in range(num_video):
        # 从第 H 天取出该列的视频 ID 作为主 ID
        try:
            vid = int(video_ids[H][j])
        except:
            mismatch_count += 1
            continue

        # 检查是否存在于全局 vid_map 中（跳过缺失的 ID）
        if str(vid) not in global_vid_map:
            mismatch_count += 1
            continue

        # ✅ 调用 extract_sample_at_time_updated 补全 x（预测 y 不处理）
        sample = lstm_model_ver5.extract_sample_at_time(
            vid=vid,
            id_seq=global_vid_map[str(vid)],   # 取该视频的全局索引序列
            pop=day_pop,
            ages=day_ages,
            hints=day_hints,
            H=H, P=P, S=S,
            feature_map=day_feature_map,
            vid_map=global_vid_map,
            k=k
        )

        # 构造失败（如 y 缺失或无法补全）则跳过
        if sample is None:
            mismatch_count += 1
            continue

        # 匹配成功则计数（理论上应 always match）
        if sample["video_id"] == vid:
            match_count += 1
        else:
            mismatch_count += 1

        # ✅ 将补全结果写回当前矩阵的前 H 天（第 t 行，第 j 列）
        for t in range(H):
            age[t][j] = sample["x"][t][0]
            popularity[t][j] = sample["x"][t][1]
            hint[t][j] = sample["x"][t][2]

    # ✅ Step 6: 构造视频 mask（当前逻辑未使用，初始化为全 False）
    video_mask = np.zeros(num_video, dtype=bool)

    # ✅ Step 7: 打印匹配统计结果
    #print(f"✅ video_id 完全匹配: {match_count}，不匹配或失败: {mismatch_count}（总数: {num_video}）")

    # ✅ Step 8: 返回补全后的 scenario 样本（结构与输入一致）
    return scenario_index, video_ids, popularity, hint, age, features, video_mask


def predict_pops(
    selected_video_ids, selected_popularity, selected_hint, selected_ages,
    selected_features, model, H, scale=100
):

    num_video = selected_popularity.shape[1]
    input_seq = []
    base_pop = []
    valid_mask = []
    #print('selected_hint',selected_hint)
    for j in range(num_video):
        seq = []
        valid = True
        for t in range(H):
            p, a, h = selected_popularity[t, j], selected_ages[t, j], selected_hint[t, j]
            seq.append([a, p * scale, h])
        #print('input ',p,a,h)
        input_seq.append(seq)
        #if(selected_popularity[H - 1, j]==None):
        #print(j,selected_popularity[H - 1, j])
            
        base_pop.append(selected_popularity[H - 1, j] * scale if valid else 0.0)
        valid_mask.append(valid)

    input_tensor = torch.tensor(input_seq, dtype=torch.float32)
    base_pop = np.array(base_pop, dtype=np.float32)
    valid_mask = np.array(valid_mask, dtype=bool)
    #print('base_pop',base_pop)
    with torch.no_grad():
        delta_pred = model(input_tensor).numpy()[:, 0]
        pred = base_pop + delta_pred
        pred = np.maximum(base_pop + delta_pred, 0.0004)

    # 预测极小值的视频输出调试信息 ✅


    pred = pred / np.sum(pred)
    #exit(2)
    return pred

def generate_requests_for_single_scenario(
    video_ids,                          
    popularity,                         
    videos_length_vector,        
    total_server_bandwidth,            
    req_ratio_range=(0.7, 1.3)
):
    np.random.seed(1)
    n_video = len(video_ids)
    video_request_bw = np.zeros((24, n_video), dtype=np.float32)

    # ✅ 获取视频长度
    video_ids = np.array(video_ids, dtype=int)
    lengths = videos_length_vector[video_ids]

    # ✅ 请求权重（人气 × 长度）
    weight = popularity * lengths
    weight /= weight.sum() + 1e-8

    # ✅ 每小时总带宽分配
    hourly_bw = np.zeros(num_hours, dtype=np.float32)
    #hourly_bw[0:8] = total_server_bandwidth * np.random.uniform(*night_ratio_range, 8)
    #hourly_bw[8:20] = total_server_bandwidth * np.random.uniform(*day_ratio_range, 12)
    #hourly_bw[20:24] = total_server_bandwidth * np.random.uniform(*peak_ratio_range, 4)
    mean=1
    std=0.5
    utilization_ratio=np.clip(

            np.random.normal(loc=mean, scale=std, size=num_hours), 

            0.99, 1.0 # ✅ 시간별 변동은 더 허용 (시나리오별 변동 반영)

    )
    
    hourly_bw=total_server_bandwidth * utilization_ratio
    #print('hourly_bw',hourly_bw)
    
    # ✅ 分配到视频
    for h in range(24):
        video_request_bw[h] = hourly_bw[h] * weight
    #    print('hour :',h,'video_request_bw',np.sum(video_request_bw[h]))
    #exit(1)
    return video_request_bw  # shape: [24, n_video]

def generate_requests_for_all_scenarios(
    scenarios_video_ids,               
    video_popularity_list,           
    videos_length_vector,            
    total_server_bandwidth           
):
    n_scenario, n_video = len(scenarios_video_ids),num_video_per_day#scenarios_video_ids.shape
    requests_all = np.zeros((n_scenario, 24, n_video), dtype=np.float32)

    for i in range(n_scenario):
        video_ids = np.array(scenarios_video_ids[i], dtype=int)
        popularity = video_popularity_list[i]

        # ✅ 每个 scenario 的请求量生成（视频级别）
        requests_one = generate_requests_for_single_scenario(
            video_ids,
            popularity,
            videos_length_vector,
            total_server_bandwidth
        )
        #print('requests_one',requests_one,video_ids)

        requests_all[i] = requests_one

    return requests_all  # shape: [n_scenario, 24, n_video]    각각 시나리오 비디오들이 필요한 대역폭 

def generate_version_requests(
    requests_all,                        # shape: [n_scenario, 24, n_video]
    scenarios_video_ids,                # shape: [n_scenario, 24, n_video]
    scenario_start_days,                # shape: [n_scenario]
    version_popularity_tensor,          # shape: [n_video_id, n_day, n_ver]
    bitrates,                             # shape: [n_ver]
    startday=None
):
    n_scenario, n_hour, n_video=1,24,num_video_per_day
    if(startday==None):
        n_scenario, n_hour, n_video = requests_all.shape
    n_ver = len(bitrates)
    #print('n_scenario',n_scenario,'len(scenarios_video_ids)',len(scenarios_video_ids))
    #print('n_hour',n_hour)
    #print('n_video',n_video,version_popularity_tensor.shape)
    version_request_tensor = np.zeros((n_scenario, n_hour, n_video, n_ver), dtype=np.float32)
    np.set_printoptions(suppress=True, precision=6)
    for s in range(n_scenario):
        day=0
        if startday==None:
            day = scenario_start_days[s]
        else:
            day=startday

        for h in range(n_hour):
            for v in range(n_video):
                if(n_scenario>1):
                    #print(scenarios_video_ids[s,H,v])
                    vid = int(scenarios_video_ids[s,H,v])
                    total_bw = requests_all[s, h, v]
                else:
                    vid = int(scenarios_video_ids[H,v])
                    total_bw = requests_all[h, v]
                if total_bw <= 1e-6:
                    continue

                version_probs = version_popularity_tensor[vid, day+H]  # shape: [n_ver]
                version_probs = version_probs / (version_probs.sum() + 1e-8)
                #print('total_bw',total_bw)
                # 为每个版本估算期望请求数 = 带宽 × 概率 / bitrate
                # 注意这只是近似：如果某版本 bitrate 太大，可能超出预算
                weights = version_probs #/ (bitrates + 1e-8)  # 越低码率、越高概率 → 权重高
                #weights /= weights.sum() + 1e-8

                # 估算每个版本分到的请求数（浮点数，非整数）
                version_bw_share = weights * total_bw
                ratio = version_bw_share / (bitrates + 1e-8)

                #version_request = np.ceil(version_bw_share / (bitrates + 1e-8)).astype(int)
                #ratio = version_bw_share / (bitrates + 1e-8)
                #version_request = np.where(
                #    (ratio > 0.3), np.ceil(ratio),
                #    np.round(ratio)
                #).astype(int)
                version_request = np.round(version_bw_share / (bitrates + 1e-8)).astype(int)

                #print(version_request)

                version_request_tensor[s, h, v] = version_request
        #exit(1)
    if(n_scenario>1):
        return version_request_tensor  # shape: [n_scenario, 24, n_video, n_ver]
    else:
        return version_request_tensor[0]

def save_predicted_popularity_to_json(predicted_popularity_all_scenarios, save_path, filename="predicted_popularity.json"):
    """
    保存 predicted popularity 数据为 JSON 文件

    参数:
        predicted_popularity_all_scenarios: list of np.ndarray, 每个元素为 shape = (n_video,)
        save_path: str, 保存的目录路径
        filename: str, 输出的文件名 (默认: predicted_popularity.json)
    """
    # 堆叠为二维数组
    pop_array = np.stack(predicted_popularity_all_scenarios)  # shape: (n_scenarios, n_video)

    # 转为纯 Python list
    pop_list = pop_array.tolist()

    # 构造最终保存内容
    output = {
        "n_scenarios": len(pop_list),
        "n_videos": len(pop_list[0]) if pop_list else 0,
        "popularity": pop_list
    }

    # 创建目录（若不存在）
    os.makedirs(save_path, exist_ok=True)
    full_path = os.path.join(save_path, filename)

    # 保存为 JSON 文件
    with open(full_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"✅ Popularity data saved to: {full_path}")



def save_version_popularity_data(data_list, save_path, filename, field_name):
    """
    通用函数：保存版本人气度（预测或真实）为 JSON

    参数:
        data_list: list of np.ndarray，每个元素 shape = (n_video, n_ver)
        save_path: str，保存目录
        filename: str，保存的 JSON 文件名
        field_name: str，字段名，如 "predict_version_popularity" 或 "real_version_popularity"
    """
    data_array = np.stack(data_list)  # shape: (n_scenarios, n_video, n_ver)

    output = {
        "n_scenarios": data_array.shape[0],
        "n_video": data_array.shape[1],
        "n_ver": data_array.shape[2],
        field_name: data_array.tolist()
    }

    os.makedirs(save_path, exist_ok=True)
    full_path = os.path.join(save_path, filename)

    with open(full_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"✅ Saved {field_name} to {full_path}")

def save_video_length_all_scenarios(length_list, save_path, filename="video_length_all_scenarios.json"):
    """
    保存每个 scenario 中的 selected video 的长度信息

    参数:
        length_list: list of np.ndarray, 每个元素 shape = (n_video,)
        save_path: str, 保存路径
        filename: str, 文件名
    """
    length_array = np.stack(length_list)  # shape = (n_scenarios, n_video)

    output = {
        "n_scenarios": length_array.shape[0],
        "n_video": length_array.shape[1],
        "video_length": length_array.tolist()
    }

    os.makedirs(save_path, exist_ok=True)
    with open(os.path.join(save_path, filename), "w") as f:
        json.dump(output, f, indent=2)

    print(f"✅ Video length data saved to {os.path.join(save_path, filename)}")

class VersionSelectEnv(gym.Env):
    def __init__(self):
        super(VersionSelectEnv, self).__init__()
        self.state = np.zeros(state_len, dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([num_server] + [2] * (num_ver - 1))
        
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(state_len,), dtype=np.float32)
        self.current_step = 0
        self.print_reward=0
        #scenario들 초기화
        self.tot_requet_bw=global_total_server_bandwidth*1.0
        (self.scenarios_video_ids, self.scenarios_popularity, self.scenarios_hint, self.scenarios_ages,
            self.scenarios_features,self.scenario_start_days)=read_scenario_data();
        self.request_bw_all = generate_requests_for_all_scenarios(self.scenarios_video_ids[:, H, :], self.scenarios_popularity[:, H, :],
            global_video_length_vector, self.tot_requet_bw)
        
        self.num_request_all=generate_version_requests(self.request_bw_all, self.scenarios_video_ids, self.scenario_start_days, 
            global_video_vers_pops, global_bitrates)
        # 引入服务器配置信息
        self.server_storage_limit_vector,self.server_bandwidth_limit_vector=dg.get_server_info(n_servers=num_server, total_storage_budget=10000*0.5, bandwidth_per_server=1000);
        print('self.server_bandwidth_limit_vector',self.server_bandwidth_limit_vector)
        self.logging_reward=[]
        self.predicted_popularity_all_scenarios = []
        n_scenarios = self.scenarios_video_ids.shape[0]
        self.oracle_quality_all_scenarios=np.zeros(n_scenarios,dtype=float)
        self.eg_dff_quality_all_scenarios=np.zeros(n_scenarios,dtype=float)
        self.eg_dff_expected_all_secenarios=np.zeros(n_scenarios,dtype=float)
        self.eg_dff_refuse_ratios_all_secenarios=np.zeros(n_scenarios,dtype=float)
        self.qsg_dff_quality_all_scenarios=np.zeros(n_scenarios,dtype=float)
        self.qsg_dff_expected_quality_all_secenarios=np.zeros(n_scenarios,dtype=float)
        self.qsg_dff_refuse_ratios_all_secenarios=np.zeros(n_scenarios,dtype=float)
        self.eg_bsra_quality_all_scenarios=np.zeros(n_scenarios,dtype=float)
        self.eg_bsra_expected_all_secenarios=np.zeros(n_scenarios,dtype=float)
        self.eg_bsra_refuse_ratios_all_secenarios=np.zeros(n_scenarios,dtype=float)
        self.qsg_bsra_quality_all_scenarios=np.zeros(n_scenarios,dtype=float)
        self.qsg_bsra_expected_quality_all_secenarios=np.zeros(n_scenarios,dtype=float)
        self.qsg_bsra_refuse_ratios_all_secenarios=np.zeros(n_scenarios,dtype=float)
        self.episode_cnt=0
        self.drl_full_version_bits={}
        self.decision_scenario_idx=None
        self.eg_dff_exceed_bw_ratio_all_scenarios=np.zeros(n_scenarios,dtype=float)
        
    def set_decision_scenario(self,decision_scenario_idx):
        self.decision_scenario_idx=decision_scenario_idx
    def reset(self, seed=None, options=None):
        self.current_step = 0
        self.state[:] = 0.0
        np.set_printoptions(suppress=True, precision=6)
        self.refuse_cnt=0
        self.refuse_cnt_list=np.zeros(num_server)
        n_scenarios = self.scenarios_video_ids.shape[0]
        
        #시나리오 부분 초기화
        
        (selected_scenario_index, selected_scenario_video_ids, selected_scenario_popularity, selected_scenario_hint, 
            selected_scenario_age, selected_scenario_feature, selected_scenario_video_mask)=generate_scenario_data_for_episode(self.scenarios_video_ids, 
            self.scenarios_popularity, self.scenarios_hint, self.scenarios_ages, self.scenarios_features,self.scenario_start_days, H, P, 5, self.decision_scenario_idx)
        #episode 위해 선택한 scenario 초기화 
        self.selected_scenario_idx=selected_scenario_index
        self.selected_scenario_video_ids=selected_scenario_video_ids
        self.selected_scenario_popularity=selected_scenario_popularity[H]
        self.selected_scenario_hint=selected_scenario_hint
        self.selected_scenario_age=selected_scenario_age
        self.video_ids_for_episode=self.selected_scenario_video_ids[H]
        self.video_ids_for_episode = np.array(self.video_ids_for_episode, dtype=int)
        self.video_length_for_episode=global_video_length_vector[self.video_ids_for_episode]
        self.selected_scenario_video_storage=global_video_storage_size_vector[self.video_ids_for_episode]
        total_storage_per_video = np.sum(self.selected_scenario_video_storage, axis=1)  # shape = [n_video]

        # (2) 找到总容量最大的那个视频的索引
        max_storage_video_idx = np.argmax(total_storage_per_video)

        # (3) 获取这个视频的所有版本的容量作为归一化基准
        self.max_video_storage_list_for_episode = self.selected_scenario_video_storage[max_storage_video_idx]
        self.tot_storage_size=self.selected_scenario_video_storage.sum()
        #self.server_storage_limit_vector,self.server_bandwidth_limit_vector=dg.get_server_info(n_servers=num_server, total_storage_budget=10000*0.7, bandwidth_per_server=1000);
        #self.scenarios_features=self.scenarios_features[selected_scenario_idx]
        self.server_storage_limit = self.server_storage_limit_vector  # shape: [num_server]
        self.server_bandwidth_limit = self.server_bandwidth_limit_vector  # shape: [num_server]
        #print('self.server_storage_limit',self.server_storage_limit)
        #print('self.server_bandwidth_limit',self.server_bandwidth_limit)
        #미리 해당 시나리오에 있는 비디오들의 인기도를 예측한다. 
        real_popularity=[]
        real_version_pops_all_scenario=[]
        predict_version_pops_all_scenario=[]
        video_length_all_scenario=[]
        if(self.episode_cnt==0):
            n_scenarios = self.scenarios_video_ids.shape[0]
            for scenario_idx in range(n_scenarios):
                (selected_scenario_index_, selected_video_ids, selected_popularity, selected_hint, selected_age, selected_feature, _)=generate_scenario_data_for_episode(self.scenarios_video_ids, 
                    self.scenarios_popularity, self.scenarios_hint, self.scenarios_ages, self.scenarios_features,self.scenario_start_days, H, P, 5, scenario_idx)
                pred_result = predict_pops( selected_video_ids, selected_popularity, selected_hint,
                            selected_age, selected_feature, LSTM_MODEL, H, scale=LSTM_scale)
                #pred_result=self.update_video_popularity_with_noise(selected_popularity[H],noise_std=error_ratio)
                self.predicted_popularity_all_scenarios.append(pred_result)
                
                
        
        predict_results=self.predicted_popularity_all_scenarios[self.selected_scenario_idx]
        #print(predict_results.shape)
        #predict_pops(selected_scenario_video_ids, selected_scenario_popularity, selected_scenario_hint, 
        #    selected_scenario_age, selected_scenario_feature, LSTM_MODEL, H, scale=LSTM_scale)
        #exit(1)
        self.total_server_storage_limit=np.sum(self.server_storage_limit)
        self.total_server_bandwidth_limit=np.sum(self.server_bandwidth_limit)
        
        #서버 부분 초기화
        self.server_storage_used=np.zeros(num_server,dtype=float)
        self.server_bandwidth_load=np.zeros([num_hours,num_server],dtype=float)
        self.server_storage_used_ratio=np.zeros([num_hours,num_server],dtype=float)
        self.server_bandwidth_load_ratio=np.zeros([num_hours,num_server],dtype=float)
        
        self.real_server_storage_used=np.zeros([num_hours,num_server],dtype=float)
        self.real_server_bandwidth_load=np.zeros([num_hours,num_server],dtype=float)
        self.real_server_storage_used_ratio=np.zeros([num_hours,num_server],dtype=float)
        self.real_server_bandwidth_load_ratio=np.zeros([num_hours,num_server],dtype=float)
        #state 서버 부분 초기화
        self.state[idx_expected_bw_load_ratio:idx_expected_bw_load_ratio+num_server*num_hours] = np.zeros(num_server*num_hours,dtype=float)
        self.state[idx_used_storage_ratio:idx_used_storage_ratio+num_server] = np.zeros(num_server,dtype=float)
        
        self.server_bandwidth_load_for_reward=np.zeros(num_server,dtype=float)
        self.server_bandwidth_load_for_state=np.zeros(num_server,dtype=float)
        #첫 번째 비디오의 정보로 초기화해야한다.
        #print('self.selected_scenario_age',self.selected_scenario_age.shape)
        
        
        self.video_vmaf_for_episode=global_video_vmaf[self.video_ids_for_episode]
        self.ages_for_episode=self.selected_scenario_age[H]
        self.hint_for_episode=self.selected_scenario_hint[H]
        
        #print('self.selected_scenario_video_storage.shape',self.selected_scenario_video_storage.shape,self.selected_scenario_video_storage[0])
        #print('self.selected_scenario_video_ids',self.video_ids_for_episode)
        #print('self.selected_scenario_popularity',self.selected_scenario_popularity.shape)
        
        
        
        selected_version_pops = global_video_vers_pops[self.video_ids_for_episode]
        
        self.video_predict_pops = np.mean(selected_version_pops[:, self.selected_scenario_idx:self.selected_scenario_idx+H, :], axis=1) * predict_results[:, np.newaxis]
        
        #print('state',self.state)
        #예측 기반한 기대 request 수량
        self.predict_based_video_request_bw=generate_requests_for_single_scenario(selected_scenario_video_ids[H, :], predict_results, 
            global_video_length_vector, self.tot_requet_bw)
        self.predict_based_num_request=generate_version_requests(self.predict_based_video_request_bw, selected_scenario_video_ids, self.scenario_start_days, 
            global_video_vers_pops,global_bitrates,self.scenario_start_days[self.selected_scenario_idx])
        #print('predict_based_num_request.shape',self.predict_based_num_request.shape) #shape(num_hours,num_video,num_ver)
        
        # === 临时计算两个负载总和（shape: [24]）===
        #print('self.predict_based_video_request_bw.shape',self.predict_based_video_request_bw.shape)
        #print('self.request_bw_all[self.selected_scenario_idx].shape',self.request_bw_all[self.selected_scenario_idx].shape)

        self.selected_scenario_num_requests=self.num_request_all[self.selected_scenario_idx]
        #print('self.selected_scenario_num_requests.shape',self.selected_scenario_num_requests.shape)
        
        self.total_reqs = np.sum(self.selected_scenario_num_requests, axis=0)                               # 所有视频总请求数
        self.video_request_ratio = self.total_reqs / (np.sum(self.total_reqs) + 1e-6)   #shape (n_video,n_ver)
        #print('self.video_request_ratio shape',self.video_request_ratio.shape)
        self.predict_based_num_request_for_episode=self.predict_based_num_request #shape(num_hours,num_video,num_ver)

        
        #exit(1)
        self.sum_predict_num_request_for_episode=np.mean(self.predict_based_num_request_for_episode,axis=0)# 所有视频预测总请求数
        self.predict_video_request_ratio=self.sum_predict_num_request_for_episode/np.sum(self.sum_predict_num_request_for_episode)
        #print('self.sum_predict_num_request_for_episode.shape',self.sum_predict_num_request_for_episode.shape)
        self.lowest_version_server = np.zeros(num_video_per_day, dtype=int)
        #exit(1)
        for v in range(num_video_per_day):
            server = v % num_server  # 轮询分配
            self.lowest_version_server[v] = server

            # 获取当前视频的 0 号版本的大小
            size = self.selected_scenario_video_storage[v, 0]

            # 累加到目标服务器
            self.server_storage_used[server] += size

        # 更新服务器使用比例
        self.server_storage_used_ratio = self.server_storage_used / self.server_storage_limit
        #print('self.server_storage_used_ratio',self.server_storage_used_ratio)

        #현재 비디오까지 쌓인 vmaf의 총합
        self.predict_based_server_vmaf=np.zeros(num_server,dtype=float)
        #현재 비디오까지 쌓인 request수(서버 대역폭 초과시 거부된 request도 포함)
        self.predict_based_server_num_request=np.zeros(num_server,dtype=float)
        
        self.real_server_vmaf=np.zeros(num_server,dtype=float)
        self.real_server_num_request=np.zeros(num_server,dtype=float)
        
        self.expected_server_vmaf=np.zeros(num_server,dtype=float)
        self.expected_server_num_request=np.zeros(num_server,dtype=float)
        self.total_reward=0
        # 获取每个视频的总请求数
        total_requests = np.sum(self.selected_scenario_num_requests, axis=(0,2))   
        #print('total_requests')
        # 直接按 request 数量排序得到访问顺序（index）
        self.sorted_index = np.argsort(-total_requests)#range(num_video_per_day) #
        
        current_video_idx=self.sorted_index[self.current_step]
        

        self.video_pop_weight=predict_results*self.video_length_for_episode
        
        max_pop_video_idx=np.argmax(self.video_pop_weight)
        self.reference_video_pop_weight=self.video_pop_weight[max_pop_video_idx]
        #print('self.video_pop_weight.shape',(self.video_pop_weight[current_video_idx]).shape,self.reference_video_pop_weight)
        self.version_pop_weight=self.video_predict_pops* self.video_length_for_episode[:, np.newaxis]
        self.reference_version_pop_weight=self.version_pop_weight[max_pop_video_idx]
        self.state[idx_predicted_pop:idx_predicted_pop+1] = self.video_pop_weight[current_video_idx]/self.reference_video_pop_weight
        self.state[idx_version_pop:idx_version_pop+num_ver] = self.version_pop_weight[current_video_idx]/(self.reference_version_pop_weight+1e-6)
        self.state[idx_version_storage:idx_version_storage+num_ver] = self.selected_scenario_video_storage[current_video_idx]/self.max_video_storage_list_for_episode
        
        self.state[idx_tot_storage_ratio]=0
        self.state[idx_version_vmaf:idx_version_vmaf+num_ver]=self.video_vmaf_for_episode[current_video_idx]/np.max(self.video_vmaf_for_episode[current_video_idx])

        self.drl_selected_versions = {}
        self.pre_r_val=0
        self.pre_r_q=0
        self.pre_r_std=0
        self.sum_r_std=0
        self.sum_r_q=0
        #exit(1)
        self.ver_cnt_list=np.zeros(num_ver)
        
        self.server_bandwidth_load_for_reward=np.zeros(num_server,dtype=float)
        self.oracle_quality=self.oracle_quality_all_scenarios[self.selected_scenario_idx]
        self.video_request_ratio=(self.selected_scenario_popularity*self.video_length_for_episode[:, np.newaxis])
        #print('self.video_request_ratio.shape',self.video_length_for_episode[:, np.newaxis].shape)
        """
        if(self.oracle_quality==0):

                
            full_version_bits,server_assignment=baseline_ver2.run_oracle_baseline(self.video_request_ratio, 
                    self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                    self.selected_scenario_video_storage)
            oracle_quality,_,_=baseline_ver2.simulation(self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                    self.selected_scenario_video_storage, self.selected_scenario_num_requests,full_version_bits,server_assignment,True)
            self.oracle_quality=oracle_quality
            
            self.oracle_quality_all_scenarios[self.selected_scenario_idx]=self.oracle_quality
        
        print('------------------Run Oracle Algorithm---------------------------')
        print('oracle_quality',self.oracle_quality)
        """
        #exit(3)
        self.request_quality=np.sum(self.total_reqs*self.video_vmaf_for_episode)/np.sum(self.total_reqs)
        print('episode',self.episode_cnt,'request quality',self.request_quality)
        self.drl_quality=0
        self.drl_refuse_ratio=0
        return self.state.copy(), {"action_mask": self.get_valid_action_mask()}

    def step(self, action):
        #print(self.current_step,'action',action)
        video_idx = self.sorted_index[self.current_step]
        video_id = self.video_ids_for_episode[video_idx]
        server_idx = action[0]
        version_bits = action[1:]
        #print('server : ',server_idx,'version_bits',version_bits)
        version_selection = action[1:]
        mask = self.get_valid_action_mask()
        #server_idx=action
        version_bits = action[1:]                 # shape: [6]
        full_version_bits = [1] + list(version_bits)  # shape: [7]，最低版本设为1

        old_server = self.lowest_version_server[video_idx]
        
        self.server_storage_used[old_server] -= self.selected_scenario_video_storage[video_idx, 0]
        #self.storage_used[server] += self.selected_scenario_video_storage[video_idx,0]
        self.lowest_version_server[video_idx] = server_idx
        
        # 当前视频 v 的每个版本存储大小
        storage_vector = self.selected_scenario_video_storage[video_idx]  # shape: [7]

        # 选中的版本掩码
        selected_mask = np.array(full_version_bits, dtype=bool)  # shape: [7]

        # 总存储 = 选中的版本大小之和
        selected_v_total_storage = np.sum(storage_vector*full_version_bits)

        # 累加到指定服务器
        self.server_storage_used[server_idx] += selected_v_total_storage

        # === 1️⃣ 获取当前视频的预测带宽请求 ===
        predict_num_request=self.predict_based_num_request[:,video_idx]
        video_vmaf=self.video_vmaf_for_episode[video_idx]
        
        
        # === 2️⃣ 更新服务器状态 ===
        #print('predict_num_request.shape',predict_num_request.shape)
        for hour in range(num_hours):
            predict_fallback_num_request=self.fallback_version_popularity(predict_num_request[hour], full_version_bits)
            server_bandwidth_load,self.predict_based_server_num_request,self.predict_based_server_vmaf=update_server_qoe(server_idx, video_vmaf,
            full_version_bits, predict_num_request[hour],self.server_bandwidth_load[hour],self.predict_based_server_num_request,self.predict_based_server_vmaf, self.server_bandwidth_limit)
            predict_video_bw=np.sum(predict_fallback_num_request*global_bitrates)
            self.server_bandwidth_load[hour,server_idx]+=predict_video_bw
        self.server_bandwidth_load_ratio = self.server_bandwidth_load / self.server_bandwidth_limit
        flattened_server_bandwidth_load_ratio = self.server_bandwidth_load_ratio.flatten()
        self.state[idx_expected_bw_load_ratio:idx_expected_bw_load_ratio+num_server*num_hours] = flattened_server_bandwidth_load_ratio
        
        
        
        
        

        self.server_storage_used_ratio = self.server_storage_used / self.server_storage_limit
        self.state[idx_used_storage_ratio:idx_predicted_pop] = self.server_storage_used/self.server_storage_limit
       
        #check state
        np.set_printoptions(suppress=True, precision=6)
        """
        print('\n check state',self.current_step)
        print('server',server_idx,'full_version_bits',full_version_bits)
        print('old server',old_server,'old server reduce',self.selected_scenario_video_storage[video_idx, 0]/self.server_bandwidth_limit[old_server])
        print('self.state[idx_used_storage_ratio]',self.state[idx_used_storage_ratio:idx_predicted_pop])
        print('self.state[idx_expected_bw_load_ratio]',self.state[idx_expected_bw_load_ratio:idx_expected_bw_load_ratio+num_server*num_hours])
        print('self.state[idx_predicted_pop]',self.state[idx_predicted_pop:idx_predicted_pop+1])
        print('self.state[idx_version_pop]',self.state[idx_version_pop:idx_version_pop+num_ver])
        print('self.state[idx_version_storage]',self.state[idx_version_storage:idx_tot_storage_ratio])
        print('self.state[idx_tot_storage_ratio]',self.state[idx_tot_storage_ratio])
        print('self.state[idx_version_vmaf]',self.state[idx_version_vmaf:idx_version_vmaf+num_ver])
        """
        # === 真实 request 带宽负载更新 ===
        for hour in range(num_hours):
            real_server_bandwidth_load,self.real_server_num_request,self.real_server_vmaf,self.expected_server_num_request, self.expected_server_vmaf,self.refuse_cnt_list=update_server_qoe(
                server_idx, video_vmaf, full_version_bits, self.selected_scenario_num_requests[hour,video_idx], 
                self.real_server_bandwidth_load[hour],self.real_server_num_request, self.real_server_vmaf, self.server_bandwidth_limit,
                self.expected_server_num_request,self.expected_server_vmaf, self.refuse_cnt_list)
            #self.state[idx_expected_bw_load_ratio:idx_expected_bw_load_ratio+num_server] = self.real_server_bandwidth_load/self.total_server_bandwidth_limit
            
            real_fallback_num_request=self.fallback_version_popularity(self.selected_scenario_num_requests[hour,video_idx], full_version_bits)
            real_video_bw=np.sum(real_fallback_num_request*global_bitrates)
            self.server_bandwidth_load_for_reward[server_idx]+=real_video_bw
            self.real_server_bandwidth_load[hour,server_idx]+=real_video_bw
        
        
        self.refuse_cnt=np.sum(self.refuse_cnt_list)
        self.real_server_bandwidth_load_ratio = self.real_server_bandwidth_load / self.server_bandwidth_limit
        # === 3️⃣ 更新 reward：预测带宽负载的标准差越小越好 ===
        # 为所有服务器计算 fallback 质量（VMAF 总和 ÷ 请求数），防止除以 0

        
        # ✅ 对所有服务器取平均（包括 num_request == 0 的服务器）
        #fallback_quality = np.mean(server_quality)
        tot_num_refuse=np.sum(self.refuse_cnt_list)
        #print('expected ')
        expected_quality=np.sum(self.expected_server_vmaf)/np.sum(self.expected_server_num_request+1e-6)
        fallback_quality=np.sum(self.real_server_vmaf)/np.sum(self.real_server_num_request+1e-6)

        current_r_val=fallback_quality#/expected_quality-total_server_exceed_bw_ratio#/76#self.oracle_quality#-total_server_exceed_bw_ratio
       
        reward =(current_r_val-self.pre_r_val)
        self.pre_r_val=current_r_val


        if(is_train==False):
            self.drl_full_version_bits[video_idx] = full_version_bits.copy()
        # === 4️⃣ 更新 action mask：下一个视频是否能加入 ===
        
        next_idx = len(self.video_ids_for_episode)
        if(self.current_step+1<len(self.video_ids_for_episode)):
            next_idx=self.sorted_index[self.current_step+1]


        mask = self.get_valid_action_mask()

        # === 更新状态：填入下一个视频的所有信息 ===
        if next_idx < len(self.video_ids_for_episode):
            
            self.state[idx_predicted_pop:idx_predicted_pop+1] = self.video_pop_weight[next_idx]/self.reference_video_pop_weight
            self.state[idx_version_pop:idx_version_pop+num_ver] = self.version_pop_weight[next_idx]/(self.reference_version_pop_weight+1e-6)
            self.state[idx_version_storage:idx_tot_storage_ratio] = self.selected_scenario_video_storage[next_idx]/self.max_video_storage_list_for_episode
            self.state[idx_tot_storage_ratio]=np.sum(self.server_storage_used)/self.total_server_storage_limit
            self.state[idx_version_vmaf:idx_version_vmaf+num_ver]=self.video_vmaf_for_episode[next_idx]/np.max(self.video_vmaf_for_episode[next_idx])
        else:
            self.state[:] = 0

        np.set_printoptions(suppress=True, precision=6)
        # === 6️⃣ 增加 step & 检查是否结束 ===
        self.current_step += 1
        mask = self.get_valid_action_mask()
        done = self.current_step >= len(self.video_ids_for_episode)
        info = {
            "action_mask": mask}
        self.total_reward+=reward #np.mean(fallback_quality)#current_r_val#+=self.video_request_ratio[video_idx]*reward
        oracle_quality=0
        
        if(done):
            
            print(f"episode_cnt {self.episode_cnt}")
            #self.sum_predict_num_request_for_episode
            """
            eg_bsra_quality=self.eg_bsra_quality_all_scenarios[self.selected_scenario_idx]
            eg_bsra_refuse_ratio=self.eg_bsra_refuse_ratios_all_secenarios[self.selected_scenario_idx]
            if(eg_bsra_quality==0):
                
                video_full_version_bits,server_assignment=baseline_ver2.eg_bsra_algorithm(self.video_predict_pops, 
                        self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                        self.selected_scenario_video_storage)
                eg_bsra_quality,eg_bsra_expected_quality,eg_bsra_refuse_ratio=baseline_ver2.simulation(self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                    self.selected_scenario_video_storage, self.selected_scenario_num_requests,video_full_version_bits,server_assignment)
                    
                self.eg_bsra_quality_all_scenarios[self.selected_scenario_idx]=eg_bsra_quality
                self.eg_bsra_expected_all_secenarios[self.selected_scenario_idx]=eg_bsra_expected_quality
                self.eg_bsra_refuse_ratios_all_secenarios[self.selected_scenario_idx]=eg_bsra_refuse_ratio
            
            eg_dff_quality=self.eg_dff_quality_all_scenarios[self.selected_scenario_idx]
            eg_dff_expected_quality=self.eg_dff_expected_all_secenarios[self.selected_scenario_idx]
            
            eg_dff_refuse_ratio=self.eg_dff_refuse_ratios_all_secenarios[self.selected_scenario_idx]
            if(eg_dff_quality==0):
                video_full_version_bits,server_assignment=baseline_ver2.eg_dff_algorithm(self.video_predict_pops, 
                        self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                        self.selected_scenario_video_storage)
                eg_dff_quality,eg_dff_expected_quality,eg_dff_refuse_ratio=baseline_ver2.simulation(self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                    self.selected_scenario_video_storage, self.selected_scenario_num_requests,video_full_version_bits,server_assignment)
                self.eg_dff_quality_all_scenarios[self.selected_scenario_idx]=eg_dff_quality
                self.eg_dff_expected_all_secenarios[self.selected_scenario_idx]=eg_dff_expected_quality
                self.eg_dff_refuse_ratios_all_secenarios[self.selected_scenario_idx]=eg_dff_refuse_ratio
                
            qsg_dff_quality=self.qsg_dff_quality_all_scenarios[self.selected_scenario_idx]
            qsg_dff_expected_quality=self.qsg_dff_expected_quality_all_secenarios[self.selected_scenario_idx]
            
            qsg_dff_refuse_ratio=self.qsg_dff_refuse_ratios_all_secenarios[self.selected_scenario_idx]
            if(qsg_dff_quality==0):
                video_full_version_bits,server_assignment=baseline_ver2.qsg_dff_algorithm(self.video_predict_pops, 
                        self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                        self.selected_scenario_video_storage)
                qsg_dff_quality,qsg_dff_expected_quality,qsg_dff_refuse_ratio=baseline_ver2.simulation(self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                    self.selected_scenario_video_storage, self.selected_scenario_num_requests,video_full_version_bits,server_assignment)
                self.qsg_dff_quality_all_scenarios[self.selected_scenario_idx]=qsg_dff_quality
                self.qsg_dff_expected_quality_all_secenarios[self.selected_scenario_idx]=qsg_dff_expected_quality
                self.qsg_dff_refuse_ratios_all_secenarios[self.selected_scenario_idx]=qsg_dff_refuse_ratio
            
            qsg_bsra_quality=self.qsg_bsra_quality_all_scenarios[self.selected_scenario_idx]
            qsg_bsra_expected_quality=self.qsg_bsra_expected_quality_all_secenarios[self.selected_scenario_idx]
            
            qsg_bsra_refuse_ratio=self.qsg_bsra_refuse_ratios_all_secenarios[self.selected_scenario_idx]
            if(qsg_bsra_quality==0 ):
                video_full_version_bits,server_assignment=baseline_ver2.qsg_bsra_algorithm(self.video_predict_pops, 
                        self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                        self.selected_scenario_video_storage)
                qsg_bsra_quality,qsg_bsra_expected_quality,qsg_bsra_refuse_ratio=baseline_ver2.simulation(self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                    self.selected_scenario_video_storage, self.selected_scenario_num_requests,video_full_version_bits,server_assignment)
                self.qsg_bsra_quality_all_scenarios[self.selected_scenario_idx]=qsg_bsra_quality
                self.qsg_bsra_expected_quality_all_secenarios[self.selected_scenario_idx]=qsg_bsra_expected_quality
                self.qsg_bsra_refuse_ratios_all_secenarios[self.selected_scenario_idx]=qsg_bsra_refuse_ratio
            
            eg_rg_quality=0
            eg_rg_refuse_ratio=0
            qsg_rg_quality=0
            qsg_rg_refuse_ratio=0
            if(is_train==False):
                
                video_full_version_bits,server_assignment=baseline_ver2.eg_rg_algorithm(self.video_predict_pops, 
                        self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                        self.selected_scenario_video_storage)
                eg_rg_quality,eg_rg_expected_quality,eg_rg_refuse_ratio=baseline_ver2.simulation(self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                    self.selected_scenario_video_storage, self.selected_scenario_num_requests,video_full_version_bits,server_assignment)
                video_full_version_bits,server_assignment=baseline_ver2.qsg_rg_algorithm(self.video_predict_pops, 
                        self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                        self.selected_scenario_video_storage)
                qsg_rg_quality,qsg_rg_expected_quality,qsg_rg_refuse_ratio=baseline_ver2.simulation(self.server_storage_limit,self.server_bandwidth_limit, self.video_vmaf_for_episode, 
                    self.selected_scenario_video_storage, self.selected_scenario_num_requests,video_full_version_bits,server_assignment)
                    
                
                
            print('---------------------Baseline Algorithm----------------------------')
            print(f'eg_dff_quality: {eg_dff_quality},  eg_dff_refuse_ratio: {( eg_dff_refuse_ratio):.4f}')
            print("eg_bsra_quality: ",eg_bsra_quality,'eg_bsra_refuse_ratio:',eg_bsra_refuse_ratio)
            print("eg_rg_quality: ",eg_rg_quality,'eg_rg_refuse_ratio:',eg_rg_refuse_ratio)
            print('qsg_dff_quality',qsg_dff_quality,'qsg_dff_refuse_ratio',(qsg_dff_refuse_ratio))
            print('qsg_bsra_quality',qsg_bsra_quality,'qsg_bsra_refuse_ratio',(qsg_bsra_refuse_ratio))
            print('qsg_rg_quality',qsg_rg_quality,'qsg_rg_refuse_ratio',(qsg_rg_refuse_ratio))
            
           
            
            print_reward=fallback_quality#/self.oracle_quality
            reward=self.total_reward#current_r_val#
            print(f"DRL total reward: {self.total_reward}")
            #print(f"self.sum_r_q: {(self.sum_r_q):.6f}, self.sum_r_banlace_factor： {(self.sum_r_std):.6f}")
            #exit(1)
            info["episode_reward"] = self.total_reward
            self.logging_reward.append(print_reward)
            self.episode_cnt+=1
            """
           
        
        # === 🌐 每50个视频打印一次调试信息 ===
        #if self.current_step % 50 == 0 or self.current_step == len(self.video_ids_for_episode):
        if self.current_step == len(self.video_ids_for_episode):
            print('-----------------DRL-----------------------------')   
            print(f"\n🟢episode :{self.episode_cnt} Step {self.current_step} Scenario: {self.selected_scenario_idx}")
            print('total_reward',self.total_reward)
            #print(f"🎯 Action chosen       : Server {action}")
            #print(f"ver_cnt_list: {self.ver_cnt_list}")
            print(f"fallback_vmaf",(fallback_quality))
            print(f"expected vmaf",expected_quality)
            total_predict_vmaf = np.sum(self.predict_based_server_vmaf)
            total_predict_req = np.sum(self.predict_based_server_num_request) + 1e-6
            avg_predict_vmaf = total_predict_vmaf / total_predict_req
            print(f"✅ Predict Avg VMAF: {avg_predict_vmaf:.4f}")
            print(f"📦 Total Storage used        : {np.sum(self.server_storage_used)}")
            
            print(f"total video Storage ratio : {(sum(self.server_storage_used)/(np.sum(self.server_storage_limit))*100):.2f}%")
            print(f"📦 Storage ratio       : {self.server_storage_used_ratio}")

            #print(f"📶 Predicted BW Ratio  : {self.server_bandwidth_load_ratio}")
            #print(f"📶 Real BW Ratio       : {self.real_server_bandwidth_load_ratio}")
            #print(f"std Real BW Ratio:{np.std(self.real_server_bandwidth_load_ratio)}")
            #print(f"self.real_server_vmaf: {self.real_server_vmaf}")
            #print(f"self.real_server_num_request: {self.real_server_num_request}, Toto_num_req:{np.sum(self.real_server_num_request)}")
            #print(f"server_quality",server_quality)
            #print(f"self.refuse_cnt",self.refuse_cnt)
            print(f"refuse_ratio: {(self.refuse_cnt/np.sum(self.real_server_num_request)*100):.2f}%")
            print(f"per_server_refuse : {self.refuse_cnt_list}")
            if(is_train==False):
                self.drl_quality=fallback_quality
                self.drl_refuse_ratio=(self.refuse_cnt/np.sum(self.real_server_num_request))
            print(f"🏆 Reward       : {reward:.6f}")
            #print(f"total_server_exceed_bw_ratio: {(total_server_exceed_bw_ratio):.4f} total_server_exceed_bw: {(total_server_exceed_bw):.4f}")
            #print('server_exceed_bw',server_exceed_bw)
            #print(f"mask: {mask}")
            #exit(1)
        #print("📤 step reward type:", type(reward), "value:", reward)

        
        #if(self.current_step>=5):
        #    exit(1)
        
        return self.state.copy(), reward, done, False, info
    def get_drl_metrics(self):
        """
        获取当前 DRL 决策结果的平均质量和拒绝率。
        """
        drl_quality = np.sum(self.real_server_vmaf) / (np.sum(self.real_server_num_request) + 1e-6)
        drl_refuse = self.refuse_cnt / (np.sum(self.real_server_num_request) + 1e-6)
        return {
            "request_quality": self.request_quality,
            "drl_quality": drl_quality,
            "drl_refuse_ratio": drl_refuse
        }

    def get_baseline_metrics(self, scenario_id):
        """
        获取指定 scenario_id 的 baseline 算法指标。
        """
        return {
            "eg_dff_quality": self.eg_dff_quality_all_scenarios[scenario_id],
            "eg_dff_refuse_ratio": self.eg_dff_refuse_ratios_all_secenarios[scenario_id],
            "eg_bsra_quality": self.eg_bsra_quality_all_scenarios[scenario_id],
            "eg_bsra_refuse_ratio": self.eg_bsra_refuse_ratios_all_secenarios[scenario_id],
            "eg_rg_quality": getattr(self, "eg_rg_quality", 0),
            "eg_rg_refuse_ratio": getattr(self, "eg_rg_refuse_ratio", 0),
            "qsg_dff_quality": self.qsg_dff_quality_all_scenarios[scenario_id],
            "qsg_dff_refuse_ratio": self.qsg_dff_refuse_ratios_all_secenarios[scenario_id],
            "qsg_bsra_quality": self.qsg_bsra_quality_all_scenarios[scenario_id],
            "qsg_bsra_refuse_ratio": self.qsg_bsra_refuse_ratios_all_secenarios[scenario_id],
            "qsg_rg_quality": getattr(self, "qsg_rg_quality", 0),
            "qsg_rg_refuse_ratio": getattr(self, "qsg_rg_refuse_ratio", 0)
        }

    def fallback_version_popularity(self,predict_num_request_video, full_version_bits):
        """
        根据 full_version_bits 对预测人气度向下 fallback。

        参数：
            predict_num_request_video: np.array, shape=(num_ver,)，每个版本预测请求数
            full_version_bits: np.array, shape=(num_ver,)，每个版本是否储存（0或1）

        返回：
            fallback_version_pop: np.array, shape=(num_ver,)，fallback 后每个版本最终对应人气度
        """
        num_ver = len(predict_num_request_video)
        fallback_version_pop = np.zeros(num_ver)

        for j in range(num_ver):
            if full_version_bits[j] == 1:
                fallback_version_pop[j] += predict_num_request_video[j]
            else:
                # fallback 到 <= j 中最高的已存储版本
                for k in reversed(range(0, j + 1)):
                    if full_version_bits[k] == 1:
                        fallback_version_pop[k] += predict_num_request_video[j]
                        break
                # 如果找不到任何 fallback（即所有 lower version 都没存），丢弃不管

        return fallback_version_pop
    def update_video_popularity_with_noise(self,video_popularity,noise_std):

        """

        기존 방식으로 실제 인기도(self.video_popularity)를 업데이트한 후,

        노이즈를 추가하여 예측 인기도(self.predicted_video_popularity)를 생성 (정규화 포함)

        """

        # 🎯 실제 인기도 업데이트 (Zipf 등 기반)

        #self.update_video_popularity()



        # 🎯 예측 오류 시뮬레이션을 위한 노이즈 추가

        #noise = np.random.normal(loc=0, scale=noise_std, size=video_popularity.shape)
        #noise=np.clip(noise_std*1.5, 0.005, None)
        #mean_noise=np.mean(noise)
        #print('mean_noise',mean_noise)
        
        

        # 🎯 음수 방지 후 정규화하여 예측 인기도 생성
        #noisy_popularity=video_popularity.copy()
        #noisy_popularity+=noise
        #noisy_popularity = np.clip(video_popularity *(1+noise_std), video_popularity *(1-noise_std), None)
        
        #noise = np.random.uniform(-noise_std, noise_std, size=video_popularity.shape)
        noise = np.random.normal(loc=noise_std, scale=0.2, size=video_popularity.shape)
        noise = np.clip(noise, noise_std - 0.2, noise_std + 0.2)
        noisy_popularity = video_popularity * (1 + noise)
        noisy_popularity = np.clip(noisy_popularity, 5e-4, None)

        #noisy_popularity = np.clip(self.video_popularity +noise, 0.0000001, None)
        #self.predicted_video_popularity = noisy_popularity / noisy_popularity.sum()
        return noisy_popularity / noisy_popularity.sum()
    def get_valid_action_mask(self):
        version_mask = np.ones(num_ver - 1, dtype=np.int8)  # 版本 1~6 的初始选择
        server_storage_mask = np.zeros(num_server, dtype=np.int8)
        server_mask = np.zeros(num_server, dtype=np.int8)
        self.mask_done = False
        if self.current_step >= num_video_per_day:
            version_masks = [
            np.array([1, 1], dtype=np.int8) if bit == 1 else np.array([1, 0], dtype=np.int8)
            for bit in version_mask
            ]
            final_mask = np.concatenate([server_mask] + version_masks).astype(bool)
            return final_mask  # 无动作空间，全部 mask 掉
        video_idx = self.sorted_index[self.current_step]
        storage_vector = self.selected_scenario_video_storage[video_idx]  # [v0, v1, ..., v6]
        
        while True:
            # ✅ 当前视频的所有版本的 storage vector（长度 7）
            

            # ✅ 当前选择的版本 1~6 的大小总和（v0 不管）
            total_video_size = np.sum(storage_vector[1:][version_mask == 1])
            #print('total_video_size',total_video_size)
            #print('mask total_video_size',total_video_size)
            #print('self.server_storage_used[i]',self.server_storage_used)
            #print('self.server_storage_limit',self.server_storage_limit)
            # ✅ 判断每台 server 是否可以接纳这些版本
            for i in range(num_server):
                if self.server_storage_used[i] + total_video_size <= self.server_storage_limit[i]:
                    server_storage_mask[i] = 1
                else:
                    server_storage_mask[i] = 0

            if server_storage_mask.sum() > 0:
                break

            if version_mask.sum() == 0:
                self.mask_done = True
                break
            #print('version_mask',version_mask)
            # ✅ 移除当前最大版本（从高往低删）
            high_idx = np.max(np.where(version_mask == 1)[0])
            version_mask[high_idx] = 0
   
        server_mask = server_storage_mask.copy()
        # ✅ 构造最终 mask：server + 每个版本的两位
        version_masks = [
            np.array([1, 1], dtype=np.int8) if bit == 1 else np.array([1, 0], dtype=np.int8)
            for bit in version_mask
        ]
        final_mask = np.concatenate([server_mask] + version_masks).astype(bool)
        #print()
        #exit(5)
        return final_mask


        


class RewardLoggingCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode_reward" in info and info["episode_reward"] > 0:
                self.episode_rewards.append(info["episode_reward"])
                print(f"✅ Episode reward: {info['episode_reward']:.4f}")
        return True

def convert_to_builtin_type(obj):
    """
    将 NumPy 类型递归转换为 Python 原生类型，以便用于 JSON 序列化。
    """
    if isinstance(obj, dict):
        return {str(k): convert_to_builtin_type(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_builtin_type(v) for v in obj]
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj
import pandas as pd
import os

def save_scenario_metrics_to_csv(csv_path_quality, csv_path_refuse, scenario_id, drl_metrics, baseline_metrics):
    """
    将每个 scenario 的质量和拒绝率写入两个 CSV 文件。
    列顺序: drl, eg_dff, eg_bsra, eg_rg, qsg_dff, qsg_bsra, qsg_rg
    """
    os.makedirs(os.path.dirname(csv_path_quality), exist_ok=True)

    # 质量
    quality_row = {
        "scenario": scenario_id,
        "drl": drl_metrics["drl_quality"],
        "eg_dff": baseline_metrics["eg_dff_quality"],
        "eg_bsra": baseline_metrics["eg_bsra_quality"],
        "eg_rg": baseline_metrics["eg_rg_quality"],
        "qsg_dff": baseline_metrics["qsg_dff_quality"],
        "qsg_bsra": baseline_metrics["qsg_bsra_quality"],
        "qsg_rg": baseline_metrics["qsg_rg_quality"],
    }
    df_q = pd.DataFrame([quality_row])
    if not os.path.exists(csv_path_quality):
        df_q.to_csv(csv_path_quality, index=False)
    else:
        df_q.to_csv(csv_path_quality, mode='a', header=False, index=False)

    # 拒绝率
    refuse_row = {
        "scenario": scenario_id,
        "drl": drl_metrics["drl_refuse_ratio"],
        "eg_dff": baseline_metrics["eg_dff_refuse_ratio"],
        "eg_bsra": baseline_metrics["eg_bsra_refuse_ratio"],
        "eg_rg": baseline_metrics["eg_rg_refuse_ratio"],
        "qsg_dff": baseline_metrics["qsg_dff_refuse_ratio"],
        "qsg_bsra": baseline_metrics["qsg_bsra_refuse_ratio"],
        "qsg_rg": baseline_metrics["qsg_rg_refuse_ratio"],
    }
    df_r = pd.DataFrame([refuse_row])
    if not os.path.exists(csv_path_refuse):
        df_r.to_csv(csv_path_refuse, index=False)
    else:
        df_r.to_csv(csv_path_refuse, mode='a', header=False, index=False)

if __name__ == "__main__":

    is_train =  False #False True _lamda1.5
    error_ratio=0.1
    #
    model_path ="ppo_model_5TB_lamda13_HPV_ver9_new.pth"#"./model/ver9/bitrate/ppo_model_5TB_lamda10_HPV_ver9_new_ibm.pth"#"./model/ver9/zipf/ppo_model_5TB_lamda10_HPV_ver9_new_zipf0.7.pth"#"
    env_path="vecnormalize_5TB_lamda13_HPV_ver9_new.pkl"#"./model/ver9/bitrate/vecnormalize_5TB_lamda10_HPV_ver9_new_ibm.pkl"#"./model/ver9/zipf/vecnormalize_5TB_lamda10_HPV_ver9_new_zipf0.7.pkl" #
    device = "cpu" if torch.backends.mps.is_available() else "cpu"
    print('error_ratio',error_ratio)
    def make_env():
        def _init():
            env = VersionSelectEnv()
            return ActionMasker(env, lambda env: env.get_valid_action_mask())
        return _init

    #env = DummyVecEnv([make_env()])
    num_envs = 1

    env = DummyVecEnv([make_env() for _ in range(num_envs)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_reward=1.0)
    #policy_kwargs = {
    #"net_arch": [256, 256]  # 仅定义隐藏层大小
    #}

    model = MaskablePPO(
        "MlpPolicy",
        env,
        verbose=1,
        device=device,
        n_steps=4096,  # 더 작은 업데이트 주기
        batch_size=2048,  # 배치 크기 감소
        n_epochs=20,  # 학습 과적합 방지
        learning_rate=3e-4,  # 학습률 증가 0.03   1e-5
        gamma=0.99,          
        gae_lambda=0.95,     
        clip_range=0.2,      
        ent_coef=0.005,  # 탐색 강화 70 0.005
        vf_coef=0.5,         
        max_grad_norm=0.5,   
        target_kl=0.02    #0.03
        
    )
    """
    model = MaskablePPO(
        "MlpPolicy",
        env,
        n_steps=1024,  # 더 작은 업데이트 주기
        batch_size=512,  # 배치 크기 감소
        n_epochs=20,  # 학습 과적합 방지
        learning_rate=5e-5,  # 학습률 증가 0.03
        gamma=0.99,          
        gae_lambda=0.95,     
        clip_range=0.2,      
        ent_coef=0.05,  # 탐색 강화
        vf_coef=0.5,         
        max_grad_norm=0.5,   
        target_kl=0.03    #0.03
        
    )
    """
    if is_train:
        callback = RewardLoggingCallback()
        model.learn(total_timesteps=8000000, callback=callback)
        model.save(model_path)
        env.save(env_path)
        import matplotlib.pyplot as plt
        log_reward = env.get_attr("logging_reward")[0]
        print(f"✅ 모델 저장 완료: {model_path}")
         # 🟡 Reward 曲线
        plt.figure()
        plt.plot(range(len(log_reward)), log_reward, label="Reward", color='orange')
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("Reward Over Time")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    else:
        # 推理阶段，直接用原始环境
        """
        def make_env():
            def _init():
                env = VersionSelectEnv()
                return ActionMasker(env, lambda env: env.get_valid_action_mask())
            return _init
        env = DummyVecEnv([make_env()]) 
        model = MaskablePPO.load(model_path, env=DummyVecEnv([make_env()]))

        obs= env.reset()
        done = False

        while not done:
            action_masks = env.get_attr("get_valid_action_mask")[0]()
    
            # deterministic=True，避免策略不稳定
            action, _ = model.predict(obs, action_masks=action_masks)
            obs, reward, done,_ = env.step(action)
            #print(f"▶️ 테스트 스텝 보상: {reward} action :{obs}")

        """
        
        def load_eval_env(scenario_id):
                def _init():
                    env = VersionSelectEnv()
                    env.set_decision_scenario(scenario_id)
                    return ActionMasker(env, lambda env: env.get_valid_action_mask())
                base_env = DummyVecEnv([_init])
                vec_env = VecNormalize.load(env_path, base_env)
                vec_env.training = False
                vec_env.norm_reward = False
                return vec_env
        
        # 统计所有 scenario 的推理结果
        n_scenarios = 47  # 一共有 47 个 scenario
        all_rewards = []
        all_actions = []
        result_dict = {}
        #env = load_eval_env(scenario_id)
        #model = MaskablePPO.load(model_path, env=env)
        
        for scenario_id in range(14,21):
            # 重新创建环境并设置当前 scenario
            #def make_env():
            #    def _init():
            #        env = VersionSelectEnv()
            #        env.set_decision_scenario(scenario_id)  # 如果你支持多 scenario，需要定义这个方法
            #        return ActionMasker(env, lambda env: env.get_valid_action_mask())
            #    return _init
            
            
            #env = DummyVecEnv([make_env()])  # 每次用新的 env 初始化模型
            env = load_eval_env(scenario_id)
            model = MaskablePPO.load(model_path, env=env)
            obs = env.reset()
            done = False
            episode_reward = 0
            episode_actions = []
            
            while not done:
                action_masks = env.get_attr("get_valid_action_mask")[0]()
                #, deterministic=True
                action, _ = model.predict(obs, action_masks=action_masks, deterministic=True)
                obs, reward, done, _ = env.step(action)
            full_version_bits = env.envs[0].drl_full_version_bits
            result_dict[str(scenario_id)] = {
                str(video_idx): version_bits
                for video_idx, version_bits in full_version_bits.items()
            }
        
        
    
        print('error_ratio',error_ratio)
        exit(1)
        # 保存为 JSON 文件
        os.makedirs("drl_result", exist_ok=True)
        cleaned_result = convert_to_builtin_type(result_dict)
        with open("drl_result/drl_decision_results.json", "w") as f:
            json.dump(cleaned_result, f, indent=2)

        print("🎉 所有 scenario 推理完成，结果已保存到 drl_decision_results.json")
        