import numpy as np
import datagenerator_ver3 as dg
import random
num_new_video=dg.num_remove
num_video_per_day=dg.num_video_init
num_day=dg.num_day
num_server=dg.num_server
num_ver=dg.num_ver
num_scenario=0
global_bitrates=dg.global_bitrates


def fallback_version_popularity(predict_num_request_video, full_version_bits):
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



def update_server_qoe(server, vmaf_list, selected_vers, n_request_vers,server_bandwidth_load,server_num_req,server_vmaf,server_bandwidth_limit,
        expected_server_num_req=None,expected_server_vmaf=None,refuse_cnt_list=None,ver_cnt_list=None):
        """
        更新指定服务器的 VMAF 总和（QoE）与请求数。
        - 若版本未被选中，将该版本请求降级到最接近的选中高版本
        - 若带宽超限，该请求的 VMAF 贡献为 0（拒绝服务）
        """
        server_bandwidth_load = server_bandwidth_load.copy()
        server_num_req = server_num_req.copy()
        server_vmaf = server_vmaf.copy()
        n_request_vers=n_request_vers.copy()
        selected_vers=selected_vers.copy()
        #selected_vers[6]=0
        #print('n_request_vers',n_request_vers)
        #print('selected_vers',selected_vers)
        if expected_server_vmaf is not None:
            expected_server_vmaf=expected_server_vmaf.copy()
            expected_server_num_req=expected_server_num_req.copy()
        for ver in reversed(range(num_ver)):
            #print(f"n_request_vers[ver]",n_request_vers[ver])
            n_req = int(n_request_vers[ver])  # 当前版本的请求数
            if ver_cnt_list is not None:
                #여기는 외부 list의 값을 같이 변환다.
                ver_cnt_list[ver]+=n_req
            if n_req == 0:
                continue
            
            if selected_vers[ver] == 1:
                effective_ver = ver
            else:
                #print('fallback',ver,n_req)
                effective_ver = -1
                for alt_ver in reversed(range(ver)):  # 从 ver-1 向下找
                    if selected_vers[alt_ver] == 1:
                        effective_ver = alt_ver
                        break
                if effective_ver == -1:
                    print('effective_ver error')
                    exit(1)
                    continue  # 没有任何可降级版本（理论上不太可能）
                #print('fallback',effective_ver,n_req)
            if(effective_ver>ver):
                exit(5)
            # 获取该版本的 bitrate 与 vmaf
            bitrate = global_bitrates[effective_ver]
            vmaf = vmaf_list[effective_ver]
           
            for _ in range(n_req):
                server_num_req[server] += 1  # 总请求数无条件 +1
                if (expected_server_vmaf is not None):
                    #expected_vmaf=vmaf_list[ver]
                    expected_server_vmaf[server] += vmaf
                    expected_server_num_req[server]+=1
                # 检查是否超出带宽限制
                if server_bandwidth_load[server] + bitrate <= server_bandwidth_limit[server]:
                    server_bandwidth_load[server] += bitrate
                    server_vmaf[server] += vmaf
                    
                else:
                    #print('exceed')
                    if(refuse_cnt_list is not None):
                        refuse_cnt_list[server]+=1
                        #server_vmaf[server]-=5
        #exit(1)

        if expected_server_vmaf is not None:
            return server_bandwidth_load, server_num_req,server_vmaf,expected_server_num_req, expected_server_vmaf,refuse_cnt_list if refuse_cnt_list is not None else None
        return server_bandwidth_load, server_num_req,server_vmaf


#server assignment algorithms
def assign_videos_to_servers_bsra(
    full_version_bits: np.ndarray,                    # shape [n_video, n_ver]，每个视频是否选择该版本（0/1）
    video_vmaf_for_episode: np.ndarray,               # shape [n_video, n_ver]，每个版本的 VMAF
    video_pops: np.ndarray,                           # shape [n_video, n_ver]，每个版本的请求数（可以是预测的）
    global_bitrates: np.ndarray,                      # shape [n_ver]，每个版本的比特率
    selected_scenario_video_storage: np.ndarray,      # shape [n_video, n_ver]，每个版本的存储大小
    server_storage_limit_vector: np.ndarray,          # shape [n_server]，服务器的最大存储
    server_bandwidth_limit_vector: np.ndarray         # shape [n_server]，服务器的最大带宽（目前用于打分）
) -> np.ndarray:
    """
    按 VMAF/Storage 性价比排序视频并分配到服务器。
    返回每个视频被分配到的服务器编号。
    """
    epsilon = 1e-6
    n_video, n_ver = full_version_bits.shape
    n_server = len(server_storage_limit_vector)

    # Step 1: 计算每个视频的总 VMAF、带宽、存储（带降级 fallback）
    video_total_vmaf = np.zeros(n_video)
    video_total_bw = np.zeros(n_video)
    video_total_storage = np.zeros(n_video)

    for v in range(n_video):
        selected_vers = full_version_bits[v]
        vmaf_list = video_vmaf_for_episode[v]
        requests = video_pops[v]

        for ver in range(n_ver):
            req = requests[ver]
            if req == 0:
                continue
            if selected_vers[ver] == 1:
                used_ver = ver
            else:
                fallback = -1
                for fb in reversed(range(ver)):
                    if selected_vers[fb] == 1:
                        fallback = fb
                        break
                if fallback == -1:
                    continue
                used_ver = fallback

            video_total_vmaf[v] += req * vmaf_list[used_ver]
            video_total_bw[v] += req * global_bitrates[used_ver]

        video_total_storage[v] = np.sum(selected_vers * selected_scenario_video_storage[v])

    # Step 2: 按 VMAF/Storage 值排序视频
    

    server_storage_used = np.zeros(n_server)
    server_bandwidth_load = np.zeros(n_server)
    server_assignment = np.full(n_video, -1, dtype=int)

    for v in range(n_video):
        storage_need = video_total_storage[v]

        best_score = float("inf")
        best_server = -1
        video_value_score = video_total_vmaf / (video_total_storage + epsilon)
        video_sorted = np.argsort(-video_value_score)
        for s in range(n_server):
            remain_storage = server_storage_limit_vector[s] - server_storage_used[s]
            if remain_storage < storage_need:
                continue

            used_storage_ratio = server_storage_used[s] / (server_storage_limit_vector[s] + epsilon)
            used_bw_ratio = server_bandwidth_load[s]  # 可以换公式

            score = (server_bandwidth_load[s]/server_bandwidth_limit_vector[s])/(1-used_storage_ratio+epsilon)  # 越低越好

            if score < best_score:
                best_score = score
                best_server = s

        if best_server != -1:
            server_assignment[v] = best_server
            server_storage_used[best_server] += storage_need
            server_bandwidth_load[best_server] += video_total_bw[v]
       # else:
       #     # 若没有 server 能装下，就随机分配（可选）
       #     fallback_server = np.random.randint(0, n_server)
       #     server_assignment[v] = fallback_server
       #     server_storage_used[fallback_server] += storage_need
       #     server_bandwidth_load[fallback_server] += video_total_bw[v]

    return server_assignment



def assign_videos_to_servers_rg(
    full_version_bits: np.ndarray,
    video_vmaf_for_episode: np.ndarray,
    video_pops: np.ndarray,
    global_bitrates: np.ndarray,
    selected_scenario_video_storage: np.ndarray,
    server_storage_limit_vector: np.ndarray,
    server_bandwidth_limit_vector: np.ndarray
) -> np.ndarray:
    
    """
    随机分配视频到服务器，使用 mask 筛掉容量不足的服务器，找不到就随机 fallback。
    """
    n_video, n_ver = full_version_bits.shape
    n_server = len(server_storage_limit_vector)

    video_total_storage = np.sum(full_version_bits * selected_scenario_video_storage, axis=1)

    server_storage_used = np.zeros(n_server)
    server_assignment = np.full(n_video, -1, dtype=int)

    for v in range(n_video):
        storage_need = video_total_storage[v]
        remain_storage = server_storage_limit_vector - server_storage_used
        valid_mask = remain_storage >= storage_need

        if np.any(valid_mask):
            valid_servers = np.flatnonzero(valid_mask)
            selected_server = np.random.choice(valid_servers)
        else:
            selected_server = np.random.randint(0, n_server)

        server_assignment[v] = selected_server
        server_storage_used[selected_server] += storage_need

    return server_assignment


def assign_videos_to_servers_dynamic_first_fit(
    full_version_bits: np.ndarray,
    video_vmaf_for_episode: np.ndarray,
    video_pops: np.ndarray,
    global_bitrates: np.ndarray,
    selected_scenario_video_storage: np.ndarray,
    server_storage_limit_vector: np.ndarray,
    server_bandwidth_limit_vector: np.ndarray,
    isOracle=False
) -> np.ndarray:
    """
    使用归一化值进行比较和分配的 STATIC-FIRST-FIT 算法版本。
    所有值归一化后再参与带宽/存储比计算和服务器资源判断。
    """
    epsilon = 1e-6
    n_video, n_ver = full_version_bits.shape
    n_server = len(server_storage_limit_vector)

    # Step 1: 计算每个视频的实际带宽需求（含 fallback）和存储大小
    video_total_bw = np.zeros(n_video)
    video_total_storage = np.zeros(n_video)

    for v in range(n_video):
        selected_vers = full_version_bits[v]
        requests = video_pops[v]

        for ver in range(n_ver):
            req = requests[ver]
            if req == 0:
                continue
            if selected_vers[ver] == 1:
                used_ver = ver
            else:
                fallback = -1
                for fb in reversed(range(ver)):
                    if selected_vers[fb] == 1:
                        fallback = fb
                        break
                if fallback == -1:
                    continue
                used_ver = fallback

            video_total_bw[v] += req * global_bitrates[used_ver]

        video_total_storage[v] = np.sum(selected_vers * selected_scenario_video_storage[v])

    # Step 2: 所有值归一化（总和为1）
    server_storage_sum = np.sum(server_storage_limit_vector) + epsilon
    server_bandwidth_sum = np.sum(server_bandwidth_limit_vector) + epsilon
    
    video_bw_sum = np.sum(video_total_bw) + epsilon
    video_storage_sum = np.sum(video_total_storage) + epsilon

    video_total_bw_norm = video_total_bw / video_bw_sum
    video_total_storage_norm = video_total_storage / server_storage_sum
    if(isOracle==True):
        video_total_bw_norm = video_total_bw #/ server_bandwidth_sum
    #video_total_storage_norm = video_total_storage / server_storage_sum

    

    server_storage_limit_norm = server_storage_limit_vector / server_storage_sum
    server_bandwidth_limit_norm = server_bandwidth_limit_vector / server_bandwidth_sum

    # Step 3: 按照归一化后的带宽/存储比排序
    bw_space_ratio = video_total_bw_norm / (video_total_storage_norm + epsilon)
    sorted_video_idx = np.argsort(-bw_space_ratio).tolist()#list(range(len(bw_space_ratio)))#

    # Step 4: 初始化服务器剩余资源（归一化后）
    server_remain_storage = server_storage_limit_norm.copy()
    server_remain_bandwidth = server_bandwidth_limit_norm.copy()
    server_assignment = np.full(n_video, -1, dtype=int)
    
    server_bw_space_ratio = server_remain_bandwidth / (server_remain_storage + epsilon)
    sorted_server_idx = np.argsort(-server_bw_space_ratio)
    # Step 5: STATIC-FIRST-FIT 分配逻辑（全程使用归一化值）
    while sorted_video_idx:
        i = sorted_video_idx.pop(0)
        xi = video_total_storage_norm[i]
        bi = video_total_bw_norm[i]

        
        
        for j in sorted_server_idx:
            if xi <= server_remain_storage[j]:
                if bi <= server_remain_bandwidth[j]:
                    # 完全分配成功
                    server_assignment[i] = j
                    server_remain_storage[j] -= xi
                    server_remain_bandwidth[j] -= bi
                    break
                 
                    
        if(server_assignment[i]==-1):
            # ❗所有服务器都不能满足存储需求，随机分配一个服务器（强行塞）
            j = sorted_server_idx[0]#random.randint(0, len(server_remain_storage) - 1)#
            server_assignment[i] = j
            server_remain_storage[j] -= xi  # 即使为负
            server_remain_bandwidth[j] -= bi  # 即使为负
    #print('server_remain_storage',server_remain_storage)
    #count_neg1 = np.sum(server_assignment == -1)
    #print(f"🔍 值为 -1 的元素个数：{count_neg1}")
    return server_assignment



def run_oracle_baseline(
    video_request_ratio,                    # 每个视频的总请求比率 [video]，当前未使用
    server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
    server_bandwidth_limit_vector,         # 每台服务器最大带宽容量（当前未使用）
    video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
    selected_scenario_video_storage       # 每个视频每个版本的存储大小 [video, version]
    ):
    print("🔮 Oracle 글로벌 최적 QoE 기준 계산 중...")

    from itertools import chain, combinations
    selected_scenario_video_storage=selected_scenario_video_storage.copy()


    def powerset(iterable):
        s = list(iterable)
        return chain.from_iterable(combinations(s, r) for r in range(len(s)+1))


    allocation_dict = {0: []}
    storage_used = 0.0

    # 初始化：每个视频只存 version 0，并计算基础 QoE
    current_versions = {v: [0] for v in range(num_video_per_day)}
    current_qoes = {}
    for v in range(num_video_per_day):
        request_dist = video_request_ratio[v]
        fallback_qoe = 0.0
        for ver in range(num_ver):
            req = request_dist[ver]
            fallback_qoe += req * video_vmaf_for_episode[v, 0]
        current_qoes[v] = fallback_qoe
        storage_used += selected_scenario_video_storage[v, 0]

    # 构造候选方案：为每个视频枚举版本组合，并计算效率
    candidates = []
    for v in range(num_video_per_day):
        version_sizes = selected_scenario_video_storage[v]
        vmaf = video_vmaf_for_episode[v]
        request_dist = video_request_ratio[v]

        for subset in powerset(range(1, num_ver)):
            versions = [0] + list(subset)
            total_size = version_sizes[versions].sum()

            total_qoe = 0.0
            for ver in range(num_ver):
                req = request_dist[ver]
                if ver in versions:
                    fallback_ver = ver
                else:
                    lower = [vv for vv in versions if vv < ver]
                    fallback_ver = max(lower) if lower else 0
                total_qoe += req * vmaf[fallback_ver]

            gain = total_qoe - current_qoes[v]
            extra_storage = total_size - version_sizes[0]

            if gain > 0 and extra_storage > 0:
                efficiency = gain / extra_storage
                candidates.append((efficiency, v, versions, total_qoe, total_size))

    # 按照单位效率降序排序
    candidates.sort(reverse=True, key=lambda x: x[0])  # 初始排序
    i = 0
    while i < len(candidates):
        efficiency, v, versions, new_qoe, new_total_size = candidates[i]

        old_total_size = selected_scenario_video_storage[v, current_versions[v]].sum()

        if storage_used - old_total_size + new_total_size <= np.sum(server_storage_limit_vector):
            # ✅ 应用这个组合
            storage_used = storage_used - old_total_size + new_total_size
            current_versions[v] = versions
            current_qoes[v] = new_qoe

            # ✅ 删除当前组合
            del candidates[i]

            # ✅ 更新剩下这个视频 v 的其他组合的 efficiency
            for j in range(len(candidates)):
                eff_j, v_j, vers_j, _, _ = candidates[j]
                if v_j != v:
                    continue

                # 重新算这个组合的 QoE
                request_dist = video_request_ratio[v]
                vmaf = video_vmaf_for_episode[v]
                total_qoe = 0.0
                for ver in range(num_ver):
                    req = request_dist[ver]
                    if ver in vers_j:
                        fallback_ver = ver
                    else:
                        lower = [vv for vv in vers_j if vv < ver]
                        fallback_ver = max(lower) if lower else 0
                    total_qoe += req * vmaf[fallback_ver]

                gain = total_qoe - current_qoes[v]
                total_size = selected_scenario_video_storage[v, vers_j].sum()
                extra_storage = total_size - selected_scenario_video_storage[v, 0]

                if gain > 0 and extra_storage > 0:
                    new_eff = gain / extra_storage
                    candidates[j] = (new_eff, v, vers_j, total_qoe, total_size)
                else:
                    # ❌ 没意义的组合删掉
                    candidates[j] = None

            # ✅ 干掉无效项
            candidates = [c for c in candidates if c is not None]

            # ✅ 重排
            candidates.sort(reverse=True, key=lambda x: x[0])

            # 重来
            i = 0
        else:
            i += 1

    # 构建最终版本分配字典
    for v in range(num_video_per_day):
        allocation_dict[0].append((v, current_versions[v]))
    # 假设已经有：allocation_dict[0] = [(v, [selected_versions])]
    full_version_bits = np.zeros((num_video_per_day, num_ver), dtype=int)
    tmp_storage=0
    for v, versions in allocation_dict[0]:
        for ver in versions:
            full_version_bits[v, ver] = 1
            tmp_storage+=selected_scenario_video_storage[v][ver]


    
        # 直接按 request 数量排序得到访问顺序（index）
    """
    sorted_index = np.argsort(-total_requests)
    for v_idx in range(num_video_per_day):
        v=sorted_index[v_idx]
        tmp_num_req=fallback_version_popularity(real_video_num_requests[v],full_version_bits[v])
        tmp_bw=np.sum(tmp_num_req*global_bitrates)
        tmp_vmaf=np.sum(tmp_num_req*video_vmaf_for_episode[v])
        total_ideal_bw+=tmp_bw
        total_ideal_vmaf+=tmp_vmaf
        if(total_ideal_bw>np.sum(server_bandwidth_limit_vector)):
            break
    #print(total_ideal_bw,np.sum(server_bandwidth_limit_vector))
    """
    server_assignment=assign_videos_to_servers_dynamic_first_fit(
    full_version_bits, video_vmaf_for_episode, video_request_ratio, global_bitrates, selected_scenario_video_storage,
    server_storage_limit_vector, server_bandwidth_limit_vector,True)
    
    
    
    return full_version_bits,server_assignment


def DRL_dff_algorithm(
    video_pops,                    # 每个视频的总请求比率 [video]，当前未使用
    server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
    server_bandwidth_limit_vector,         # 每台服务器最大带宽容量（当前未使用）
    video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
    selected_scenario_video_storage,       # 每个视频每个版本的存储大小 [video, version]
    video_num_requests,                     # 每个视频每个版本的请求数 [video, version]           # 每个视频每个版本的请求数 [video, version]
    real_video_num_requests,
    dic_full_version_bits    #{video_idx:full_version_bits}
    ):
    video_pops = video_pops.copy()
    server_storage_limit_vector = server_storage_limit_vector.copy()
    server_bandwidth_limit_vector = server_bandwidth_limit_vector.copy()
    video_vmaf_for_episode = video_vmaf_for_episode.copy()
    selected_scenario_video_storage = selected_scenario_video_storage.copy()
    video_num_requests = video_num_requests.copy()
    n_video, n_ver = video_vmaf_for_episode.shape
    full_version_bits = np.zeros((n_video, n_ver), dtype=int)
    for video_idx, version_bits in dic_full_version_bits.items():
        full_version_bits[video_idx] = version_bits
    server_assignment=assign_videos_to_servers_dynamic_first_fit(
    full_version_bits, video_vmaf_for_episode, video_pops, global_bitrates, selected_scenario_video_storage,
    server_storage_limit_vector, server_bandwidth_limit_vector)
    server_bandwidth_load = np.zeros(num_server)           # 每台服务器的带宽占用
    server_num_request = np.zeros(num_server)              # 每台服务器的请求总数
    server_vmaf_sum = np.zeros(num_server)                 # 每台服务器累积 VMAF
    expected_server_num_request = np.zeros(num_server)     # 期望请求数（可选）
    expected_server_vmaf = np.zeros(num_server)            # 期望 VMAF（可选）
    refuse_cnt_list = np.zeros(num_server)                 # 拒绝服务计数
    tmp_server_bandwidth_load = np.zeros(num_server) 
    n_video=num_video_per_day
    for v in range(n_video):                             # 遍历所有视频
        s = server_assignment[v]
        if s == -1:            
            continue                                     # 没有服务器跳过
        vmaf_list = video_vmaf_for_episode[v]            # 当前视频所有版本的 VMAF
        selected_vers = full_version_bits[v]             # 当前视频选中的版本
        n_request_vers = real_video_num_requests[v]           # 请求数
        
        tmp_server_bandwidth_load[s]+=real_video_bw
        server_bandwidth_load, server_num_request, server_vmaf_sum, expected_server_num_request, expected_server_vmaf, refuse_cnt_list = update_server_qoe(
            s,
            vmaf_list,
            selected_vers,
            n_request_vers,
            server_bandwidth_load,
            server_num_request,
            server_vmaf_sum,
            server_bandwidth_limit_vector,
            expected_server_num_request,
            expected_server_vmaf,
            refuse_cnt_list
        )
    exceed_server_bw=np.sum(tmp_server_bandwidth_load-server_bandwidth_limit_vector)
    exceed_server_bw_ratio=exceed_server_bw/np.sum(server_bandwidth_limit_vector)
    server_avg_vmaf = np.sum(server_vmaf_sum) / np.sum(server_num_request + 1e-6)
    expected_server_avg_vmaf = np.sum(expected_server_vmaf) / np.sum(expected_server_num_request + 1e-6)
    refuse_cnt=np.sum(refuse_cnt_list)
    #total_storage=np.sum(server_storage_used)
    # === ✅ 打印 结果 ===
    """
    print('-----------------DRL_dff_algorithm -----------------------------')
    np.set_printoptions(suppress=True, precision=4)
    print(f"🎥 Server Avg VMAF:         {server_avg_vmaf}")
    print(f"🎥 Server Expected Avg VMAF:         {expected_server_avg_vmaf}")
    print(f"refuse ratio: {(refuse_cnt/np.sum(server_num_request)*100):.2f}%")
    print(f"📶 Real BW Ratio       : {server_bandwidth_load/server_bandwidth_limit_vector}")
    print(f"exceed_server_bw ratio : {(exceed_server_bw_ratio):.4} exceed_server_bw: {exceed_server_bw}")
    print(f"tmp_server_bandwidth_load: ",tmp_server_bandwidth_load-server_bandwidth_limit_vector)
    # 返回每个视频最终选择的版本
    """
    return server_avg_vmaf,expected_server_avg_vmaf,refuse_cnt/np.sum(server_num_request)

def qsg_algorithm(
        video_pops,                    # 每个视频的总请求比率 [video,ver]
        server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
        server_bandwidth_limit_vector,
        video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
        selected_scenario_video_storage      # 每个视频每个版本对应的存储大小 [video, version]    
    ):
        video_pops = video_pops.copy()
        server_storage_limit_vector = server_storage_limit_vector.copy()
        server_bandwidth_limit_vector = server_bandwidth_limit_vector.copy()
        video_vmaf_for_episode = video_vmaf_for_episode.copy()
        selected_scenario_video_storage = selected_scenario_video_storage.copy()
        
        n_video, n_ver = video_vmaf_for_episode.shape  # 获取视频数量和版本数量
        n_server = len(server_storage_limit_vector)    # 获取服务器数量

        # 定义每个版本的 bitrate（单位：Mbps），只取前 n_ver 个
        #global_bitrates = np.array(global_bitrates, dtype=np.float32)[:n_ver]

        epsilon = 1e-3                                   # 防除以 0 的微小常量
        
        video_pops/=np.sum(video_pops)
        
        total_storage_budget = np.sum(server_storage_limit_vector)  # 所有服务器的总存储上限

        # === 1️⃣ 初始化版本选择矩阵，并强制每个视频选择 version 0 ===
        full_version_bits = np.zeros((n_video, n_ver), dtype=int)  # 初始化所有版本未被选中
        total_storage_used = 0.0                                   # 当前总存储使用
        
        for v in range(n_video):  # 遍历每个视频
            full_version_bits[v, 0] = 1                             # 强制选择最低版本 v0
            total_storage_used += selected_scenario_video_storage[v, 0]  # 加入 v0 的存储量
        
        # === 2️⃣ 构建 (video, version) 三元组并按性价比全局排序（排除 v0）===
        version_tuples = []  # 存储所有 (v, ver, score)

        for v in range(n_video):                # 遍历每个视频
            for ver in range(1, n_ver):         # 从 version 1 开始（v0 已选）
                size = selected_scenario_video_storage[v, ver]#global_bitrates[ver]#selected_scenario_video_storage[v, ver]/np.sum(selected_scenario_video_storage[v])  # 当前版本的存储大小
                if size <= 0:
                    continue                    # 跳过无效版本
                vmaf = video_vmaf_for_episode[v, ver]           # 当前版本的 VMAF
                req = video_pops[v, ver]                # 当前版本的请求数
                score = (vmaf*req ) / (size + epsilon)         # 计算性价比
                version_tuples.append((v, ver, score))          # 添加到版本候选列表

        version_tuples.sort(key=lambda x: -x[2])                # 按照性价比从高到低排序

        # === 3️⃣ 贪心选择版本，直到存储超限为止 ===
        for v, ver, _ in version_tuples:                        # 遍历排序后的版本三元组
            if full_version_bits[v, ver] == 1:
                continue                                        # 已经被选中就跳过
            size = selected_scenario_video_storage[v, ver]      # 当前版本的存储大小
            if total_storage_used + size > total_storage_budget:
                break                                        # 加上会超限则跳过
            full_version_bits[v, ver] = 1                       # 标记版本被选中
            total_storage_used += size                          # 累加使用的存储空间

        return full_version_bits

def EGalgorithm(
    video_pops,                    # 每个视频的总请求比率 [video]，当前未使用
    server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
    server_bandwidth_limit_vector,         # 每台服务器最大带宽容量（当前未使用）
    video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
    selected_scenario_video_storage       # 每个视频每个版本的存储大小 [video, version]
):
    #print("🔮 Oracle 글로벌 최적 QoE 기준 계산 중...")
    video_pops = video_pops.copy()
    server_storage_limit_vector = server_storage_limit_vector.copy()
    server_bandwidth_limit_vector = server_bandwidth_limit_vector.copy()
    video_vmaf_for_episode = video_vmaf_for_episode.copy()
    selected_scenario_video_storage = selected_scenario_video_storage.copy()
    video_pops=video_pops/np.sum(video_pops)
    from itertools import chain, combinations

    def powerset(iterable):
        s = list(iterable)
        return chain.from_iterable(combinations(s, r) for r in range(len(s)+1))

    num_video_per_day = video_vmaf_for_episode.shape[0]
    num_ver = video_vmaf_for_episode.shape[1]

    allocation_dict = {0: []}
    storage_used = 0.0

    # 初始化：每个视频只存 version 0，并计算基础 QoE
    current_versions = {v: [0] for v in range(num_video_per_day)}
    current_qoes = {}
    for v in range(num_video_per_day):
        request_dist = video_pops[v]
        fallback_qoe = 0.0
        for ver in range(num_ver):
            req = request_dist[ver]
            fallback_qoe += req * video_vmaf_for_episode[v, 0]
        current_qoes[v] = fallback_qoe
        storage_used += selected_scenario_video_storage[v, 0]

    # 构造候选方案：为每个视频枚举版本组合，并计算效率
    candidates = []
    for v in range(num_video_per_day):
        version_sizes = selected_scenario_video_storage[v]
        vmaf = video_vmaf_for_episode[v]
        request_dist = video_pops[v]

        for subset in powerset(range(1, num_ver)):
            versions = [0] + list(subset)
            total_size = version_sizes[versions].sum()

            total_qoe = 0.0
            for ver in range(num_ver):
                req = request_dist[ver]
                if ver in versions:
                    fallback_ver = ver
                else:
                    lower = [vv for vv in versions if vv < ver]
                    fallback_ver = max(lower) if lower else 0
                total_qoe += req * vmaf[fallback_ver]

            gain = total_qoe - current_qoes[v]
            extra_storage = total_size - version_sizes[0]

            if gain > 0 and extra_storage > 0:
                efficiency = gain / extra_storage
                candidates.append((efficiency, v, versions, total_qoe, total_size))

    # 按照单位效率降序排序
    candidates.sort(reverse=True, key=lambda x: x[0])  # 初始排序

    i = 0
    while i < len(candidates):
        efficiency, v, versions, new_qoe, new_total_size = candidates[i]

        old_total_size = selected_scenario_video_storage[v, current_versions[v]].sum()

        if storage_used - old_total_size + new_total_size <= np.sum(server_storage_limit_vector)*0.95:
            # ✅ 应用这个组合
            storage_used = storage_used - old_total_size + new_total_size
            current_versions[v] = versions
            current_qoes[v] = new_qoe

            # ✅ 删除当前组合
            del candidates[i]

            # ✅ 更新剩下这个视频 v 的其他组合的 efficiency
            
            for j in range(len(candidates)):
                eff_j, v_j, vers_j, _, _ = candidates[j]
                if v_j != v:
                    continue

                # 重新算这个组合的 QoE
                request_dist = video_pops[v]
                vmaf = video_vmaf_for_episode[v]
                total_qoe = 0.0
                for ver in range(num_ver):
                    req = request_dist[ver]
                    if ver in vers_j:
                        fallback_ver = ver
                    else:
                        lower = [vv for vv in vers_j if vv < ver]
                        fallback_ver = max(lower) if lower else 0
                    total_qoe += req * vmaf[fallback_ver]

                gain = total_qoe - current_qoes[v]
                total_size = selected_scenario_video_storage[v, vers_j].sum()
                extra_storage = total_size - selected_scenario_video_storage[v, 0]

                if gain > 0 and extra_storage > 0:
                    new_eff = gain / extra_storage
                    candidates[j] = (new_eff, v, vers_j, total_qoe, total_size)
                else:
                    # ❌ 没意义的组合删掉
                    candidates[j] = None
            
            # ✅ 干掉无效项
            candidates = [c for c in candidates if c is not None]

            # ✅ 重排
            #candidates.sort(reverse=True, key=lambda x: x[0])

            # 重来
            i = 0

        else:
            i += 1

    # 构建最终版本分配字典
    for v in range(num_video_per_day):
        allocation_dict[0].append((v, current_versions[v]))
    # 假设已经有：allocation_dict[0] = [(v, [selected_versions])]
    full_version_bits = np.zeros((num_video_per_day, num_ver), dtype=int)

    for v, versions in allocation_dict[0]:
        for ver in versions:
            full_version_bits[v, ver] = 1
    return full_version_bits
    
    
def eg_bsra_algorithm(
    video_pops,                    # 每个视频的总请求比率 [video]，当前未使用
    server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
    server_bandwidth_limit_vector,         # 每台服务器最大带宽容量（当前未使用）
    video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
    selected_scenario_video_storage       # 每个视频每个版本的存储大小 [video, version]

):
    video_pops = video_pops.copy()
    server_storage_limit_vector = server_storage_limit_vector.copy()
    server_bandwidth_limit_vector = server_bandwidth_limit_vector.copy()
    video_vmaf_for_episode = video_vmaf_for_episode.copy()
    selected_scenario_video_storage = selected_scenario_video_storage.copy()
    video_pops=video_pops/np.sum(video_pops)
    full_version_bits=EGalgorithm(video_pops,server_storage_limit_vector,server_bandwidth_limit_vector,video_vmaf_for_episode,
        selected_scenario_video_storage)
    
    server_assignment=assign_videos_to_servers_bsra(
    full_version_bits, video_vmaf_for_episode, video_pops, global_bitrates, selected_scenario_video_storage,
    server_storage_limit_vector, server_bandwidth_limit_vector)
    
    
    # 返回每个视频最终选择的版本
    return full_version_bits,server_assignment
   
def eg_dff_algorithm(
    video_pops,                    # 每个视频的总请求比率 [video]，当前未使用
    server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
    server_bandwidth_limit_vector,         # 每台服务器最大带宽容量（当前未使用）
    video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
    selected_scenario_video_storage       # 每个视频每个版本的存储大小 [video, version]
):
    video_pops = video_pops.copy()
    server_storage_limit_vector = server_storage_limit_vector.copy()
    server_bandwidth_limit_vector = server_bandwidth_limit_vector.copy()
    video_vmaf_for_episode = video_vmaf_for_episode.copy()
    selected_scenario_video_storage = selected_scenario_video_storage.copy()
    video_pops=video_pops/np.sum(video_pops)

    full_version_bits=EGalgorithm(video_pops,server_storage_limit_vector,server_bandwidth_limit_vector,video_vmaf_for_episode,
        selected_scenario_video_storage)
    
    server_assignment=assign_videos_to_servers_dynamic_first_fit(
    full_version_bits, video_vmaf_for_episode, video_pops, global_bitrates, selected_scenario_video_storage,
    server_storage_limit_vector, server_bandwidth_limit_vector)
    
    
    return full_version_bits,server_assignment

def eg_rg_algorithm(
    video_pops,                    # 每个视频的总请求比率 [video]，当前未使用
    server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
    server_bandwidth_limit_vector,         # 每台服务器最大带宽容量（当前未使用）
    video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
    selected_scenario_video_storage       # 每个视频每个版本的存储大小 [video, version]
):
    video_pops = video_pops.copy()
    server_storage_limit_vector = server_storage_limit_vector.copy()
    server_bandwidth_limit_vector = server_bandwidth_limit_vector.copy()
    video_vmaf_for_episode = video_vmaf_for_episode.copy()
    selected_scenario_video_storage = selected_scenario_video_storage.copy()
    video_pops=video_pops/np.sum(video_pops)

    full_version_bits=EGalgorithm(video_pops,server_storage_limit_vector,server_bandwidth_limit_vector,video_vmaf_for_episode,
        selected_scenario_video_storage)
    
    server_assignment=assign_videos_to_servers_rg(
    full_version_bits, video_vmaf_for_episode, video_pops, global_bitrates, selected_scenario_video_storage,
    server_storage_limit_vector, server_bandwidth_limit_vector)
    
    
    return full_version_bits,server_assignment
        
def qsg_bsra_algorithm(
    video_pops,                    # 每个视频的总请求比率 [video]，当前未使用
    server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
    server_bandwidth_limit_vector,         # 每台服务器最大带宽容量（当前未使用）
    video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
    selected_scenario_video_storage       # 每个视频每个版本的存储大小 [video, version]
):
    video_pops = video_pops.copy()
    server_storage_limit_vector = server_storage_limit_vector.copy()
    server_bandwidth_limit_vector = server_bandwidth_limit_vector.copy()
    video_vmaf_for_episode = video_vmaf_for_episode.copy()
    selected_scenario_video_storage = selected_scenario_video_storage.copy()
    video_pops=video_pops/np.sum(video_pops)
    full_version_bits=qsg_algorithm(video_pops,server_storage_limit_vector,server_bandwidth_limit_vector,video_vmaf_for_episode,
        selected_scenario_video_storage)
    server_assignment=assign_videos_to_servers_bsra(
    full_version_bits, video_vmaf_for_episode, video_pops, global_bitrates, selected_scenario_video_storage,
    server_storage_limit_vector, server_bandwidth_limit_vector)
    

    # 返回每个视频最终选择的版本
    return full_version_bits,server_assignment
    
def qsg_dff_algorithm(
    video_pops,                    # 每个视频的总请求比率 [video]，当前未使用
    server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
    server_bandwidth_limit_vector,         # 每台服务器最大带宽容量（当前未使用）
    video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
    selected_scenario_video_storage       # 每个视频每个版本的存储大小 [video, version]
   
):
    video_pops = video_pops.copy()
    server_storage_limit_vector = server_storage_limit_vector.copy()
    server_bandwidth_limit_vector = server_bandwidth_limit_vector.copy()
    video_vmaf_for_episode = video_vmaf_for_episode.copy()
    selected_scenario_video_storage = selected_scenario_video_storage.copy()
    video_pops=video_pops/np.sum(video_pops)
    full_version_bits=qsg_algorithm(video_pops,server_storage_limit_vector,server_bandwidth_limit_vector,video_vmaf_for_episode,
        selected_scenario_video_storage)
    server_assignment=assign_videos_to_servers_dynamic_first_fit(
    full_version_bits, video_vmaf_for_episode, video_pops, global_bitrates, selected_scenario_video_storage,
    server_storage_limit_vector, server_bandwidth_limit_vector)
    
    return full_version_bits,server_assignment

def qsg_rg_algorithm(
    video_pops,                    # 每个视频的总请求比率 [video]，当前未使用
    server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
    server_bandwidth_limit_vector,         # 每台服务器最大带宽容量（当前未使用）
    video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
    selected_scenario_video_storage       # 每个视频每个版本的存储大小 [video, version]
   
):
    video_pops = video_pops.copy()
    server_storage_limit_vector = server_storage_limit_vector.copy()
    server_bandwidth_limit_vector = server_bandwidth_limit_vector.copy()
    video_vmaf_for_episode = video_vmaf_for_episode.copy()
    selected_scenario_video_storage = selected_scenario_video_storage.copy()
    video_pops=video_pops/np.sum(video_pops)
    full_version_bits=qsg_algorithm(video_pops,server_storage_limit_vector,server_bandwidth_limit_vector,video_vmaf_for_episode,
        selected_scenario_video_storage)
    server_assignment=assign_videos_to_servers_rg(
    full_version_bits, video_vmaf_for_episode, video_pops, global_bitrates, selected_scenario_video_storage,
    server_storage_limit_vector, server_bandwidth_limit_vector)
    
    return full_version_bits,server_assignment
    
def simulation(
    server_storage_limit_vector,           # 每台服务器的最大存储容量 [server]
    server_bandwidth_limit_vector,         # 每台服务器最大带宽容量（当前未使用）
    video_vmaf_for_episode,                # 每个视频每个版本的 VMAF 值 [video, version]
    selected_scenario_video_storage,       # 每个视频每个版本的存储大小 [video, version]
    real_video_num_requests,
    full_version_bits,
    server_assignment,
    isOracle=False
):
    
    server_storage_limit_vector = server_storage_limit_vector.copy()
    server_bandwidth_limit_vector = server_bandwidth_limit_vector.copy()
    n_hours,n_video,n_ver=real_video_num_requests.shape
    video_vmaf_for_episode = video_vmaf_for_episode.copy()
    selected_scenario_video_storage = selected_scenario_video_storage.copy()
    server_vmaf_sum = np.zeros(num_server)                 # 每台服务器累积 VMAF
    expected_server_num_request = np.zeros(num_server)     # 期望请求数（可选）
    server_num_request = np.zeros(num_server)              # 每台服务器的请求总数
    refuse_cnt_list = np.zeros(num_server)                 # 拒绝服务计数
    expected_server_vmaf = np.zeros(num_server)            # 期望 VMAF（可选）

    for hour in range(n_hours):
        server_bandwidth_load = np.zeros(num_server)           # 每台服务器的带宽占用
        n_video=num_video_per_day
        sum_hour_bw=0
        
        for v in range(n_video):                             # 遍历所有视频
            s = server_assignment[v]
            if s == -1:
                #print('test')
                continue                                     # 没有服务器跳过
            vmaf_list = video_vmaf_for_episode[v]            # 当前视频所有版本的 VMAF
            selected_vers = full_version_bits[v]             # 当前视频选中的版本
            n_request_vers = real_video_num_requests[hour,v]           # 请求数
            tmp_n_req=fallback_version_popularity(n_request_vers,selected_vers)
            video_bw=np.sum(tmp_n_req*global_bitrates)
            video_qoe=np.sum(tmp_n_req*vmaf_list)
            
            if(video_bw+server_bandwidth_load[s]>server_bandwidth_limit_vector[s]):
                server_bandwidth_load[s]=server_bandwidth_limit_vector[s]
                refuse_cnt_list[s]+=np.sum(tmp_n_req)
            else:
                server_vmaf_sum[s]+=video_qoe
                server_bandwidth_load[s]+=video_bw
        #print('hour',hour,np.sum(real_video_num_requests[hour]))
        #print('server_vmaf_sum',server_vmaf_sum)
        #print('server_num_request',server_num_request)
        #print('expected_server_vmaf',expected_server_vmaf)
        #print('expected_server_num_request',expected_server_num_request)
        #print('refuse_cnt_list',refuse_cnt_list)
        #print('sum_hour_bw',sum_hour_bw)
    server_avg_vmaf = np.sum(server_vmaf_sum) / np.sum(real_video_num_requests + 1e-6)
    expected_server_avg_vmaf = np.sum(expected_server_vmaf) / np.sum(real_video_num_requests + 1e-6)
    refuse_cnt=np.sum(refuse_cnt_list)
    return server_avg_vmaf,expected_server_avg_vmaf,(refuse_cnt/np.sum(real_video_num_requests))