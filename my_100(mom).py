import base64
import io
import os
import threading
from attack import AttackConfig, select_malicious_nodes
import numpy as np
import openpyxl
import requests
import torch
import torch.nn as nn
import torch.optim as optim
from filelock import FileLock
from sklearn.cluster import SpectralClustering, AgglomerativeClustering, DBSCAN
from scipy import stats
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset
from web3 import Web3
from flask import Flask, request, jsonify
from eth_account import Account
from hdwallet import HDWallet
import shutil

# 初始化Web3
web3 = Web3(Web3.HTTPProvider('http://127.0.0.1:7545'))
accounts = web3.eth.accounts
accounts = accounts[:10]
print("Available accounts:", accounts)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def cleanup_previous_models():
    """删除之前训练的所有模型文件"""
    model_files = ["global_model1.pth"]
    for file in model_files:
        if os.path.exists(file):
            print(f"Removing previous model file: {file}")
            os.remove(file)

def generate_controlled_perturb(grad_tensor, target_similarity):
    """
    生成与原始梯度指定相似度的扰动，保持范数不变
    :param grad_tensor: 原始梯度张量
    :param target_similarity: 目标余弦相似度（0.0~1.0）
    :return: 新梯度张量（相同范数，指定相似度）
    """
    device = grad_tensor.device
    dtype = grad_tensor.dtype

    # 计算原始梯度范数
    original_norm = torch.norm(grad_tensor).item()
    if original_norm < 1e-8:  # 零梯度处理
        return grad_tensor

    # 生成随机正交基
    random_vec = torch.randn_like(grad_tensor)
    orthogonal = random_vec - torch.dot(grad_tensor.flatten(), random_vec.flatten()) / (
            original_norm ** 2) * grad_tensor
    orthogonal = orthogonal / torch.norm(orthogonal)  # 单位化

    # 计算新方向
    theta = torch.acos(torch.tensor(target_similarity))
    new_grad = grad_tensor * torch.cos(theta) + orthogonal * original_norm * torch.sin(theta)

    return new_grad.to(device=device, dtype=dtype)

# 在程序开始前清理模型
#cleanup_previous_models()
attack_cfg = AttackConfig()
# CNN模型定义
class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)
        self.to(device)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.relu(x)
        x = self.conv2(x)
        x = torch.relu(x)
        x = torch.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = x.view(-1, 64 * 12 * 12)
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


# 数据集加载
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
train_dataset = datasets.FashionMNIST(root='', train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(root='', train=False, download=True, transform=transform)

def split_dataset(dataset, num_nodes):
    subset_size = len(dataset) // num_nodes
    return random_split(dataset, [subset_size] * num_nodes, generator=torch.Generator().manual_seed(42))

def split_noniid(dataset, num_nodes, alpha=0.5):
    labels = np.array(dataset.targets)
    num_classes = len(set(labels))

    # 使用Dirichlet分布生成类别分配比例
    label_distribution = np.random.dirichlet([alpha] * num_classes, num_nodes)

    subsets = []
    for i in range(num_nodes):
        # 为当前客户端选择类别比例
        proportions = label_distribution[i]
        indices = []
        for c in range(num_classes):
            class_indices = np.where(labels == c)[0]
            np.random.shuffle(class_indices)
            n_samples = int(proportions[c] * len(class_indices))
            indices.extend(class_indices[:n_samples])
        subsets.append(Subset(dataset, indices))
    return subsets

num_nodes = len(accounts)
train_subsets = split_dataset(train_dataset, num_nodes)
#train_subsets = split_noniid(train_dataset, num_nodes, alpha=0.5)  # alpha越小，异构性越强
# 全局模型管理器
class GlobalModelManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, model_path="global_model1.pth"):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance.model_path = model_path
                cls._instance.global_model = CNNModel()
                cls._instance.global_model.to(device)
                if os.path.exists(model_path):
                    cls._instance.global_model.load_state_dict(torch.load(model_path, map_location=device))
            return cls._instance

    def update_model(self, aggregated_grad,learning_rate=0.1):
        """更新全局模型并保存"""
        with torch.no_grad():
            for param, grad in zip(self.global_model.parameters(), aggregated_grad):
                grad_tensor = torch.tensor(grad, dtype=param.dtype).to(device)
                param.data -=grad_tensor
        torch.save(self.global_model.state_dict(), self.model_path)

    def evaluate(self, test_loader):
        self.global_model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = self.global_model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target.view_as(pred)).sum().item()
        accuracy = correct / len(test_loader.dataset)
        return accuracy


# 离链聚合器
class OffchainAggregator:
    def __init__(self):
        self.local_gradients = {}
        self.aggregation_events = {}
        self.lock = threading.Lock()
        self.similarity_threshold = 0.3
        self.reputation = {}  # 声誉系统：地址 -> 声誉值

    def _get_reputation(self, address):
        """获取节点声誉值，默认50"""
        return self.reputation.get(address, 50)

    def _update_reputation(self, address, is_malicious):
        """更新节点声誉值"""
        r = self._get_reputation(address)
        if is_malicious:
            r = max(0, r - 10 * (r / 100))
        else:
            r = min(100, r + 5 * (1 - r / 100))
        self.reputation[address] = r

    def _calculate_cosine_similarity(self, grad1, grad2):
        """计算两个梯度之间的余弦相似度"""
        flat_grad1 = torch.cat([g.view(-1) for g in grad1])
        flat_grad2 = torch.cat([g.view(-1) for g in grad2])
        cos_sim = torch.nn.functional.cosine_similarity(
            flat_grad1.unsqueeze(0),
            flat_grad2.unsqueeze(0),
            dim=1
        )
        return cos_sim.item()

    def _build_similarity_matrix(self, gradients_dict):
        """构建相似度矩阵"""
        clients = list(gradients_dict.keys())
        n_clients = len(clients)
        similarity_matrix = np.zeros((n_clients, n_clients))
        for i in range(n_clients):
            for j in range(i, n_clients):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                else:
                    sim = self._calculate_cosine_similarity(
                        gradients_dict[clients[i]],
                        gradients_dict[clients[j]]
                    )
                    similarity_matrix[i, j] = sim
                    similarity_matrix[j, i] = sim
        return similarity_matrix, clients

    def _compute_iid_score(self, similarity_matrix):
        """计算相似度矩阵的IID检测指标，返回加权平均值"""
        n = similarity_matrix.shape[0]
        upper_triangle = similarity_matrix[np.triu_indices(n, k=1)]

        # 均匀性指标
        std_dev = np.std(upper_triangle)
        mean_sim = np.mean(upper_triangle)
        cv = std_dev / (mean_sim + 1e-8)
        uniformity_score = 1 / (1 + cv)

        # 方差指标
        node_variances = []
        for i in range(n):
            similarities_i = np.concatenate([similarity_matrix[i, :i], similarity_matrix[i, i + 1:]])
            if len(similarities_i) > 0:
                node_variances.append(np.var(similarities_i))
        if node_variances:
            overall_variance = np.var(node_variances)
            mean_variance = np.mean(node_variances)
            variance_score = 1 / (1 + overall_variance / (mean_variance + 1e-8))
        else:
            variance_score = 0.5

        # 偏斜度指标
        if len(upper_triangle) >= 3:
            skewness = stats.skew(upper_triangle)
            skewness_score = 1 / (1 + abs(skewness))
        else:
            skewness_score = 0.5

        # 正态性指标
        if len(upper_triangle) >= 8:
            try:
                _, p_value = stats.shapiro(upper_triangle)
                normality_score = min(p_value * 2, 1.0)
            except Exception:
                normality_score = 0.5
        else:
            normality_score = 0.5

        iid_avg = 0.4 * uniformity_score + 0.3 * variance_score + 0.2 * skewness_score + 0.1 * normality_score
        print(f"IID检测指标 - 均匀性: {uniformity_score:.4f}, 方差: {variance_score:.4f}, "
              f"偏斜度: {skewness_score:.4f}, 正态性: {normality_score:.4f}, 加权平均值: {iid_avg:.4f}")
        return iid_avg

    def _compute_cluster_mean(self, grads_list):
        """计算一组梯度的逐参数均值，返回numpy列表"""
        avg = []
        for i in range(len(grads_list[0])):
            stacked = torch.stack([g[i] for g in grads_list])
            avg.append(torch.mean(stacked, dim=0).numpy())
        return avg

    def trigger_aggregation(self, round_num):
        """聚合梯度并更新全局模型"""
        with self.lock:
            current_round_grads = {
                addr: grad for (r, addr), grad in self.local_gradients.items()
                if r == round_num
            }

            if not current_round_grads:
                print(f"Round {round_num} has no gradients to aggregate.")
                return

            similarity_matrix, clients = self._build_similarity_matrix(current_round_grads)
            np.set_printoptions(precision=4, suppress=True)
            print(similarity_matrix)

            n = len(clients)
            iid_avg = self._compute_iid_score(similarity_matrix)
            use_spectral = iid_avg < 0.6

            if use_spectral:
                # Path B: Non-IID → 谱聚类，通过特征间隙启发式确定k
                print("IID平均值 < 0.6，使用谱聚类")
                row_sums = similarity_matrix.sum(axis=1)
                normalized_sim_matrix = np.where(
                    row_sums[:, np.newaxis] > 0,
                    similarity_matrix / row_sums[:, np.newaxis],
                    0
                )
                # Eigengap Heuristic
                D_inv_sqrt = np.diag(np.where(row_sums > 0, 1.0 / np.sqrt(row_sums), 0))
                L_sym = np.eye(n) - D_inv_sqrt @ similarity_matrix @ D_inv_sqrt
                eigenvalues = np.sort(np.real(np.linalg.eigvals(L_sym)))
                if n > 5:
                    eigengaps = [eigenvalues[k] - eigenvalues[k - 1] for k in range(3, 6)]
                    optimal_k = np.argmax(eigengaps) + 3
                else:
                    optimal_k = min(3, n - 1)
                print(f"特征间隙启发式确定最优k: {optimal_k}")

                clustering = SpectralClustering(
                    n_clusters=optimal_k,
                    affinity='precomputed',
                    random_state=42
                ).fit(normalized_sim_matrix)
                cluster_labels = clustering.labels_
                print("谱聚类标签:", cluster_labels)
            else:
                # Path A: IID → DBSCAN聚类
                print("IID平均值 >= 0.6，使用DBSCAN聚类")
                distance_matrix = 1 - similarity_matrix
                estimated_m = int(n * attack_cfg.malicious_ratio)
                min_pts = max(2, n - estimated_m - 1)
                clustering = DBSCAN(
                    eps=1 - self.similarity_threshold,
                    min_samples=min_pts,
                    metric='precomputed'
                ).fit(distance_matrix)
                cluster_labels = clustering.labels_
                print("DBSCAN聚类标签:", cluster_labels)

            # 找到最大簇
            unique, counts = np.unique(cluster_labels, return_counts=True)
            largest_cluster_id = unique[np.argmax(counts)]
            print(f"最大集群ID: {largest_cluster_id}, 节点数: {np.max(counts)}")

            if use_spectral:
                # Path B: 谱聚类 → 簇内均值 + 簇间中位数 (MoM)
                all_cluster_ids = sorted(set(cluster_labels))
                cluster_means = []  # 每个簇的平均梯度（numpy列表）
                cluster_client_map = {}  # 簇ID -> 客户端地址列表

                for cid in all_cluster_ids:
                    cluster_clients = [clients[i] for i, label in enumerate(cluster_labels) if label == cid]
                    cluster_client_map[cid] = cluster_clients
                    cluster_grads = [current_round_grads[c] for c in cluster_clients]
                    cluster_mean = self._compute_cluster_mean(cluster_grads)
                    cluster_means.append(cluster_mean)

                # 簇间中位数聚合
                num_params = len(cluster_means[0])
                avg_gradients = []
                for i in range(num_params):
                    stacked = np.stack([cm[i] for cm in cluster_means])
                    median_grad = np.median(stacked, axis=0)
                    avg_gradients.append(median_grad)

                # Path B 声誉更新：基于 ‖g_ℓ,avg − g_global‖ < t2
                global_flat = np.concatenate([g.flatten() for g in avg_gradients])
                cluster_distances = []
                for cm in cluster_means:
                    cm_flat = np.concatenate([g.flatten() for g in cm])
                    cluster_distances.append(np.linalg.norm(cm_flat - global_flat))
                t2 = 0.5 * np.std(cluster_distances) if len(cluster_distances) > 1 else float('inf')
                print(f"Path B 声誉更新: t2={t2:.6f}, 各簇距离={[f'{d:.6f}' for d in cluster_distances]}")

                for idx, cid in enumerate(all_cluster_ids):
                    is_trustworthy = cluster_distances[idx] < t2
                    for client_addr in cluster_client_map[cid]:
                        self._update_reputation(client_addr, not is_trustworthy)

                num_clients = sum(len(v) for v in cluster_client_map.values())
                print(f"谱聚类MoM聚合完成，共{len(all_cluster_ids)}个簇，{num_clients}个客户端")
            else:
                # Path A: DBSCAN → 最大簇内均值聚合
                normal_clients = [clients[i] for i, cid in enumerate(cluster_labels) if cid == largest_cluster_id]
                malicious_clients = [clients[i] for i, cid in enumerate(cluster_labels) if cid != largest_cluster_id]
                print(f"检测结果 - 正常节点: {len(normal_clients)}, 可疑恶意节点: {len(malicious_clients)}")

                filtered_grads = [current_round_grads[c] for c in normal_clients]
                avg_gradients = self._compute_cluster_mean(filtered_grads)

                # Path A 声誉更新：基于是否在最大簇中
                for client_addr in normal_clients:
                    self._update_reputation(client_addr, False)
                for client_addr in malicious_clients:
                    self._update_reputation(client_addr, True)

                num_clients = len(normal_clients)

            # 更新全局模型
            global_model_mgr = GlobalModelManager()
            global_model_mgr.update_model(avg_gradients)

            # 清除当前轮次的梯度
            keys_to_delete = [key for key in self.local_gradients if key[0] == round_num]
            for key in keys_to_delete:
                del self.local_gradients[key]

            print(f"Aggregation complete for round {round_num} with {num_clients} clients")
            self.aggregation_events[round_num].set()


# 模型仓库
class ModelRepository:
    def __init__(self, account, aggregator=None):
        self.web3 = web3
        self.account = account
        self.global_model_mgr = GlobalModelManager()
        self.local_model = CNNModel()
        self.local_model.load_state_dict(self.global_model_mgr.global_model.state_dict())
        self.optimizer = optim.Adam(self.local_model.parameters(), lr=0.001)
        self.criterion = nn.CrossEntropyLoss(reduction='mean')
        self.aggregator = aggregator
        self.local_gradients = {}
        self.yz = 0

        # Flask服务器
        self.app = Flask(__name__)
        self.app.add_url_rule('/submit_gradient', 'submit_gradient',
                              self.handle_gradient_submission, methods=['POST'])

        # 启动服务器线程
        threading.Thread(target=self.run_server, daemon=True).start()

    def run_server(self):
        full_hash = int(self.account, 16)
        port = 5000 + (full_hash % 55000)
        self.app.run(host='0.0.0.0', port=port, use_reloader=False)

    def handle_gradient_submission(self):
        data = request.json
        try:
            round_num = data['round']
            sender = data['sender']
            gradient_bytes = base64.b64decode(data['gradient'])

            # 反序列化梯度
            buffer = io.BytesIO(gradient_bytes)
            gradient_list = torch.load(buffer)

            with threading.Lock():
                self.local_gradients[(round_num, sender)] = gradient_list
                self.yz += 1

                if self.yz >= num_nodes:
                    current_round_clients = [addr for (r, addr) in self.local_gradients.keys() if r == round_num]

                    # 更新聚合器的梯度
                    for addr in current_round_clients:
                        grad_key = (round_num, addr)
                        self.aggregator.local_gradients[grad_key] = self.local_gradients[grad_key]

                    # 触发聚合
                    self.aggregator.trigger_aggregation(round_num)

                    # 重置状态
                    keys_to_clear = [k for k in self.local_gradients if k[0] == round_num]
                    for key in keys_to_clear:
                        del self.local_gradients[key]
                    self.yz = 0

            return jsonify({"status": "success"})
        except Exception as e:
            print(f"Error handling gradient submission: {str(e)}")
            return jsonify({"status": "error", "message": str(e)})

    def upload_gradient(self, gradient, current_round):
        try:
            leader_address = accounts[0]
            full_hash = int(leader_address, 16)
            leader_port = 5000 + (full_hash % 55000)

            # 序列化梯度
            buffer = io.BytesIO()
            torch.save(gradient, buffer)
            gradient_bytes = buffer.getvalue()
            encoded_gradient = base64.b64encode(gradient_bytes).decode('utf-8')

            requests.post(
                f"http://localhost:{leader_port}/submit_gradient",
                json={
                    "round": current_round,
                    "sender": self.account,
                    "gradient": encoded_gradient
                },
                timeout=360
            )
        except Exception as e:
            print(f"Upload failed for {self.account}: {str(e)}")

    def update_local_model(self):
        """从全局模型同步参数到本地模型"""
        self.local_model.load_state_dict(
            self.global_model_mgr.global_model.state_dict()
        )
        # 重置优化器状态（重要！避免累积历史梯度）
        self.optimizer = optim.Adam(self.local_model.parameters(), lr=0.001)

    def train_local_model(self, data_loader,epochs=1):
        try:
            # 获取全局模型
            global_model_mgr = GlobalModelManager()
            self.local_model.load_state_dict(global_model_mgr.global_model.state_dict())

            self.local_model.train()
            gradients = None
            total_batches = 0
            for _ in range(epochs):
                for data, target in data_loader:
                    data, target = data.to(device), target.to(device)
                    target = target.squeeze().long()
                    self.optimizer.zero_grad()
                    output = self.local_model(data)
                    loss = self.criterion(output, target)
                    loss.backward()

                    # 累积梯度
                    current_gradients = [p.grad.cpu().clone() for p in self.local_model.parameters()]
                    if gradients is None:
                        gradients = current_gradients
                    else:
                        gradients = [g + cg for g, cg in zip(gradients, current_gradients)]

                    total_batches += 1
                    self.optimizer.step()

                # 计算平均梯度
            avg_gradients = [g / total_batches for g in gradients]
            if self.account in attack_cfg.current_attacks:
                attack_type = attack_cfg.current_attacks[self.account]
                print(f"[攻击注入] 节点 {self.account} 执行 {attack_type} 攻击")
                with torch.no_grad():
                    if attack_type == 'norm':
                        # 异常梯度攻击：添加大噪声
                        # avg_gradients = [
                        #     g + torch.randn_like(g) * attack_cfg.noise_scale
                        #     for g in avg_gradients
                        # ]
                        total_nodes = len(accounts)  # 总节点数
                        byzantine_nodes = total_nodes*attack_cfg.malicious_ratio  # 拜占庭节点数
                        z_max = 0.5  # ALIE攻击参数

                        # 将梯度展平为向量
                        flat_grad = torch.cat([g.view(-1) for g in avg_gradients])

                        # 使用历史梯度估计全局统计量（如果有）
                        if hasattr(self, 'history_gradients') and self.history_gradients:
                            # 从历史梯度计算均值和标准差
                            history_matrix = torch.stack(self.history_gradients)
                            global_mean = history_matrix.mean(dim=0)
                            global_std = history_matrix.std(dim=0)
                        else:
                            # 如果没有历史数据，使用当前梯度估计
                            global_mean = flat_grad.clone()
                            global_std = torch.ones_like(flat_grad) * 0.1

                        # 计算偏移量 (ALIE核心公式)
                        m = total_nodes - byzantine_nodes - 2  # Krum的最近邻数
                        offset = z_max * global_std * torch.sqrt(torch.tensor(m))

                        # 构造恶意梯度
                        malicious_flat_grad = global_mean - offset

                        # 将恶意梯度恢复为原始结构
                        malicious_gradients = []
                        start_idx = 0
                        for g in avg_gradients:
                            num_elements = g.numel()
                            segment = malicious_flat_grad[start_idx:start_idx + num_elements].view_as(g)
                            malicious_gradients.append(segment)
                            start_idx += num_elements

                        avg_gradients = malicious_gradients
                    elif attack_type == 'similarity':
                        # 相似度攻击：生成与其他恶意节点相似的梯度
                        target_similarity = 0.3
                        avg_gradients = [generate_controlled_perturb(g, target_similarity) for g in avg_gradients]
            return avg_gradients
        except Exception as e:
            print(f"Training failed: {str(e)}")
            return None


# 钱包初始化
GANACHE_MNEMONIC = ""
Account.enable_unaudited_hdwallet_features()
hdwallet = HDWallet(symbol="ETH")
hdwallet.from_mnemonic(mnemonic=GANACHE_MNEMONIC)
test_private_keys = []
for i in range(len(accounts)):
    hdwallet.from_path(f"m/44'/60'/0'/0/{i}")
    private_key = f"0x{hdwallet.private_key()}"
    test_private_keys.append(private_key)
    hdwallet.clean_derivation()


# 训练函数
def train_and_upload(node_id, round_num):
    try:
        account = accounts[node_id]
        repo = repositories[account]
        #repo.update_local_model()
        data_loader = DataLoader(train_subsets[node_id], batch_size=128, shuffle=True)
        gradients = repo.train_local_model(data_loader)

        if gradients is not None:
            repo.upload_gradient(gradients, round_num)
    except Exception as e:
        print(f"Node {node_id} failed: {str(e)}")



# 主程序
if __name__ == "__main__":
    aggregator = OffchainAggregator()
    test_loader = DataLoader(test_dataset, batch_size=256)

    repositories = {}
    for i, acc in enumerate(accounts):
        repositories[acc] = ModelRepository(acc, aggregator)

    for round_idx in range(30):
        print(f"\n=== Starting Round {round_idx + 1} ===")
        malicious_accounts = select_malicious_nodes(accounts, attack_cfg)
        # 初始化聚合事件
        aggregator.aggregation_events[round_idx] = threading.Event()

        # 启动客户端线程
        threads = []
        for node_id in range(num_nodes):
            t = threading.Thread(target=train_and_upload, args=(node_id, round_idx))
            t.start()
            threads.append(t)

        # 等待所有线程完成
        for t in threads:
            t.join()

        # 等待聚合完成
        aggregator.aggregation_events[round_idx].wait(timeout=300)

        # 评估模型
        global_model_mgr = GlobalModelManager()
        accuracy = global_model_mgr.evaluate(test_loader)
        print(f"Round {round_idx + 1} Global Model Accuracy: {accuracy:.2%}")
        #write_to_column_1(round_idx, accuracy)
        # 清理当前轮次的事件
        del aggregator.aggregation_events[round_idx]