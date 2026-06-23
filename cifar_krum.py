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
accounts = accounts[:20]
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

    cache_dir = "model_cache"
    if os.path.exists(cache_dir):
        print(f"Removing model cache directory: {cache_dir}")
        shutil.rmtree(cache_dir)


# 在程序开始前清理模型
cleanup_previous_models()
attack_cfg = AttackConfig()


# CNN模型定义（适配CIFAR-10: 3通道, 32x32输入）
class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1)       # -> 30x30
        self.conv2 = nn.Conv2d(32, 64, 3, 1)     # -> 28x28
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 14 * 14, 128)  # pool -> 14x14
        self.fc2 = nn.Linear(128, 10)
        self.to(device)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.relu(x)
        x = self.conv2(x)
        x = torch.relu(x)
        x = torch.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = x.view(-1, 64 * 14 * 14)
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


# 数据集加载（CIFAR-10）
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
train_dataset = datasets.CIFAR10(root='E:/python_code/data', train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root='E:/python_code/data', train=False, download=True, transform=transform)


def split_dataset(dataset, num_nodes):
    subset_size = len(dataset) // num_nodes
    return random_split(dataset, [subset_size] * num_nodes, generator=torch.Generator().manual_seed(42))


def split_noniid(dataset, num_nodes, alpha=0.5):
    labels = np.array(dataset.targets)
    num_classes = len(set(labels))

    label_distribution = np.random.dirichlet([alpha] * num_classes, num_nodes)

    subsets = []
    for i in range(num_nodes):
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
train_subsets = split_noniid(train_dataset, num_nodes, alpha=0.5)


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

    def update_model(self, aggregated_grad):
        """更新全局模型并保存"""
        with torch.no_grad():
            for param, grad in zip(self.global_model.parameters(), aggregated_grad):
                grad_tensor = torch.tensor(grad, dtype=param.dtype).to(device)
                param.data -= grad_tensor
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


# 离链聚合器（Krum防御）
class OffchainAggregator:
    def __init__(self):
        self.local_gradients = {}
        self.aggregation_events = {}
        self.lock = threading.Lock()
        self.max_byzantine = 20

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

    def _krum_selection(self, similarity_matrix):
        """Krum算法选择最优节点"""
        try:
            n = similarity_matrix.shape[0]
            distance_matrix = 1.0 - similarity_matrix
            np.fill_diagonal(distance_matrix, 0)
            krum_scores = {}
            f = min(self.max_byzantine, (n - 2) // 2)
            if f >= n / 2:
                print(f"警告: 节点数 {n} 不足以容忍 {f} 个拜占庭节点")
                f = max(0, (n - 2) // 2)

            print(f"Krum算法: 总节点数 {n}, 假设最多有 {f} 个拜占庭节点")
            for i in range(n):
                distances_to_i = distance_matrix[i]
                closest_distances = np.sort(distances_to_i)[:(n - f - 1)]
                krum_score = np.sum(closest_distances)
                krum_scores[i] = krum_score

            print("Krum分数:", krum_scores)

            selected_idx = min(krum_scores, key=krum_scores.get)
            print(f"选中节点索引: {selected_idx}, Krum分数: {krum_scores[selected_idx]}")
            cluster_labels = np.full(n, -1)
            cluster_labels[selected_idx] = 0
            return cluster_labels
        except Exception as e:
            print(f"Krum选择失败: {str(e)}")
            return np.zeros(similarity_matrix.shape[0])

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
            cluster_labels = self._krum_selection(similarity_matrix)
            normal_clients = []
            malicious_clients = []
            for i, client in enumerate(clients):
                if cluster_labels[i] == 0:
                    normal_clients.append(client)
                else:
                    malicious_clients.append(client)

            print(f"检测结果 - 选中节点: {len(normal_clients)}, 未选中节点: {len(malicious_clients)}")
            filtered_grads = {client: current_round_grads[client] for client in normal_clients}

            avg_gradients = []
            num_clients = len(filtered_grads)

            for i in range(len(next(iter(filtered_grads.values())))):
                param_grads = []
                for grad_list in filtered_grads.values():
                    param_grads.append(grad_list[i])

                stacked = torch.stack(param_grads)
                avg_grad = torch.mean(stacked, dim=0)
                avg_gradients.append(avg_grad.numpy())

            global_model_mgr = GlobalModelManager()
            global_model_mgr.update_model(avg_gradients)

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

        self.app = Flask(__name__)
        self.app.add_url_rule('/submit_gradient', 'submit_gradient',
                              self.handle_gradient_submission, methods=['POST'])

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

            buffer = io.BytesIO(gradient_bytes)
            gradient_list = torch.load(buffer)

            with threading.Lock():
                self.local_gradients[(round_num, sender)] = gradient_list
                self.yz += 1

                if self.yz >= num_nodes:
                    current_round_clients = [addr for (r, addr) in self.local_gradients.keys() if r == round_num]

                    for addr in current_round_clients:
                        grad_key = (round_num, addr)
                        self.aggregator.local_gradients[grad_key] = self.local_gradients[grad_key]

                    self.aggregator.trigger_aggregation(round_num)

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
        self.local_model.load_state_dict(
            self.global_model_mgr.global_model.state_dict()
        )
        self.optimizer = optim.Adam(self.local_model.parameters(), lr=0.001)

    def train_local_model(self, data_loader, epochs=1):
        try:
            global_model_mgr = GlobalModelManager()
            self.local_model.load_state_dict(global_model_mgr.global_model.state_dict())
            self.optimizer = optim.Adam(self.local_model.parameters(), lr=0.001)

            # FedAvg: 保存训练前的参数
            initial_params = [p.data.cpu().clone() for p in self.local_model.parameters()]

            self.local_model.train()
            for _ in range(epochs):
                for data, target in data_loader:
                    data, target = data.to(device), target.to(device)
                    target = target.long().view(-1)#target = target.squeeze().long()
                    self.optimizer.zero_grad()
                    output = self.local_model(data)
                    loss = self.criterion(output, target)
                    loss.backward()
                    self.optimizer.step()

            # FedAvg: 参数差 = 训练前 - 训练后（与 param -= delta 配合）
            model_delta = [
                init - p.data.cpu() for init, p in zip(initial_params, self.local_model.parameters())
            ]

            if self.account in attack_cfg.current_attacks:
                attack_type = attack_cfg.current_attacks[self.account]
                print(f"[攻击注入] 节点 {self.account} 执行 {attack_type} 攻击")
                with torch.no_grad():
                    if attack_type == 'norm':
                        total_nodes = len(accounts)
                        byzantine_nodes = total_nodes * attack_cfg.malicious_ratio
                        z_max = 0.5

                        flat_grad = torch.cat([g.view(-1) for g in model_delta])

                        if hasattr(self, 'history_gradients') and self.history_gradients:
                            history_matrix = torch.stack(self.history_gradients)
                            global_mean = history_matrix.mean(dim=0)
                            global_std = history_matrix.std(dim=0)
                        else:
                            global_mean = flat_grad.clone()
                            global_std = torch.ones_like(flat_grad) * 0.1

                        m = total_nodes - byzantine_nodes - 2
                        offset = z_max * global_std * torch.sqrt(torch.tensor(m))
                        malicious_flat_grad = global_mean - offset

                        malicious_gradients = []
                        start_idx = 0
                        for g in model_delta:
                            num_elements = g.numel()
                            segment = malicious_flat_grad[start_idx:start_idx + num_elements].view_as(g)
                            malicious_gradients.append(segment)
                            start_idx += num_elements

                        model_delta = malicious_gradients
            return model_delta
        except Exception as e:
            print(f"Training failed: {str(e)}")
            return None


# 钱包初始化
GANACHE_MNEMONIC = ""   # set your local Ganache mnemonic here (never commit a real one)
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

    for round_idx in range(50):
        print(f"\n=== Starting Round {round_idx + 1} ===")
        malicious_accounts = select_malicious_nodes(accounts, attack_cfg)
        aggregator.aggregation_events[round_idx] = threading.Event()

        threads = []
        for node_id in range(num_nodes):
            t = threading.Thread(target=train_and_upload, args=(node_id, round_idx))
            t.start()
            threads.append(t)

        for t in threads:
            t.join()

        aggregator.aggregation_events[round_idx].wait(timeout=300)

        global_model_mgr = GlobalModelManager()
        accuracy = global_model_mgr.evaluate(test_loader)
        print(f"Round {round_idx + 1} Global Model Accuracy: {accuracy:.2%}")

        del aggregator.aggregation_events[round_idx]
