#每个参与者产生不同的噪声
import base64
import io
import os
import random
import shutil
import threading
import openpyxl
import requests
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from filelock import FileLock
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset
from web3 import Web3
from flask import Flask, request, jsonify
from eth_account import Account
from hdwallet import HDWallet
from attack import AttackConfig, select_malicious_nodes

# 初始化Web3
web3 = Web3(Web3.HTTPProvider('http://127.0.0.1:7545'))
accounts_all = web3.eth.accounts
print("Available accounts:", accounts_all)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def cleanup_previous_models():
    """删除之前训练的所有模型文件"""
    model_files = ["global_model1.pth"]
    for file in model_files:
        if os.path.exists(file):
            print(f"Removing previous model file: {file}")
            os.remove(file)

# 在程序开始前清理模型
cleanup_previous_models()
attack_cfg = AttackConfig()
# 定义服务器角色
SP_ADDRESS = accounts_all[-1]  # 服务提供商
TP_ADDRESS = accounts_all[-2]  # 第三方
DP_ADDRESSES = accounts_all[:10]  # 数据提供者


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

num_nodes = len(DP_ADDRESSES)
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

    def update_model(self, aggregated_model):
        """更新全局模型并保存"""
        self.global_model.load_state_dict(aggregated_model)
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


# 离链聚合器（实现LSFL的安全聚合）
class LSFLAggregator:
    def __init__(self):
        self.sp_gradients = {}  # SP收集的梯度分片
        self.tp_gradients = {}  # TP收集的梯度分片
        self.aggregation_events = {}
        self.lock = threading.Lock()
        self.money = {}  # 参与者的金钱（公平性机制）
        self.selected_participants = set()  # 被选中的参与者

        # 公平性机制的参数
        self.reward = 10  # ξ: 奖励金额
        self.penalty = 5   # φ: 惩罚金额
        self.round_cost = 3  # σ: 每轮的基础花费

        # 初始化金钱
        for addr in DP_ADDRESSES:
            self.money[addr] = 50  # 初始金钱


    def secure_fairness_guarantee(self):
        """安全公平性保证：更新参与者金钱"""
        with self.lock:
            for addr in self.money:
                # 每轮训练需要支付成本 σ
                self.money[addr] -= self.round_cost

                if addr in self.selected_participants:
                    # 被选中的参与者获得奖励 ξ
                    self.money[addr] += self.reward
                else:
                    # 未被选中的参与者受到惩罚 φ
                    self.money[addr] -= self.penalty

                # 如果金钱小于0，从参与者集合中移除
                if self.money[addr] < 0:
                    if addr in self.selected_participants:
                        self.selected_participants.remove(addr)
                    print(f"Participant {addr} removed due to insufficient funds")
                # 金钱不能为负
                self.money[addr] = max(0, self.money[addr])

            print("Updated participant money status:", self.money)
            return self.selected_participants

# 模型仓库（客户端）
class ModelRepository:
    def __init__(self, account, role, aggregator=None):
        self.web3 = web3
        self.account = account
        self.role = role  # 'sp', 'tp' 或 'dp'
        self.global_model_mgr = GlobalModelManager()
        self.local_model = CNNModel()
        self.local_model.load_state_dict(self.global_model_mgr.global_model.state_dict())
        self.optimizer = optim.Adam(self.local_model.parameters(), lr=0.001)
        self.criterion = nn.CrossEntropyLoss(reduction='mean')
        self.aggregator = aggregator
        self.app = Flask(__name__)
        self.sp_gradients = {}  # SP收集的梯度分片
        self.tp_gradients = {}  # TP收集的梯度分片
        self.z1_storage = {}  # TP存储的z1

        # 不同角色设置不同的路由
        if self.role == 'sp':
            self.app.add_url_rule('/submit_sp_gradient', 'submit_sp_gradient',
                                  self.handle_sp_gradient_submission, methods=['POST'])
            self.app.add_url_rule('/receive_w1', 'receive_w1',
                                  self.handle_receive_w1, methods=['POST'])
        elif self.role == 'tp':
            self.app.add_url_rule('/submit_tp_gradient', 'submit_tp_gradient',
                                  self.handle_tp_gradient_submission, methods=['POST'])
            self.app.add_url_rule('/get_z1', 'get_z1',
                                  self.handle_get_z1, methods=['POST'])
            self.app.add_url_rule('/receive_sp_diff', 'receive_sp_diff',
                                  self.handle_receive_sp_diff, methods=['POST'])

        # 启动服务器线程
        threading.Thread(target=self.run_server, daemon=True).start()

    def run_server(self):
        full_hash = int(self.account, 16)
        port = 5000 + (full_hash % 55000)
        print(f"{self.role.capitalize()} server running on port {port}")
        self.app.run(host='0.0.0.0', port=port, use_reloader=False)

    def handle_sp_gradient_submission(self):
        """SP处理梯度分片提交"""
        data = request.json
        try:
            round_num = data['round']
            sender = data['sender']
            gradient_bytes = base64.b64decode(data['gradient'])

            # 反序列化梯度
            buffer = io.BytesIO(gradient_bytes)
            gradient = torch.load(buffer)

            with threading.Lock():
                self.sp_gradients[(round_num, sender)] = gradient
                print(f"SP received gradient from {sender} for round {round_num}")

                # 检查是否收集到足够的梯度以触发聚合
                sp_count = len([k for k in self.sp_gradients if k[0] == round_num])
                if sp_count >= num_nodes:
                    print(f"All gradients received for round {round_num} by SP")

                    # 计算z2 (SP收到的所有w_i^(2)的和)
                    z2 = None
                    first_grad = True
                    for (r, _), grad in self.sp_gradients.items():
                        if r == round_num:
                            if first_grad:
                                z2 = [g.clone() for g in grad]
                                first_grad = False
                            else:
                                for i in range(len(z2)):
                                    z2[i] += grad[i]
                    # 等待接收来自TP的z1
                    tp_port = 5000 + (int(TP_ADDRESS, 16) % 55000)
                    response = requests.post(
                        f"http://localhost:{tp_port}/get_z1",
                        json={"round": round_num},
                        timeout=360
                    )
                    if response.status_code == 200:
                        z1_bytes = base64.b64decode(response.json()['z1'])
                        buffer = io.BytesIO(z1_bytes)
                        z1 = torch.load(buffer)

                        # 计算平均模型 w_bar = (z1 + z2)/(2N)
                        w_bar = [((z1_g + z2_g) / (2 * num_nodes)) for z1_g, z2_g in zip(z1, z2)]

                        # 发送每个参与者的(1/2)w_i^(2) - w_bar给TP
                        diff_models = {}
                        for (r, sender), grad in self.sp_gradients.items():
                            if r == round_num:
                                diff_model = [(g / 2 - wb) for g, wb in zip(grad, w_bar)]
                                diff_models[sender] = diff_model

                        # 序列化并发送所有差异模型
                        buffer = io.BytesIO()
                        torch.save(diff_models, buffer)
                        diff_bytes = buffer.getvalue()
                        encoded_diff = base64.b64encode(diff_bytes).decode('utf-8')
                        requests.post(
                            f"http://localhost:{tp_port}/receive_sp_diff",
                            json={
                                "round": round_num,
                                "diff": encoded_diff
                            },
                            timeout=360
                        )
            return jsonify({"status": "success"})
        except Exception as e:
            print(f"SP error handling gradient: {str(e)}")
            return jsonify({"status": "error", "message": str(e)})

    def handle_tp_gradient_submission(self):
        """TP处理梯度分片提交"""
        data = request.json
        try:
            round_num = data['round']
            sender = data['sender']
            gradient_bytes = base64.b64decode(data['gradient'])

            # 反序列化梯度
            buffer = io.BytesIO(gradient_bytes)
            gradient = torch.load(buffer)

            with threading.Lock():
                self.tp_gradients[(round_num, sender)] = gradient
                print(f"TP received gradient from {sender} for round {round_num}")

                # 检查是否收集到足够的梯度以触发聚合
                tp_count = len([k for k in self.tp_gradients if k[0] == round_num])
                if tp_count >= num_nodes:
                    print(f"All gradients received for round {round_num} by TP")

                    # 计算z1 (TP收到的所有w_i^(1)的和)
                    z1 = None
                    first_grad = True
                    for (r, _), grad in self.tp_gradients.items():
                        if r == round_num:
                            if first_grad:
                                z1 = [g.clone() for g in grad]
                                first_grad = False
                            else:
                                for i in range(len(z1)):
                                    z1[i] += grad[i]

                    # 将z1存储起来，等待SP请求
                    self.z1_storage[round_num] = z1
                    print(f"z1 is ready for round {round_num}")
            return jsonify({"status": "success"})
        except Exception as e:
            print(f"TP error handling gradient: {str(e)}")
            return jsonify({"status": "error", "message": str(e)})

    def handle_get_z1(self):
        """TP处理SP请求z1的路由"""
        data = request.json
        round_num = data['round']
        try:
            if round_num in self.z1_storage:
                z1 = self.z1_storage[round_num]
                buffer = io.BytesIO()
                torch.save(z1, buffer)
                z1_bytes = buffer.getvalue()
                encoded_z1 = base64.b64encode(z1_bytes).decode('utf-8')
                return jsonify({"status": "success", "z1": encoded_z1})
            else:
                return jsonify({"status": "error", "message": "z1 not ready"})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)})

    def handle_receive_sp_diff(self):
        """TP处理接收来自SP的(1/2)w_i^(2) - w_bar"""
        data = request.json
        try:
            round_num = data['round']
            diff_bytes = base64.b64decode(data['diff'])
            buffer = io.BytesIO(diff_bytes)
            sp_diffs = torch.load(buffer)  # 现在是一个字典，key是参与者地址

            # 计算每个参与者的di
            distances = {}
            for (r, sender), grad in self.tp_gradients.items():
                if r == round_num and sender in sp_diffs:
                    di = [(g/2 + diff) for g, diff in zip(grad, sp_diffs[sender])]

                    # 计算L2距离
                    dist = 0
                    for tensor in di:
                        dist += torch.norm(tensor).item() ** 2
                    distances[sender] = dist ** 0.5  # distances就是论文中的d'

            # 计算中位数
            dist_values = list(distances.values())
            median_dist = np.median(dist_values)

            # 计算每个参与者与中位数的相似度
            similarities = {addr: abs(dist - median_dist) for addr, dist in distances.items()}

            # 选择k个最相似的参与者
            k = max(1, int(len(similarities)*(1-attack_cfg.malicious_ratio)))
            selected = sorted(similarities.items(), key=lambda x: x[1])[:k]
            selected_participants = [addr for addr, _ in selected]
            print(f"Selected participants: {selected_participants}")
            # 更新聚合器的选中参与者
            self.aggregator.selected_participants = set(selected_participants)
            self.aggregator.secure_fairness_guarantee()

            # 计算W(1) = 1/(2k) * sum(w_i^(1))
            W1 = None
            count = 0
            for (r, sender), grad in self.tp_gradients.items():
                if r == round_num and sender in selected_participants:
                    if W1 is None:
                        W1 = [g.clone() for g in grad]
                    else:
                        for i in range(len(W1)):
                            W1[i] += grad[i]
                    count += 1

            if count > 0:
                W1 = [g / (2 * len(selected_participants)) for g in W1]

            # 将W(1)发送给SP
            buffer = io.BytesIO()
            torch.save(W1, buffer)
            w1_bytes = buffer.getvalue()
            encoded_w1 = base64.b64encode(w1_bytes).decode('utf-8')

            sp_port = 5000 + (int(SP_ADDRESS, 16) % 55000)
            requests.post(
                f"http://localhost:{sp_port}/receive_w1",
                json={
                    "round": round_num,
                    "w1": encoded_w1
                },
                timeout=360
            )
            return jsonify({"status": "success"})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)})

    def upload_gradient_sp(self, gradient, current_round):
        """DP上传梯度分片到SP"""
        try:
            buffer = io.BytesIO()
            torch.save(gradient, buffer)
            gradient_bytes = buffer.getvalue()
            encoded_gradient = base64.b64encode(gradient_bytes).decode('utf-8')
            sp_port = 5000 + (int(SP_ADDRESS, 16) % 55000)
            requests.post(
                f"http://localhost:{sp_port}/submit_sp_gradient",
                json={
                    "round": current_round,
                    "sender": self.account,
                    "gradient": encoded_gradient
                },
                timeout=360
            )
        except Exception as e:
            print(f"Upload failed for {self.account}: {str(e)}")

    def upload_gradient_tp(self, gradient, current_round):
        """DP上传梯度分片到TP"""
        try:
            buffer = io.BytesIO()
            torch.save(gradient, buffer)
            gradient_bytes = buffer.getvalue()
            encoded_gradient = base64.b64encode(gradient_bytes).decode('utf-8')
            tp_port = 5000 + (int(TP_ADDRESS, 16) % 55000)
            requests.post(
                f"http://localhost:{tp_port}/submit_tp_gradient",
                json={
                    "round": current_round,
                    "sender": self.account,
                    "gradient": encoded_gradient
                },
                timeout=360
            )
        except Exception as e:
            print(f"Upload failed for {self.account}: {str(e)}")

    def train_local_model(self, data_loader, epochs=1):
        """DP训练本地模型并生成梯度分片"""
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
                    target = target.long().view(-1)  # target = target.squeeze().long()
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
                with torch.no_grad():
                    if attack_type == 'norm':
                        print(f"[攻击注入] 节点 {self.account} 执行 {attack_type} 攻击")
                        total_nodes = len(DP_ADDRESSES)
                        byzantine_nodes = total_nodes*attack_cfg.malicious_ratio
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
                    elif attack_type == 'similarity':
                        print(f"[攻击注入] 节点 {self.account} 执行 {attack_type} 攻击")
                        model_delta = [g * 5.0 for g in model_delta]
            # 添加高斯噪声并分片
            return self.split_model_with_noise(model_delta)
        except Exception as e:
            print(f"Training failed: {str(e)}")
            return None, None

    def split_model_with_noise(self, gradients):
        """添加高斯噪声并分片模型"""
        noise_gradients = []
        for grad in gradients:
            noise = torch.randn_like(grad) * 20
            noise_gradients.append(noise)

        sp_gradients = []
        tp_gradients = []

        for grad, noise_grad in zip(gradients, noise_gradients):
            # w_i^{(1)} = w_i - ζ_i
            sp_gradients.append(grad+noise_grad)
            # w_i^{(2)} = w_i + ζ_i
            tp_gradients.append(grad-noise_grad)

        return sp_gradients, tp_gradients

    def handle_receive_w1(self):
        """SP处理接收来自TP的W(1)并完成最终聚合"""
        data = request.json
        try:
            round_num = data['round']
            w1_bytes = base64.b64decode(data['w1'])
            buffer = io.BytesIO(w1_bytes)
            W1 = torch.load(buffer)

            # 计算W(2) = 1/(2k) * sum(w_i^(2))
            W2 = None
            count = 0
            for (r, sender), grad in self.sp_gradients.items():
                if r == round_num and sender in self.aggregator.selected_participants:
                    if W2 is None:
                        W2 = [g.clone() for g in grad]
                    else:
                        for i in range(len(W2)):
                            W2[i] += grad[i]
                    count += 1

            if count > 0:
                W2 = [g / (2 * len(self.aggregator.selected_participants)) for g in W2]

            # 计算最终的聚合模型 W = W(1) + W(2)
            final_gradients = [w1 + w2 for w1, w2 in zip(W1, W2)]
            with torch.no_grad():
                for param, grad in zip(self.global_model_mgr.global_model.parameters(), final_gradients):
                    grad = grad.to(param.device)
                    param.data -= grad
            model_state = self.global_model_mgr.global_model.state_dict()
            torch.save(model_state, self.global_model_mgr.model_path)

            print(f"Model aggregation complete for round {round_num}")
            self.aggregator.aggregation_events[round_num].set()
            return jsonify({"status": "success"})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)})


# 钱包初始化
GANACHE_MNEMONIC = ""
Account.enable_unaudited_hdwallet_features()
hdwallet = HDWallet(symbol="ETH")
hdwallet.from_mnemonic(mnemonic=GANACHE_MNEMONIC)
test_private_keys = []
for i in range(len(accounts_all)):
    hdwallet.from_path(f"m/44'/60'/0'/0/{i}")
    private_key = f"0x{hdwallet.private_key()}"
    test_private_keys.append(private_key)
    hdwallet.clean_derivation()

# 训练函数
def train_and_upload(node_id, round_num):
    try:
        account = DP_ADDRESSES[node_id]
        repo = repositories[account]

        data_loader = DataLoader(train_subsets[node_id], batch_size=128, shuffle=True)
        sp_grad, tp_grad = repo.train_local_model(data_loader)

        if sp_grad is not None and tp_grad is not None:
            # 将两个分片分别上传到SP和TP
            repo.upload_gradient_tp(tp_grad, round_num)  # 上传到TP
            repo.upload_gradient_sp(sp_grad, round_num)  # 上传到SP

    except Exception as e:
        print(f"Node {node_id} failed: {str(e)}")



# 主程序
if __name__ == "__main__":

    # 创建聚合器
    aggregator = LSFLAggregator()
    test_loader = DataLoader(test_dataset, batch_size=256)

    # 创建SP和TP服务器
    sp_repo = ModelRepository(SP_ADDRESS, 'sp', aggregator)
    tp_repo = ModelRepository(TP_ADDRESS, 'tp', aggregator)

    repositories = {}
    for i, acc in enumerate(DP_ADDRESSES):
        repositories[acc] = ModelRepository(acc, 'dp', aggregator)

    for round_idx in range(50):
        print(f"\n=== Starting Round {round_idx + 1} ===")
        print(f"Participant money: {aggregator.money}")
        malicious_accounts = select_malicious_nodes(DP_ADDRESSES, attack_cfg)
        # 初始化聚合事件
        aggregator.aggregation_events[round_idx] = threading.Event()

        # 启动客户端线程
        threads = []
        for node_id in range(num_nodes):
            account = DP_ADDRESSES[node_id]
            # 只有有足够金钱的节点参与
            if aggregator.money[account] >= 0:
                t = threading.Thread(target=train_and_upload, args=(node_id, round_idx))
                t.start()
                threads.append(t)
            else:
                print(f"Skipping node {node_id} ({account}) due to insufficient money")

        # 等待所有线程完成
        for t in threads:
            t.join()

        # 等待聚合完成
        aggregator.aggregation_events[round_idx].wait(timeout=300)

        # 评估模型
        global_model_mgr = GlobalModelManager()
        accuracy = global_model_mgr.evaluate(test_loader)
        print(f"Round {round_idx + 1} Global Model Accuracy: {accuracy:.2%}")

        # 清理当前轮次的事件
        del aggregator.aggregation_events[round_idx]
