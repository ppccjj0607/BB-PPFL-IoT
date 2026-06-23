import base64
import io
import os
import threading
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


# Initialize web3
web3 = Web3(Web3.HTTPProvider('http://127.0.0.1:7545'))
accounts = web3.eth.accounts
accounts = accounts[:10]
print('Available accounts:', accounts)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


def cleanup_previous_models():
    model_files = ['global_model1.pth']
    for file in model_files:
        if os.path.exists(file):
            print(f'Removing previous model file: {file}')
            os.remove(file)

cleanup_previous_models()

class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 14 * 14, 128)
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


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
train_dataset = datasets.CIFAR10(root='', train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root='', train=False, download=True, transform=transform)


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


class GlobalModelManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, model_path='global_model1.pth'):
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


class OffchainAggregator:
    def __init__(self):
        self.local_gradients = {}
        self.aggregation_events = {}
        self.lock = threading.Lock()

    def trigger_aggregation(self, round_num):
        with self.lock:
            current_round_grads = {
                addr: grad
                for (r, addr), grad in self.local_gradients.items()
                if r == round_num
            }

            if not current_round_grads:
                print(f'Round {round_num} has no gradients to aggregate.')
                return

            avg_gradients = []
            num_clients = len(current_round_grads)

            for i in range(len(next(iter(current_round_grads.values())))):
                param_grads = []
                for grad_list in current_round_grads.values():
                    param_grads.append(grad_list[i])

                stacked = torch.stack(param_grads)
                avg_grad = torch.mean(stacked, dim=0)
                avg_gradients.append(avg_grad.numpy())

            global_model_mgr = GlobalModelManager()
            global_model_mgr.update_model(avg_gradients)

            keys_to_delete = [key for key in self.local_gradients if key[0] == round_num]
            for key in keys_to_delete:
                del self.local_gradients[key]

            print(f'Aggregation complete for round {round_num} with {num_clients} clients')
            self.aggregation_events[round_num].set()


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
        self.app.add_url_rule('/submit_gradient', 'submit_gradient', self.handle_gradient_submission, methods=['POST'])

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

            return jsonify({'status': 'success'})
        except Exception as e:
            print(f'Error handling gradient submission: {str(e)}')
            return jsonify({'status': 'error', 'message': str(e)})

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
                f'http://localhost:{leader_port}/submit_gradient',
                json={
                    'round': current_round,
                    'sender': self.account,
                    'gradient': encoded_gradient,
                },
                timeout=360,
            )
        except Exception as e:
            print(f'Upload failed for {self.account}: {str(e)}')

    def update_local_model(self):
        self.local_model.load_state_dict(self.global_model_mgr.global_model.state_dict())
        self.optimizer = optim.Adam(self.local_model.parameters(), lr=0.001)

    def train_local_model(self, data_loader, epochs=1):
        try:
            global_model_mgr = GlobalModelManager()
            self.local_model.load_state_dict(global_model_mgr.global_model.state_dict())
            self.optimizer = optim.Adam(self.local_model.parameters(), lr=0.001)

            # Save parameters before local training for FedAvg delta calculation.
            initial_params = [p.data.cpu().clone() for p in self.local_model.parameters()]

            self.local_model.train()
            for _ in range(epochs):
                for data, target in data_loader:
                    data, target = data.to(device), target.to(device)
                    # Keep labels as 1D [N] even when batch size is 1.
                    target = target.long().view(-1)
                    self.optimizer.zero_grad()
                    output = self.local_model(data)
                    loss = self.criterion(output, target)
                    loss.backward()
                    self.optimizer.step()

            model_delta = [
                init - p.data.cpu() for init, p in zip(initial_params, self.local_model.parameters())
            ]
            return model_delta
        except Exception as e:
            print(f'Training failed: {str(e)}')
            return None


GANACHE_MNEMONIC = ''
Account.enable_unaudited_hdwallet_features()
hdwallet = HDWallet(symbol='ETH')
hdwallet.from_mnemonic(mnemonic=GANACHE_MNEMONIC)
test_private_keys = []
for i in range(len(accounts)):
    hdwallet.from_path(f"m/44'/60'/0'/0/{i}")
    private_key = f'0x{hdwallet.private_key()}'
    test_private_keys.append(private_key)
    hdwallet.clean_derivation()


def train_and_upload(node_id, round_num):
    try:
        account = accounts[node_id]
        repo = repositories[account]
        data_loader = DataLoader(train_subsets[node_id], batch_size=128, shuffle=True)
        gradients = repo.train_local_model(data_loader)

        if gradients is not None:
            repo.upload_gradient(gradients, round_num)
    except Exception as e:
        print(f'Node {node_id} failed: {str(e)}')




if __name__ == '__main__':
    aggregator = OffchainAggregator()
    test_loader = DataLoader(test_dataset, batch_size=256)

    repositories = {}
    for i, acc in enumerate(accounts):
        repositories[acc] = ModelRepository(acc, aggregator)

    for round_idx in range(50):
        print(f'\n=== Starting Round {round_idx + 1} ===')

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
        print(f'Round {round_idx + 1} Global Model Accuracy: {accuracy:.2%}')
        #write_to_column_1(round_idx, accuracy)
        del aggregator.aggregation_events[round_idx]
