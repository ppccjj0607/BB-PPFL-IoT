# OffchainAggregator类处理聚合，SimilarityProcessor处理相似度计算和选择有效梯度，而ModelRepository代表各个客户端节点。
import base64
import json
import os
import shutil
import struct
import time
import threading
import numpy as np
import openpyxl
import requests
import torch
import torch.nn as nn
import torch.optim as optim
from filelock import FileLock
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split
from web3 import Web3
import hashlib
import tenseal as ts
from flask import Flask, request, jsonify
from attack import (AttackConfig, init_client_profiles, select_malicious_nodes_for_round)
from sklearn.cluster import AgglomerativeClustering, SpectralClustering, DBSCAN
from scipy import stats
from eth_account import Account
from hdwallet import HDWallet

web3 = Web3(Web3.HTTPProvider('http://127.0.0.1:7545'))
accounts_all = web3.eth.accounts
accounts = accounts_all[:10]
print("Available accounts:", accounts)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def cleanup_previous_models():
    """删除之前训练的所有模型文件"""
    model_files = ["global_model.pth"]
    for file in model_files:
        if os.path.exists(file):
            print(f"Removing previous model file: {file}")
            os.remove(file)

# 在程序开始前清理模型
cleanup_previous_models()

attack_cfg = AttackConfig()


def setup_ckks():
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60]
    )
    context.generate_galois_keys()
    context.global_scale = 2 ** 40
    # 序列化密钥
    public_context = context.serialize()  # 公钥上下文（不含私钥）
    secret_context = context.serialize(save_secret_key=True)  # 完整上下文（含私钥）
    return public_context, secret_context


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


class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)  # 输入通道1，输出32
        self.conv2 = nn.Conv2d(32, 64, 3, 1)  # 输入32，输出64
        self.dropout1 = nn.Dropout2d(0.25)  # 空间Dropout
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)  # 64*12*12=9216
        self.fc2 = nn.Linear(128, 10)
        self.to(device)

    def forward(self, x):
        # 输入形状: [batch, 1, 28, 28]
        x = self.conv1(x)  # -> [batch, 32, 26, 26]
        x = torch.relu(x)
        x = self.conv2(x)  # -> [batch, 64, 24, 24]
        x = torch.relu(x)
        x = torch.max_pool2d(x, 2)  # -> [batch, 64, 12, 12]
        x = self.dropout1(x)
        x = x.view(-1, 64 * 12 * 12)  # 展平 -> [batch, 9216]
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


public_context, secret_context = setup_ckks()
model_shapes = [param.shape for param in CNNModel().parameters()]
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
train_dataset = datasets.MNIST(root='', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='', train=False, download=True, transform=transform)


def split_dataset(dataset, num_nodes):
    subset_size = len(dataset) // num_nodes
    return random_split(dataset, [subset_size] * num_nodes, generator=torch.Generator().manual_seed(42))
    # return [Subset(dataset, range(i * subset_size, (i + 1) * subset_size)) for i in range(num_nodes)]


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
#train_subsets = split_dataset(train_dataset, num_nodes)
train_subsets = split_noniid(train_dataset, num_nodes, alpha=0.5)  # alpha越小，异构性越强

# 新增全局模型管理器（单例模式）
class GlobalModelManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, model_path="global_model.pth"):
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


# 新增：相似度处理类，拥有私钥
class SimilarityProcessor:
    def __init__(self, secret_context_serialized):
        self.ctx_private = ts.context_from(secret_context_serialized)
        self.similarity_threshold = 0.3  # 与 OffchainAggregator 中保持一致
        # 最大簇内再次聚类的目标簇数 m（可按需调整/外部注入）
        self.num_subclusters = 3

    # 添加评估节点是否恶意的方法
    def evaluate_node_behavior(self, cluster_labels):
        """
        根据聚类标签评估节点行为，识别潜在恶意节点

        Args:
            cluster_labels: 聚类标签列表

        Returns:
            dict: 节点索引到行为评估的映射 (True=恶意, False=正常)
        """
        node_behavior = {}

        # 找出最大簇和其他簇
        unique_clusters, counts = np.unique(cluster_labels, return_counts=True)
        largest_cluster_id = unique_clusters[np.argmax(counts)]

        # 判断每个节点是否恶意
        for i, label in enumerate(cluster_labels):
            # 如果节点不在最大簇中，可能是异常值
            if label != largest_cluster_id:
                node_behavior[i] = True  # 标记为恶意
            else:
                node_behavior[i] = False

        return node_behavior

    def process_aggregated_gradient(self, encrypted_gradients):
        """
        处理加密的聚合梯度：解密并更新全局模型，同时检测潜在的恶意领导者

        Args:
            encrypted_gradients: 序列化的加密梯度
        Returns:
            list: 解密后的梯度列表（用于哈希计算）
        """
        try:
            if encrypted_gradients is None:
                print("处理聚合梯度时出错: 收到空的聚合密文")
                return None
            # 解密梯度
            decrypted_gradients = self.decrypt_aggregate(encrypted_gradients, model_shapes)

            # 更新全局模型
            global_model_mgr = GlobalModelManager()
            global_model_mgr.update_model(decrypted_gradients)
            return decrypted_gradients

        except Exception as e:
            print(f"处理聚合梯度时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def decrypt_scalar(self, encrypted_scalar_data):
        """解密单个加密标量值"""
        if not encrypted_scalar_data:
            print("警告: 收到空的加密标量数据进行解密。")
            return 0.0  # 或者抛出错误
        enc_vec = ts.lazy_ckks_vector_from(encrypted_scalar_data)
        enc_vec.link_context(self.ctx_private)
        decrypted_value = enc_vec.decrypt()
        if not decrypted_value:
            print("警告: 解密标量后得到空列表。")
            return 0.0  # 或者抛出错误
        return decrypted_value[0]  # 取列表第一个元素，因为输入是标量（单值）

    def aggregate_clusters_mom(self, cluster_sums_serialized, cluster_sizes, model_shapes_local,
                               kept_positions=None):
        """簇间使用 MoM（坐标中位数）聚合

        Args:
            cluster_sums_serialized: List[bytes]，每簇加总梯度的序列化密文
            cluster_sizes: List[int]，每簇的样本数量
            model_shapes_local: 各层参数形状
            kept_positions: List[int]，Server 1 保留并送来的簇在原始 selected_indices
                            (= sorted(_spectral_cluster_clients.keys())) 中的位序。
                            孤立簇已被 Server 1 丢弃，此列表用于把 cluster_distances[k]
                            正确对齐回原簇 id，避免声誉更新错位。None 表示未丢弃任何簇。

        Returns:
            bytes: 加密后的MoM梯度（序列化）
        """
        if not cluster_sums_serialized or not cluster_sizes:
            return None
        mean_vectors = []
        for enc_sum_bytes, n in zip(cluster_sums_serialized, cluster_sizes):
            if n <= 0 or enc_sum_bytes is None:
                continue
            enc = ts.lazy_ckks_vector_from(enc_sum_bytes)
            enc.link_context(self.ctx_private)
            vec = np.array(enc.decrypt(), dtype=np.float64) / float(n)
            mean_vectors.append(vec)
        if not mean_vectors:
            return None
        M = np.vstack(mean_vectors)
        g_mom_flat = np.median(M, axis=0)

        # Path B 声誉更新：基于 ‖g_ℓ,avg − g_global‖ < t2
        if hasattr(self, '_spectral_cluster_clients') and self._spectral_cluster_clients and \
                hasattr(self, 'aggregator') and self.aggregator:
            # 计算每个簇平均梯度与全局梯度的距离
            cluster_distances = [np.linalg.norm(mean_vectors[i] - g_mom_flat) for i in range(len(mean_vectors))]
            # t2 = 0.5 * std({g_ℓ,avg})
            t2 = 0.5 * np.std(cluster_distances) if len(cluster_distances) > 1 else float('inf')
            print(f"Path B 声誉更新: t2={t2:.6f}, 各簇距离={[f'{d:.6f}' for d in cluster_distances]}")

            cluster_ids = sorted(self._spectral_cluster_clients.keys())
            # 对齐:cluster_distances[k] 对应 Server 1 保留的第 k 个簇,其原始簇序为
            # kept_positions[k] → 簇 id = cluster_ids[kept_positions[k]]。
            if kept_positions is None:
                kept_positions = list(range(len(cluster_distances)))
            # (1) 保留簇:基于 t2 距离更新声誉
            for k in range(len(cluster_distances)):
                pos = kept_positions[k] if k < len(kept_positions) else k
                if pos >= len(cluster_ids):
                    continue
                cid = cluster_ids[pos]
                is_trustworthy = cluster_distances[k] < t2
                for client_address in self._spectral_cluster_clients[cid]:
                    try:
                        self.aggregator.repo.update_reputation(client_address, not is_trustworthy)
                    except Exception as e:
                        print(f"更新声誉值失败: {str(e)}")
            # (2) 被 Server 1 丢弃的孤立簇:视为可疑,直接扣声誉(孤立=可疑),
            #     避免恶意节点靠自我孤立同时躲过聚合影响和声誉惩罚。
            kept_set = set(kept_positions)
            n_pen = 0
            for pos, cid in enumerate(cluster_ids):
                if pos in kept_set:
                    continue
                for client_address in self._spectral_cluster_clients[cid]:
                    try:
                        self.aggregator.repo.update_reputation(client_address, True)  # is_malicious=True
                        n_pen += 1
                    except Exception as e:
                        print(f"更新声誉值失败: {str(e)}")
            if n_pen:
                print(f"Path B 声誉更新: 对 {n_pen} 个孤立簇节点扣声誉(孤立=可疑)")
            # 清理临时数据
            self._spectral_cluster_clients = {}

        # 使用公钥上下文将MoM结果重新加密
        enc_mom = ts.ckks_vector(self.aggregator.ctx_public, g_mom_flat)
        return enc_mom.serialize()

    def process_encrypted_similarities(self, encrypted_similarities_map, valid_grad_info):
        """
        解密相似度分数并选择合格的梯度索引，增强防御协同攻击能力

        Args:
            encrypted_similarities_map: 字典，key是梯度在valid_grads中的索引，
                                       value是该梯度与其他所有梯度之间的加密相似度得分列表 (每个得分都是序列化的CKKSVector)
            valid_grad_info: 列表，包含元组 (原始梯度列表中的索引, 客户端地址)

        Returns:
            list: 应该被聚合的原始梯度列表中的索引
        """
        # 验证相似度矩阵哈希
        if not self.verify_similarity_matrix_hash(main_repo.get_current_round(), encrypted_similarities_map):
            print("相似度矩阵哈希验证失败，拒绝处理")
            return []
        selected_original_indices = []
        all_nodes_scores = {}  # 存储所有节点的分数信息，用于聚类分析
        similarity_matrix = np.zeros((len(encrypted_similarities_map), len(encrypted_similarities_map)))
        node_indices = list(encrypted_similarities_map.keys())
        # 解密所有相似度并构建相似度矩阵
        for i, grad_idx in enumerate(node_indices):
            serialized_scores_list = encrypted_similarities_map[grad_idx]
            # original_list_idx, client_address = valid_grad_info[grad_idx]

            plain_scores = []
            if not serialized_scores_list:
                all_nodes_scores[grad_idx] = {"scores": [], "avg_score": 1.0, "info": valid_grad_info[grad_idx]}
                continue

            for j, serialized_score_scalar in enumerate(serialized_scores_list):
                decrypted_score = self.decrypt_scalar(serialized_score_scalar)
                plain_scores.append(decrypted_score)
                # 填充相似度矩阵
                if j < len(node_indices):  # 添加长度检查
                    target_idx = node_indices[j] if j < grad_idx else node_indices[j + 1] if j + 1 < len(
                        node_indices) else node_indices[j]
                    similarity_matrix[i, node_indices.index(target_idx)] = decrypted_score
                    similarity_matrix[node_indices.index(target_idx), i] = decrypted_score

            all_nodes_scores[grad_idx] = {
                "scores": plain_scores,
                "info": valid_grad_info[grad_idx]
            }

        # 使用聚类检测可能的恶意节点群组
        if len(node_indices) > 1:
            # 计算相似度矩阵的完整版本
            for i in range(len(similarity_matrix)):
                similarity_matrix[i, i] = 1.0  # 对角线设为1.0
            np.set_printoptions(precision=4, suppress=True)
            print(similarity_matrix)

            # 计算相似度矩阵的IID检测指标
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

            use_spectral = iid_avg < 0.6

            if use_spectral:
                # 非独立同分布使用谱聚类，通过特征间隙启发式确定k
                print("IID平均值 < 0.6，使用谱聚类")
                row_sums = similarity_matrix.sum(axis=1)
                normalized_sim_matrix = np.where(
                    row_sums[:, np.newaxis] > 0,
                    similarity_matrix / row_sums[:, np.newaxis],
                    0
                )
                # Eigengap Heuristic: 计算归一化拉普拉斯矩阵的特征值确定最优k
                D = np.diag(row_sums)
                D_inv_sqrt = np.diag(np.where(row_sums > 0, 1.0 / np.sqrt(row_sums), 0))
                L_sym = np.eye(n) - D_inv_sqrt @ similarity_matrix @ D_inv_sqrt
                eigenvalues = np.sort(np.real(np.linalg.eigvals(L_sym)))
                # k* = argmax_k (λ_{k+1} - λ_k)，k的搜索范围为[3, 5]
                if n > 5:
                    eigengaps = [eigenvalues[k] - eigenvalues[k - 1] for k in range(3, 6)]
                    optimal_k = np.argmax(eigengaps) + 3  # +3因为搜索从k=3开始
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
                # 独立同分布使用DBSCAN聚类
                print("IID平均值 >= 0.6，使用DBSCAN聚类")
                row_sums = similarity_matrix.sum(axis=1)
                normalized_sim_matrix = np.where(
                    row_sums[:, np.newaxis] > 0,
                    similarity_matrix / row_sums[:, np.newaxis],
                    0
                )
                distance_matrix = 1 - similarity_matrix
                # MinPts = ⌈n - m - 1⌉，m通过恶意比例估计
                estimated_m = int(n * attack_cfg.malicious_ratio)
                min_pts = max(2, n - estimated_m - 1)
                clustering = DBSCAN(
                    eps=1 - self.similarity_threshold,
                    min_samples=min_pts,
                    metric='precomputed'
                ).fit(distance_matrix)
                cluster_labels = clustering.labels_
                print("DBSCAN聚类标签:", cluster_labels)

            if use_spectral:
                # Path B: 声誉更新延迟到aggregate_clusters_mom中，基于‖g_ℓ,avg − g_global‖ < t2
                # 存储簇到客户端地址的映射，供后续声誉更新使用
                self._spectral_cluster_clients = {}
                all_cluster_ids_for_rep = sorted(set(cluster_labels))
                for cid in all_cluster_ids_for_rep:
                    self._spectral_cluster_clients[cid] = [
                        valid_grad_info[node_indices[i]][1]
                        for i, label in enumerate(cluster_labels) if label == cid
                    ]
            else:
                # Path A (DBSCAN): 直接根据是否在最大簇中更新声誉
                behavior_assessment = self.evaluate_node_behavior(cluster_labels)
                if hasattr(self, 'aggregator') and self.aggregator:
                    for i, is_malicious in behavior_assessment.items():
                        client_address = valid_grad_info[node_indices[i]][1]
                        try:
                            self.aggregator.repo.update_reputation(client_address, is_malicious)
                        except Exception as e:
                            print(f"更新声誉值失败: {str(e)}")

            # 找到最大集群
            unique, counts = np.unique(cluster_labels, return_counts=True)
            largest_cluster_id = unique[np.argmax(counts)]
            print(f"最大集群ID: {largest_cluster_id}, 节点数: {np.max(counts)}")

            # 最大簇中的 prepared 索引列表
            indices_in_largest = [i for i, cid in enumerate(cluster_labels) if cid == largest_cluster_id]

            # 若最大簇规模为 0（极端异常），直接返回空
            if len(indices_in_largest) == 0:
                return []

            if use_spectral:
                # 谱聚类：返回嵌套列表，每个子列表是一个簇，用于簇内均值 + 簇间中位数聚合
                all_cluster_ids = sorted(set(cluster_labels))
                selected_original_indices = []
                for cid in all_cluster_ids:
                    cluster_indices = [
                        valid_grad_info[node_indices[i]][0]
                        for i, label in enumerate(cluster_labels) if label == cid
                    ]
                    selected_original_indices.append(cluster_indices)
                print("谱聚类最终选择索引(嵌套):", selected_original_indices)
            else:
                # DBSCAN：返回扁平列表，最大簇内所有节点直接均值聚合
                selected_original_indices = [
                    valid_grad_info[node_indices[prepared_idx]][0]
                    for prepared_idx in indices_in_largest
                ]
                print("DBSCAN最终选择索引(扁平):", selected_original_indices)
        return selected_original_indices

    def decrypt_aggregate(self, encrypted_data, model_shapes_local):  # 传递 model_shapes
        """解密并返回Python原生类型（list）的梯度数据"""
        if encrypted_data is None:
            raise ValueError("decrypt_aggregate 收到 None")
        encrypted = ts.lazy_ckks_vector_from(encrypted_data)
        encrypted.link_context(self.ctx_private)

        decrypted_np = np.array(encrypted.decrypt())
        decrypted_list = decrypted_np.tolist()

        current_idx = 0
        gradients = []
        for shape in model_shapes_local:
            size = np.prod(shape)
            layer_flat = decrypted_list[current_idx:current_idx + size]
            layer_grad = np.array(layer_flat).reshape(shape).tolist()
            gradients.append(layer_grad)
            current_idx += size
        return gradients

    def calculate_similarity_matrix_hash(self, similarity_matrix):
        """计算相似度矩阵的哈希值"""
        try:
            # 将加密的相似度分数转换为字节串
            matrix_bytes = b''
            for node_scores in similarity_matrix.values():
                for score in node_scores:
                    if isinstance(score, bytes):
                        matrix_bytes += score
                    elif isinstance(score, str):
                        matrix_bytes += score.encode()
                    else:
                        # 如果是 CKKSVector，先序列化
                        if hasattr(score, 'serialize'):
                            matrix_bytes += score.serialize()
                        else:
                            matrix_bytes += str(score).encode()
            return hashlib.sha256(matrix_bytes).hexdigest()
        except Exception as e:
            print(f"计算相似度矩阵哈希时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def verify_similarity_matrix_hash(self, round_num, similarity_matrix):
        """验证相似度矩阵哈希是否与区块链上的一致"""
        try:
            # 计算接收到的矩阵的哈希
            received_hash = self.calculate_similarity_matrix_hash(similarity_matrix)
            if received_hash is None:
                return False

            # 从区块链获取存储的哈希
            stored_hash_bytes = main_repo.contract.functions.getSimilarityMatrixHash(round_num).call()
            stored_hash = stored_hash_bytes.hex()

            if stored_hash == received_hash:
                print(f"轮次 {round_num + 1} 相似度矩阵哈希验证成功")
                return True
            else:
                print(f"轮次 {round_num + 1} 相似度矩阵哈希验证失败")
                print(f"存储的哈希: {stored_hash}")
                print(f"接收到的哈希: {received_hash}")
                return False
        except Exception as e:
            print(f"验证相似度矩阵哈希失败: {str(e)}")
            return False


class OffchainAggregator:
    def __init__(self, contract_repo):
        self.repo = contract_repo
        self.local_gradients = {}
        self.last_processed_block = web3.eth.block_number
        # OffchainAggregator 只拥有公钥上下文
        self.ctx_public = ts.context_from(public_context)
        # 创建 SimilarityProcessor 实例，传递序列化的私钥上下文
        self.similarity_processor = SimilarityProcessor(secret_context)
        # 让SimilarityProcessor能够访问聚合器
        self.similarity_processor.aggregator = self
        self.aggregated_encrypted = None
        self.aggregation_events = {}
        # 固定最后1个账户为委员会成员
        self.fixed_committee = accounts_all[-1]
        print(f"固定委员会成员: {self.fixed_committee}")
        # 按轮次存储selected_indices
        self.round_selected_indices = {}
        # 添加锁来保护round_selected_indices的访问
        self._indices_lock = threading.Lock()

    def calculate_similarity_matrix_hash(self, similarity_matrix):
        """计算相似度矩阵的哈希值"""
        try:
            # 将加密的相似度分数转换为字节串
            matrix_bytes = b''
            for node_scores in similarity_matrix.values():
                for score in node_scores:
                    if isinstance(score, bytes):
                        matrix_bytes += score
                    elif isinstance(score, str):
                        matrix_bytes += score.encode()
                    else:
                        # 如果是 CKKSVector，先序列化
                        if hasattr(score, 'serialize'):
                            matrix_bytes += score.serialize()
                        else:
                            matrix_bytes += str(score).encode()
            return hashlib.sha256(matrix_bytes).hexdigest()
        except Exception as e:
            print(f"计算相似度矩阵哈希时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def upload_similarity_matrix_hash(self, round_num, matrix_hash):
        """上传相似度矩阵哈希到区块链"""
        try:
            hash_bytes = bytes.fromhex(matrix_hash)
            txn = {
                'from': self.repo.account,
                'gas': self.repo.contract.functions.uploadSimilarityMatrixHash(
                    hash_bytes,
                    round_num
                ).estimate_gas() + 10000
            }
            self.repo.contract.functions.uploadSimilarityMatrixHash(
                hash_bytes,
                round_num
            ).transact(txn)
            # 存储哈希值以供后续验证
            print(f"轮次 {round_num + 1} 相似度矩阵哈希已上传: {matrix_hash}")
        except Exception as e:
            print(f"上传相似度矩阵哈希失败: {str(e)}")

    def _encrypted_normalize_public(self, encrypted_grad_vector):
        """
        在公钥环境下对加密梯度进行归一化。
        范数平方的解密将通过 self.similarity_processor 进行。
        """
        try:
            # 确保 encrypted_grad_vector 已链接公钥上下文
            if hasattr(encrypted_grad_vector, 'link_context'):  # TenSEAL >0.3.0 可能不需要
                encrypted_grad_vector.link_context(self.ctx_public)

            # 计算加密的范数平方 (结果是一个加密的标量)
            norm_sq_encrypted = encrypted_grad_vector.dot(encrypted_grad_vector)

            # 序列化加密的范数平方，然后请求 SimilarityProcessor 解密
            norm_sq_encrypted_serialized = norm_sq_encrypted.serialize()
            norm_sq_decrypted = self.similarity_processor.decrypt_scalar(norm_sq_encrypted_serialized)

            if norm_sq_decrypted < 1e-8:  # 防止除零
                # print(f"警告: 梯度范数平方过小 ({norm_sq_decrypted:.2e})，返回原始加密梯度。")
                return encrypted_grad_vector  # 返回原始未归一化的加密梯度

            inv_norm = 1.0 / np.sqrt(norm_sq_decrypted)

            # 使用公钥上下文进行数乘
            # 注意: TenSEAL中与明文标量的乘法通常是支持的
            normalized_encrypted_grad = encrypted_grad_vector * inv_norm

            return normalized_encrypted_grad

        except Exception as e:
            print(f"公钥加密归一化失败: {str(e)}")
            # 根据错误处理策略，可能需要返回原始梯度或抛出异常
            return encrypted_grad_vector  # 或 raise

    def get_aggregated_encrypted_grad(self, round_num):
        """获取聚合的加密梯度"""
        try:
            # 1. 准备梯度：反序列化（梯度已经在之前归一化过）
            prepared_grads = []
            valid_grad_info_for_processor = []

            # 一次性过滤当前轮次的梯度
            current_round_grads = {
                addr: grad for (r, addr), grad in self.local_gradients.items()
                if r == round_num
            }
            if not current_round_grads:
                print(f"轮次 {round_num + 1}: 没有有效梯度。")
                self.cleanup_round_data(round_num)
                return

            # 批量处理梯度准备
            for client_addr, grad_data in current_round_grads.items():
                try:
                    enc_grad_vector = ts.lazy_ckks_vector_from(grad_data)
                    enc_grad_vector.link_context(self.ctx_public)

                    prepared_grads.append({
                        "normalized": enc_grad_vector,  # 已经是归一化后的梯度
                        "original_serialized": grad_data,
                        "address": client_addr,
                    })
                    valid_grad_info_for_processor.append((len(prepared_grads) - 1, client_addr))
                except Exception as e:
                    print(f"处理梯度 {client_addr} 时出错: {str(e)}")
                    continue

            if not prepared_grads:
                print(f"轮次 {round_num + 1}: 梯度准备失败。")
                self.cleanup_round_data(round_num)
                return

            # 如果只有一个梯度，直接返回
            if len(prepared_grads) == 1:
                print(f"轮次 {round_num + 1}: 只有一个梯度，直接返回。")
                return prepared_grads[0]["original_serialized"]

            # 计算相似度矩阵
            encrypted_similarities_to_process = {}  # 代表相似度矩阵
            for i, grad_i in enumerate(prepared_grads):
                scores = []
                normalized_i = grad_i["normalized"]

                for j, grad_j in enumerate(prepared_grads):
                    if i == j:
                        continue
                    try:
                        sim = normalized_i.dot(grad_j["normalized"])

                        scores.append(sim.serialize())
                    except Exception as e:
                        # 出错时使用零相似度（避免标量乘导致scale变化）
                        zero_sim = normalized_i - normalized_i
                        scores.append(zero_sim.serialize())

                encrypted_similarities_to_process[i] = scores

            # 计算并上传相似度矩阵哈希到区块链
            matrix_hash = self.calculate_similarity_matrix_hash(encrypted_similarities_to_process)
            self.upload_similarity_matrix_hash(round_num, matrix_hash)

            # 使用锁来保护对round_selected_indices的访问
            with self._indices_lock:
                if round_num not in self.round_selected_indices:
                    selected_indices = self.similarity_processor.process_encrypted_similarities(
                        encrypted_similarities_to_process,
                        valid_grad_info_for_processor
                    )
                    print(f"轮次 {round_num + 1} selected_indices: {selected_indices}")
                    # 存储本轮的selected_indices
                    self.round_selected_indices[round_num] = selected_indices
                else:
                    selected_indices = self.round_selected_indices[round_num]
                # 聚合选中的梯度
            if selected_indices:
                # 支持列表或列表的列表两种结构
                is_nested = isinstance(selected_indices[0], list)
                if not is_nested:
                    # 旧行为：将所有选中样本做简单均值
                    selected_grads = []
                    for idx in selected_indices:
                        grad_data = prepared_grads[idx]["original_serialized"]
                        grad_vec = ts.lazy_ckks_vector_from(grad_data)
                        grad_vec.link_context(self.ctx_public)
                        selected_grads.append(grad_vec)

                    result = selected_grads[0].copy()
                    for grad in selected_grads[1:]:
                        result += grad
                    result = result * (1.0 / len(selected_grads))
                    self.aggregated_encrypted = result.serialize()
                else:
                    # 新行为：簇内求均值，簇间做 MoM（坐标中位数），由私钥侧完成明文聚合后再加密返回
                    cluster_sums_serialized = []
                    cluster_sizes = []
                    kept_positions = []      # selected_indices 中被保留(送往 Server 2)的簇位序
                    dropped = 0
                    for pos, cluster in enumerate(selected_indices):
                        # Server 1 直接丢弃空簇与孤立簇(单节点),不发给 Server 2 参与 MoM 中位数。
                        # 单节点簇在 MoM 里会以"满幅一票 + 无 1/n 衰减"放大单点(尤其恶意)影响,
                        # 破坏"多数簇诚实"的鲁棒前提,故在加密求和前就剔除。
                        if not cluster or len(cluster) < 2:
                            if cluster:
                                dropped += 1
                            continue
                        sum_vec = None
                        for idx in cluster:
                            grad_data = prepared_grads[idx]["original_serialized"]
                            v = ts.lazy_ckks_vector_from(grad_data)
                            v.link_context(self.ctx_public)
                            sum_vec = v.copy() if sum_vec is None else (sum_vec + v)
                        cluster_sums_serialized.append(sum_vec.serialize())
                        cluster_sizes.append(len(cluster))
                        kept_positions.append(pos)
                    if dropped:
                        print(f"[Server1] 丢弃 {dropped} 个孤立簇(size<2),不发往 Server 2;"
                              f"保留 {len(cluster_sums_serialized)} 个簇做 MoM 中位数")
                    if not cluster_sums_serialized:
                        print("[Server1] 所有簇均为孤立簇,本轮无可聚合簇,跳过聚合。")
                        return None

                    mom_serialized = self.similarity_processor.aggregate_clusters_mom(
                        cluster_sums_serialized, cluster_sizes, model_shapes,
                        kept_positions=kept_positions
                    )
                    if mom_serialized is None:
                        return None
                    self.aggregated_encrypted = mom_serialized

                # 清理本轮的selected_indices
                with self._indices_lock:
                    if round_num in self.round_selected_indices:
                        del self.round_selected_indices[round_num]

                return self.aggregated_encrypted
            return None

        except Exception as e:
            print(f"聚合梯度时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            self.cleanup_round_data(round_num)
            return None

    def trigger_aggregation(self, round_num):
        """执行聚合操作"""
        try:
            aggregated_encrypted = self.get_aggregated_encrypted_grad(round_num)
            if aggregated_encrypted is None:
                print(f"轮次 {round_num + 1} 聚合为空，跳过提交。")
                if round_num not in self.aggregation_events:
                    self.aggregation_events[round_num] = threading.Event()
                self.aggregation_events[round_num].set()
                return
            # 将聚合后的加密梯度发送给SimilarityProcessor处理
            decrypted_aggregated_grad = self.similarity_processor.process_aggregated_gradient(
                aggregated_encrypted, )
            if decrypted_aggregated_grad is None:
                print(f"轮次 {round_num + 1} 解密聚合失败，跳过提交。")
                if round_num not in self.aggregation_events:
                    self.aggregation_events[round_num] = threading.Event()
                self.aggregation_events[round_num].set()
                return
            aggregated_hash = self.calculate_hash(decrypted_aggregated_grad)
            self.submit_aggregation(round_num, self.aggregated_encrypted, aggregated_hash)

            self.cleanup_round_data(round_num)
            print(f"轮次 {round_num + 1} 的聚合完成。")

            if round_num not in self.aggregation_events:
                self.aggregation_events[round_num] = threading.Event()
            self.aggregation_events[round_num].set()

        except Exception as e:
            print(f"轮次 {round_num + 1} 聚合失败: {str(e)}")
            import traceback
            traceback.print_exc()
            self.cleanup_round_data(round_num)
            if round_num not in self.aggregation_events:
                self.aggregation_events[round_num] = threading.Event()
            self.aggregation_events[round_num].set()

    def cleanup_round_data(self, round_num):
        """清理指定轮次的数据"""
        keys_to_delete = [key for key in self.local_gradients if key[0] == round_num]
        for key in keys_to_delete:
            del self.local_gradients[key]

    def start(self):
        """事件监听主循环"""
        while True:
            try:
                latest_block = web3.eth.block_number
                if self.last_processed_block < latest_block:
                    events = self.repo.contract.events.GradientsReady.get_logs(
                        from_block=self.last_processed_block + 1,
                        to_block=latest_block
                    )
                    self.last_processed_block = latest_block
                time.sleep(5)
            except Exception as e:
                print(f"Aggregator error: {str(e)}")

    def submit_aggregation(self, round, aggregated_encrypted, aggregated_hash):
        try:
            encrypted_b64 = base64.b64encode(aggregated_encrypted).decode('utf-8')
            upload_aggregation_data = {
                "aggregated_hash": aggregated_hash,
                "round": round,
                "aggregated_encrypted": encrypted_b64,
                "timestamp": int(time.time())
            }
            serialized = json.dumps(upload_aggregation_data, sort_keys=True).encode('utf-8')
            data_hash = hashlib.sha256(serialized).hexdigest()
            hash_bytes = bytes.fromhex(data_hash)
            txn = {
                'from': self.repo.account,
                'gas': self.repo.contract.functions.submitAggregation(hash_bytes).estimate_gas() + 10000
            }
            self.repo.contract.functions.submitAggregation(hash_bytes).transact(txn)
        except Exception as e:
            print(f"Submission failed: {str(e)}")

    @staticmethod
    def calculate_hash(data):
        """直接对梯度数据的二进制格式计算哈希"""

        def to_bytes(obj):
            """递归将数据转换为字节流"""
            if isinstance(obj, list):
                return b"".join([to_bytes(item) for item in obj])
            elif isinstance(obj, float):
                # 将 float 转换为字节（使用双精度 64 位）
                return struct.pack("!d", obj)
            else:
                raise TypeError("Unsupported type for hashing")

        # 生成二进制流
        data_bytes = to_bytes(data)
        return hashlib.sha256(data_bytes).hexdigest()


# 客户端逻辑
class ModelRepository:
    def __init__(self, contract_address, account=None, private_key_hex=None, aggregator=None):
        self.web3 = web3
        self.account = account or self.web3.eth.accounts[0]
        self.private_key = private_key_hex
        abi = self._load_contract_abi(contract_address)
        self.contract = self.web3.eth.contract(
            address=contract_address,
            abi=abi
        )
        self.global_model_mgr = GlobalModelManager()
        self.local_model = CNNModel()
        self.local_model.load_state_dict(self.global_model_mgr.global_model.state_dict())
        self.optimizer = optim.Adam(self.local_model.parameters(), lr=0.001)
        self.criterion = nn.CrossEntropyLoss(reduction='mean')
        self.ctx_public = ts.context_from(public_context)
        # 添加通信服务
        self.app = Flask(__name__)
        self.app.add_url_rule('/submit_gradient', 'submit_gradient', self.handle_gradient_submission, methods=['POST'])
        threading.Thread(target=self.run_server, daemon=True).start()
        self.local_gradients = {}
        self.aggregator = aggregator
        self.yz = 0
        self.reputation_cache = {}

    def run_server(self):
        # 使用整个账户地址生成哈希值，而不仅仅是最后4位
        full_hash = int(self.account, 16)  # 将整个地址转为整数
        port = 5000 + (full_hash % 55000)  # 范围 5000-59999
        self.app.run(host='0.0.0.0', port=port, use_reloader=False)

    def handle_gradient_submission(self):
        data = request.json
        try:
            round = data['round']
            sender = data['sender']
            encrypted_grad = base64.b64decode(data['gradient'])

            # 1. 检查发送者是否在合法节点列表中
            valid_nodes = accounts_all[:num_nodes]  # 假设accounts是预定义的合法节点列表
            if sender not in valid_nodes:
                print(f"非法节点尝试提交: {sender}")
                self.yz += 1
                return jsonify({"status": "invalid_sender"})

            # 2. 检查链上哈希是否存在
            chain_hash = self.contract.functions.gradientData(round, sender).call()
            if chain_hash == b'\x00' * 32:  # 假设bytes32(0)表示未提交
                print(f"节点 {sender} 未在链上提交哈希")
                self.yz += 1
                return jsonify({"status": "hash_not_found"})

            # 3. 验证哈希一致性
            gradient_hash = hashlib.sha256(encrypted_grad).hexdigest()
            computed_hash = bytes.fromhex(gradient_hash)
            if computed_hash != chain_hash:
                print(f"哈希不匹配 from {sender}")
                self.yz += 1
                return jsonify({"status": "hash_mismatch"})

            # 存储有效梯度
            self.local_gradients[(round, sender)] = encrypted_grad
            # 增加处理过的梯度计数
            self.yz += 1
            # 使用yz计数变量触发聚合
            if self.yz == num_nodes:
                # 先对所有梯度进行归一化处理
                current_round_clients = [addr for (r, addr) in self.local_gradients.keys() if r == round]
                normalized_gradients = {}

                for addr in current_round_clients:
                    grad_data = self.local_gradients[(round, addr)]
                    # 反序列化梯度
                    grad_vec = ts.lazy_ckks_vector_from(grad_data)
                    grad_vec.link_context(self.aggregator.ctx_public)
                    # 归一化处理
                    normalized_grad = self.aggregator._encrypted_normalize_public(grad_vec)
                    # 序列化归一化后的梯度
                    normalized_gradients[(round, addr)] = normalized_grad.serialize()

                # 将归一化后的梯度传递给聚合器
                self.aggregator.local_gradients.update(normalized_gradients)
                self.aggregator.trigger_aggregation(round)
                # 重置计数器，准备下一轮
                self.yz = 0

            return jsonify({"status": "success"})

        except Exception as e:
            print(f"处理梯度提交错误: {str(e)}")
            return jsonify({"status": "error"})

    def upload_gradient(self, gradient, current_round):
        """上传梯度哈希"""
        try:
            timestamp = int(time.time())
            gradient_hash = hashlib.sha256(gradient).hexdigest()
            gradient_hash = bytes.fromhex(gradient_hash)

            # 估算Gas并发送交易
            txn = {
                'from': self.account,
                'gas': self.contract.functions.uploadGradientHash(
                    gradient_hash,
                    timestamp,
                    current_round,
                ).estimate_gas({'from': self.account}) + 10000
            }
            self.contract.functions.uploadGradientHash(
                gradient_hash,
                timestamp,
                current_round,
            ).transact(txn)

            # 获取领导者地址
            leader_address = committee_members

            leader_port = 5000 + (int(leader_address, 16) % 55000)
            requests.post(
                f"http://localhost:{leader_port}/submit_gradient",
                json={
                    "round": current_round,
                    "sender": self.account,
                    "gradient": base64.b64encode(gradient).decode(),
                },
                timeout=1200
            )

        except Exception as e:
            print(f"Upload failed for {self.account}: {str(e)}")

    def train_local_model(self, data_loader, epochs=1):
        """训练本地模型"""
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

                        # # 保存当前梯度到历史（用于下一轮攻击）
                        # if not hasattr(self, 'history_gradients'):
                        #     self.history_gradients = []
                        # self.history_gradients.append(flat_grad.detach().clone())
                        # if len(self.history_gradients) > 5:  # 保留最近5轮历史
                        #     self.history_gradients.pop(0)
                    elif attack_type == 'similarity':
                        # 相似度攻击：生成与其他恶意节点相似的梯度
                        target_similarity = 0.3
                        avg_gradients = [generate_controlled_perturb(g, target_similarity) for g in avg_gradients]

            return self._encrypt_gradients(avg_gradients)
        except Exception as e:
            print(f"Training failed: {str(e)}")
            return None

    def _encrypt_gradients(self, gradients):
        """加密并序列化梯度"""
        with torch.no_grad():
            grads_cpu = [g.cpu().numpy() for g in gradients]
            grad_vector = np.concatenate([g.flatten() for g in grads_cpu])
            encrypted = ts.ckks_vector(self.ctx_public, grad_vector)
            return encrypted.serialize()

    def get_current_round(self):
        """获取链上当前轮次"""
        return self.contract.functions.currentRound().call()

    def _load_contract_abi(self, contract_address):
        abi_path = ''
        if not os.path.exists(abi_path):
            raise FileNotFoundError(f"ABI file not found at {abi_path}")
        return json.load(open(abi_path))

    # 添加声誉系统相关方法
    def get_reputation(self, address):
        """获取节点的声誉值，如果不存在则返回默认值50"""
        if address in self.reputation_cache:
            return self.reputation_cache[address]

        try:
            reputation = self.contract.functions.getReputation(address).call()
            self.reputation_cache[address] = reputation
            return reputation
        except Exception as e:
            print(f"获取声誉值失败: {str(e)}")
            return 50  # 默认初始声誉值

    def update_reputation(self, address, is_malicious):
        """更新节点的声誉值

        Args:
            address: 节点地址
            is_malicious: 布尔值，True表示恶意行为，False表示良好行为
        """
        try:
            # 调用合约方法更新声誉
            if is_malicious:
                tx_hash = self.contract.functions.decreaseReputation(address).transact({
                    'from': self.account,
                    'gas': 200000
                })
                self.reputation_cache[address] = max(0, self.get_reputation(address) - 20 * (
                            self.get_reputation(address) / 100))
                print(f"降低节点 {address} 的声誉值，交易哈希: {tx_hash.hex()}")
            else:
                tx_hash = self.contract.functions.increaseReputation(address).transact({
                    'from': self.account,
                    'gas': 200000
                })
                self.reputation_cache[address] = min(100, self.get_reputation(address) + 20 * (
                            1 - self.get_reputation(address) / 100))
                print(f"提高节点 {address} 的声誉值，交易哈希: {tx_hash.hex()}")
            return True
        except Exception as e:
            print(f"更新声誉值失败: {str(e)}")
            return False


GANACHE_MNEMONIC = ""
Account.enable_unaudited_hdwallet_features()
hdwallet = HDWallet(symbol="ETH")
hdwallet.from_mnemonic(mnemonic=GANACHE_MNEMONIC)
# 获取私钥列表
test_private_keys = []
for i in range(len(accounts_all)):
    hdwallet.from_path(f"m/44'/60'/0'/0/{i}")
    private_key = f"0x{hdwallet.private_key()}"
    test_private_keys.append(private_key)
    hdwallet.clean_derivation()

contract_address = ""


def train_and_upload(node_id):
    """线程安全训练函数"""
    try:
        account = accounts[node_id]
        repo = repositories[account]
        current_round = repo.get_current_round()

        data_loader = DataLoader(train_subsets[node_id], batch_size=128, shuffle=True)
        gradients = repo.train_local_model(data_loader)  # gradients是（可能经过攻击）的加密梯度

        if gradients is not None:
            repo.upload_gradient(gradients, current_round)

    except Exception as e:
        print(f"Node {node_id} failed: {str(e)}")




if __name__ == "__main__":
    aggregator = OffchainAggregator(None)
    main_repo = ModelRepository(contract_address, aggregator=aggregator)
    aggregator.repo = main_repo

    # 启动聚合线程
    aggregator_thread = threading.Thread(target=aggregator.start, daemon=True)
    aggregator_thread.start()

    # 先启动委员会成员的服务器
    committee_threads = []
    committee_members = accounts_all[-1]  # 最后1个账户作为委员会成员
    print("\n=== Starting Committee Member Servers ===")
    member_idx = accounts_all.index(committee_members)
    repo = ModelRepository(contract_address, committee_members, test_private_keys[member_idx], aggregator)
    # 启动委员会成员的服务器
    committee_thread = threading.Thread(target=repo.run_server)
    committee_thread.daemon = True  # 设置为守护线程
    committee_thread.start()
    committee_threads.append(committee_thread)
    print(f"Started committee member {committee_members} server")

    # 等待一下确保服务器启动
    time.sleep(2)
    print("Committee member servers are ready")

    repositories = {}
    for i, acc in enumerate(accounts):
        repositories[acc] = ModelRepository(contract_address, acc, test_private_keys[i], aggregator)

    test_loader = DataLoader(test_dataset, batch_size=256)

    # 训练循环
    # === TRUSTFL V2 PATCH APPLIED ===
    # Read attack configuration from environment variables.
    # This lets run_experiments.py control attack pattern
    # without modifying the script itself.
    import os as _os
    _pattern = _os.environ.get("TRUSTFL_ATTACK_PATTERN", "persistent")
    _period_m = int(_os.environ.get("TRUSTFL_PERIOD_M", "1"))
    _period_h = int(_os.environ.get("TRUSTFL_PERIOD_H", "0"))
    _seed = _os.environ.get("TRUSTFL_SEED", None)
    _seed = int(_seed) if _seed is not None else None
    init_client_profiles(
        accounts, attack_cfg,
        attack_pattern=_pattern,
        period_m=_period_m, period_h=_period_h,
        seed=_seed,
    )
    # === END TRUSTFL V2 PATCH ===

    for round_idx in range(20):
        current_round = main_repo.get_current_round()
        print(f"\n=== Starting Round {current_round + 1} ===")
        malicious_accounts = select_malicious_nodes_for_round(round_idx, attack_cfg)
        aggregator.aggregation_events[current_round] = threading.Event()
        # 启动所有客户端线程
        threads = []
        for i in range(num_nodes):
            t = threading.Thread(target=train_and_upload, args=(i,))
            t.start()
            threads.append(t)
        # 等待所有线程完成
        for t in threads:
            t.join()
        # 等待聚合完成
        aggregator.aggregation_events[current_round].wait(timeout=300)
        global_model_mgr = GlobalModelManager()
        accuracy = global_model_mgr.evaluate(test_loader)
        print(f"Round {current_round + 1} 全局模型准确率: {accuracy:.2%}")

        # 打印每个节点的声誉值
        print(f"\n=== Round {current_round + 1} 节点声誉值 ===")
        for i, account in enumerate(accounts[:num_nodes]):
            try:
                reputation = main_repo.get_reputation(account)
                node_status = "恶意节点" if account in malicious_accounts else "正常节点"
                print(f"节点 {i} ({account[-8:]}) - 声誉值: {reputation} - {node_status}")
            except Exception as e:
                print(f"获取节点 {i} 声誉值失败: {str(e)}")

        del aggregator.aggregation_events[current_round]