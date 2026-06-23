import time

import numpy as np

class AttackConfig:
    def __init__(self):
        # 基础配置
        self.malicious_ratio = 0.1  # 恶意客户端比例 (0.1表示10%)
        self.noise_scale = 100.0  # 异常梯度攻击的噪声强度

        self.attack_probs = {
            'norm': 0,
            'similarity': 0
        }

        # 运行时存储 {地址: 攻击类型}
        self.current_attacks = {}


def select_malicious_nodes(accounts, attack_cfg):
    """随机选择恶意节点并分配攻击类型"""
    np.random.seed(int(time.time()))  # 每次运行不同
    num_nodes = len(accounts)
    num_malicious = int(num_nodes * attack_cfg.malicious_ratio)
    malicious_accounts = np.random.choice(accounts, num_malicious, replace=False)

    # 为每个恶意节点随机分配攻击类型
    attack_types = list(attack_cfg.attack_probs.keys())
    probabilities = list(attack_cfg.attack_probs.values())

    attack_cfg.current_attacks.clear()
    for acc in malicious_accounts:
        attack_type = np.random.choice(attack_types, p=probabilities)
        attack_cfg.current_attacks[acc] = attack_type

    print(f"[攻击配置] 恶意节点及类型: {attack_cfg.current_attacks}")
    return set(malicious_accounts)

