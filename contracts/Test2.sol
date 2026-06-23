// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract Test2{
    uint256 public currentRound;
    mapping(uint256 => mapping(address => bytes32)) public gradientData; // 存储完整梯度数据
    mapping(address => uint256) private reputations;
    // 添加相似度矩阵哈希存储
    mapping(uint256 => bytes32) public similarityMatrixHashes; // 存储每轮的相似度矩阵哈希
    address public committeeAddress; // 存储委员会成员地址

    // 修改事件以包含新字段
    event GradientsReady(
        uint256 indexed round,
        address indexed client,
        bytes32 gradientHash,  // 新增
        uint256 timestamp
    );

    event AggregationCompleted(uint256 indexed round, bytes32 aggregatedHash);
    // 添加相似度矩阵哈希上传事件
    event SimilarityMatrixHashUploaded(uint256 indexed round, bytes32 matrixHash);

  
    function uploadGradientHash(
        bytes32 _hash,
        uint256 _timestamp,
        uint256 _round
    ) external {
        require(_round == currentRound, "Invalid round"); // 验证轮次一致性
        
        gradientData[currentRound][msg.sender] = _hash;
        emit GradientsReady(currentRound, msg.sender, _hash, _timestamp);
    }

    // 上传相似度矩阵哈希（只允许委员会成员调用）
    function uploadSimilarityMatrixHash(bytes32 hash, uint256 round) external {
        require(round == currentRound, "Invalid round");
        require(hash != bytes32(0), "Hash cannot be zero");

        similarityMatrixHashes[round] = hash;
        emit SimilarityMatrixHashUploaded(round, hash);
    }

    // 获取特定轮次的相似度矩阵哈希
    function getSimilarityMatrixHash(uint256 round) external view returns (bytes32) {
        require(round <= currentRound, "Round not yet reached");
        return similarityMatrixHashes[round];
    }

    // 提交聚合结果（链下服务调用）
    function submitAggregation(bytes32 aggregatedHash) external  {
        emit AggregationCompleted(currentRound, aggregatedHash);
        currentRound++;
    }

    // 获取节点声誉
    function getReputation(address user) external view returns (uint256) {
        if (reputations[user] == 0) return 50; // 默认值
        return reputations[user];
    }
    
    // 增加节点声誉（奖励良好行为）
    function increaseReputation(address user) external  {
        uint256 current = reputations[user] == 0 ? 50 : reputations[user];
        reputations[user] = current >= 98 ? 100 : current + 20*(1-current/100); // 每次增加2点，上限100
    }
    
    // 降低节点声誉（惩罚恶意行为）
    function decreaseReputation(address user) external  {
        uint256 current = reputations[user] == 0 ? 50 : reputations[user];
        reputations[user] = current >= 10 ? current - 20*(current/100) : 0; // 每次减少10点，下限0
    }
}