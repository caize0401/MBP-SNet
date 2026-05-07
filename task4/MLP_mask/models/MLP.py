import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedMLPModel(nn.Module):
    """
    优化后的MLP：区分特征和掩码，利用掩码加权特征（适配缺失值场景）
    
    Input: 
        - features: (batch_size, 10) 原始静态特征（缺失值标记为-999）
        - masks: (batch_size, 10) 掩码（1=有值，0=缺失）
    Output: (batch_size, 7) - 7类船舶类型logits
    """
    def __init__(self, feat_dim=10, num_classes=7, hidden_dims=[128, 256, 128], dropout=0.3):
        super(MaskedMLPModel, self).__init__()
        
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        
        # 第一步：特征编码层（仅处理10维特征）
        self.feat_encoder = nn.Sequential(
            nn.Linear(feat_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 第二步：掩码编码层（仅处理10维掩码，输出权重）
        self.mask_encoder = nn.Sequential(
            nn.Linear(feat_dim, hidden_dims[0]),
            nn.Sigmoid()  # 输出0~1，代表特征的"可信度权重"
        )
        
        # 第三步：后续隐藏层（复用你原来的结构）
        layers = []
        prev_dim = hidden_dims[0]  # 128维
        for hidden_dim in hidden_dims[1:]:  # [256, 128]
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, num_classes))
        self.post_fusion_layers = nn.Sequential(*layers)
        
        # 权重初始化（复用你的逻辑）
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, features, masks):
        """
        前向传播：先编码特征和掩码，再用掩码加权特征
        Parameters:
            features: (batch_size, 10) 静态特征
            masks: (batch_size, 10) 掩码
        """
        # 1. 编码特征（10→128）
        feat_emb = self.feat_encoder(features)  # (batch, 128)
        
        # 2. 编码掩码为权重（10→128，0~1）
        mask_weight = self.mask_encoder(masks)  # (batch, 128)
        
        # 3. 掩码加权特征：缺失特征的权重低，降低其影响
        fused_emb = feat_emb * mask_weight      # (batch, 128)
        
        # 4. 后续层+分类输出（复用你原来的结构）
        logits = self.post_fusion_layers(fused_emb)
        return logits
