# -*- coding: utf-8 -*-
# @Time : 2026/2/1 15:46 
# @Author : xupeng
# contact: ipeng_x1029@163.com
# @File : flash_attention_v2.py

import torch
from dataclasses import dataclass

@dataclass
class Config:
    batch_size = 1
    num_attention_heads = 1
    q_seq_len = 12
    k_seq_len = 12
    head_size = 8
    q_block_size = 3
    k_block_size = 3
    NEG_INF = 1e-10
    EPS = 1e-12

def flash_attention(Q, K, V, config):
    Q_Blocks = torch.split(Q, config.q_block_size, dim=2)
    K_Blocks = torch.split(K, config.q_block_size, dim=2)
    V_Blocks = torch.split(V, config.q_block_size, dim=2)
    O_Blocks = torch.zeros_like(Q)

    Tr = config.q_seq_len // config.q_block_size
    Tc = config.k_seq_len // config.k_block_size

    for i in range(Tr):
        Q_Block = Q_Blocks[i]      # [batch_size, num_heads, q_block_size, head_size]
        m = torch.ones((Q_Block.size(0), Q_Block.size(1), Q_Block.size(2), 1)) * config.NEG_INF
        l = torch.zeros((Q_Block.size(0), Q_Block.size(1), Q_Block.size(2), 1))
        O = torch.zeros((Q_Block.size(0), Q_Block.size(1), Q_Block.size(2), Q_Block.size(3)))

        for j in range(Tc):
            K_Block = K_Blocks[j]    # [batch_size, num_heads, k_block_size, head_size]
            V_Block = V_Blocks[j]    # [batch_size, num_heads, k_block_size, head_size]
            QK_ij = torch.matmul(Q_Block, K_Block.permute(0, 1, 3, 2))  # [batch_size, num_heads, q_block_size, k_block_size]
            m_ij = torch.max(QK_ij, dim=-1, keepdim=True)[0]      # [batch_size, num_heads, q_block_size, 1]
            m_new = torch.maximum(m_ij, m)   # [batch_size, num_heads, q_block_size, 1]
            S_ij = torch.exp(QK_ij - m_new)    # [batch_size, num_heads, q_block_size, k_block_size]
            l_ij = torch.sum(S_ij, dim=-1, keepdim=True) + config.EPS    # [batch_size, num_heads, q_block_size, 1]
            l_new = l * torch.exp(m - m_new) + l_ij
            O_ij = torch.matmul(S_ij, V_Block)    # # [batch_size, num_heads, q_block_size, head_size]
            O = O * torch.exp(m - m_new) + O_ij
            l = l_new
            m = m_new

        O_Blocks[:, :, i * config.q_block_size : (i + 1) * config.q_block_size, :] = O / l

    return O_Blocks

def attention_ref(Q, K, V, config):
    O = torch.softmax(Q @ K.transpose(2, 3), dim=-1) @ V
    return O

if __name__ == '__main__':
    config = Config()
    print(config)
    Q_data = torch.rand(config.batch_size, config.num_attention_heads, config.q_seq_len, config.head_size)
    K_data = torch.rand(config.batch_size, config.num_attention_heads, config.k_seq_len, config.head_size)
    V_data = torch.rand(config.batch_size, config.num_attention_heads, config.k_seq_len, config.head_size)
    Output_Fla = flash_attention(Q_data, K_data, V_data, config)
    Output_Ref = attention_ref(Q_data, K_data, V_data, config)
    print(Output_Fla)
    print(Output_Ref)
    if torch.allclose(Output_Fla, Output_Ref):
        print("✅ flash attention v2 结果正确")
    else:
        print("❌ flash attention v2 结果错误")
