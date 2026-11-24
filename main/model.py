import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import BertModel
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Drugcell(nn.Module):
    def __init__(self, num_tpm, num_genecnv, node_dim, drug_feat):
        super(Drugcell, self).__init__()
        self.num_tpm = num_tpm
        self.num_genecnv = num_genecnv
        self.node_dim = node_dim
        self.drug_feat = drug_feat

        self.mlp_1 = MLP_1(num_tpm, node_dim)
        self.mlp_2 = MLP_2(num_genecnv, node_dim)

        self.alpha = nn.Parameter(torch.tensor(0.7))
        self.mlp_end = MLP_end(144, 2)

        self.weight = nn.Parameter(torch.Tensor(drug_feat, node_dim * 8)).to(device)  # GCN
        self.weight2 = nn.Parameter(torch.Tensor(node_dim * 8, node_dim * 2)).to(device)  # GCN
        self.prompt_proj = nn.Linear(768, drug_feat)
        self.reset_parameters()

        self.loss = nn.CrossEntropyLoss()

        self.prompt_encoder = PromptEncoder(pretrained=True)
        prompt_ckpt = torch.load('../all_checkpoints/kvplm_pretrained/ckpt_KV_1.pt')
        if 'module.ptmodel.bert.embeddings.word_embeddings.weight' in prompt_ckpt:
            pretrained_dict = {"main_model." + k[20:]: v for k, v in prompt_ckpt.items()}
        elif 'bert.embeddings.word_embeddings.weight' in prompt_ckpt:
            pretrained_dict = {"main_model." + k[5:]: v for k, v in prompt_ckpt.items()}
        else:
            pretrained_dict = {"main_model." + k[12:]: v for k, v in prompt_ckpt.items()}
        self.prompt_encoder.load_state_dict(pretrained_dict, strict=False)

        drug_out_dim = 36
        self.drug_embedding = DrugEmbedding(drug_out_dim)

        self.cell_cross_attn = Cell_CrossAttention(dim1=36, dim2=36, embed_dim=64, num_heads=4, out_dim=36)
        self.drug_cross_attn = Drug_CrossAttention(dim1=72, dim2=36, embed_dim=64, num_heads=4, out_dim=108)

        self.graph_prompt_CrossEncoder = Graph_prompt_CrossEncoder(text_dim=768, graph_dim=72)
        self.fp_prompt_CrossEncoder = FP_prompt_CrossEncoder(text_dim=768, fp_dim=36, n_heads=2)


    def norm(self, H, add=False):
        H = H.t()
        if not add:
            H = H * (torch.eye(H.shape[0]) == 0).float()
        else:
            H = H * (torch.eye(H.shape[0]) == 0).float().to(device) + torch.eye(H.shape[0]).float().to(device)
        deg = torch.sum(H, dim=1)
        deg_inv = deg.pow(-1).to(device)
        deg_inv[deg_inv == float('inf')] = 0
        deg_inv = deg_inv * torch.eye(H.shape[0]).float().to(device)
        H = torch.mm(deg_inv, H)
        return H.t()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.weight2)

    def gcn_conv(self, X, H):

        X = torch.mm(X, self.weight)
        H = self.norm(H, add=True)
        X_1 = torch.mm(H.t(), X)
        X_2 = torch.mm(X_1, self.weight2)
        return torch.mm(H.t(), X_2)

    def forward(self, rna_seq, gene_cnv, drug_fea, drug_adj, drug_graphs, index_list, target):
        rna_seq = torch.nan_to_num(rna_seq, nan=0.0, posinf=0.0, neginf=0.0)
        gene_cnv = torch.nan_to_num(gene_cnv, nan=0.0, posinf=0.0, neginf=0.0)
        rna_seq1 = self.mlp_1(rna_seq)
        gene_cnv1 = self.mlp_2(gene_cnv)

        alpha = torch.clamp(self.alpha, 0.0, 1.0)
        beta = 1.0 - alpha

        rna_seq1 = alpha * rna_seq1
        gene_cnv1 = beta * gene_cnv1

        cell_fea = self.cell_cross_attn(rna_seq1, gene_cnv1)

        temp = 0
        for i in range(len(drug_fea)):

            prompt_text = drug_graphs[i].prompt_text
            prompt_mask = drug_graphs[i].prompt_mask
            prompt_text = prompt_text.to(device)
            prompt_mask = prompt_mask.to(device)

            prompt_emb, prompt_extended_mask = self.prompt_encoder(prompt_text, prompt_mask)

            gcn_fea = F.relu(self.gcn_conv(drug_fea[i].to(torch.float32), drug_adj[i].to(torch.float32)))

            gcn_fea = self.graph_prompt_CrossEncoder(gcn_fea, prompt_emb)
            gcn_fea = torch.unsqueeze(torch.max(gcn_fea, dim=0)[0], dim=-1)   # max pooling

            drug_morgan = drug_graphs[i].drug_morgan
            drug_morgan= torch.tensor(drug_morgan, dtype=torch.float32)
            drug_morgan = drug_morgan.to(device)
            fp_fea = self.drug_embedding(drug_morgan)
            fp_fea = fp_fea.unsqueeze(0)
            fp_fea = self.fp_prompt_CrossEncoder(fp_fea, prompt_emb, prompt_mask)

            if temp == 0:
                drugfea_graph = gcn_fea
                drugfea_fp = fp_fea
            else:
                drugfea_graph = torch.cat((drugfea_graph, gcn_fea), dim=1)
                drugfea_fp = torch.cat((drugfea_fp, fp_fea), dim=0)
            temp = 1

        drugfea_graph = drugfea_graph.T

        drug_fea, attn1, attn2 = self.drug_cross_attn(drugfea_graph, drugfea_fp)

        B_fea = torch.cat((cell_fea[index_list[:, 0], :], drug_fea[index_list[:, 1], :].float()), 1)
        B = self.mlp_end(B_fea)
        B = torch.squeeze(B)
        loss1 = self.loss(B, target)

        return loss1, B, target


class OmicsEncoder(nn.Module):

    def __init__(
        self,
        input_size,
        output_size,
        hidden_size=512,
        dropout=0.25,
    ):
        super().__init__()
        bottleneck_size = min(128, hidden_size)

        self.linear = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_size, output_size),
            nn.LayerNorm(output_size),
        )

    def forward(self, x):
        return self.linear(x)


class MLP_1(OmicsEncoder):
    pass

class MLP_2(OmicsEncoder):
    pass

class Graph_prompt_CrossEncoder(nn.Module):
    def __init__(self, text_dim=768, graph_dim=72, n_heads=2):
        super().__init__()
        assert graph_dim % n_heads == 0, "graph_dim 必须能被 num_heads 整除"

        self.text_proj = nn.Linear(text_dim, graph_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=graph_dim, num_heads=n_heads, batch_first=True)

        self.norm = nn.LayerNorm(graph_dim)
        self.ffn = nn.Sequential(
            nn.Linear(graph_dim, graph_dim),
            nn.ReLU(),
            nn.Linear(graph_dim, graph_dim)
        )

    def forward(self, gcn_fea, prompt_emb):

        prompt_proj = self.text_proj(prompt_emb.squeeze(0))
        attn_output, _ = self.cross_attn(
            query=gcn_fea.unsqueeze(0),
            key=prompt_proj.unsqueeze(0),
            value=prompt_proj.unsqueeze(0)
        )
        x = self.norm(attn_output + gcn_fea.unsqueeze(0))
        out = self.ffn(x)

        return out.squeeze(0)

class FP_prompt_CrossEncoder(nn.Module):
    def __init__(self, text_dim=768, fp_dim=36, n_heads=2):
        super().__init__()

        assert fp_dim % n_heads == 0, "fp_dim 必须能被 num_heads 整除"

        self.text_proj = nn.Linear(text_dim, fp_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=fp_dim,
            num_heads=n_heads,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(fp_dim)
        self.norm2 = nn.LayerNorm(fp_dim)

        self.ffn = nn.Sequential(
            nn.Linear(fp_dim, fp_dim),
            nn.ReLU(),
            nn.Linear(fp_dim, fp_dim)
        )

    def forward(self, fp_fea, prompt_emb, prompt_mask):

        if fp_fea.dim() == 2:
            fp_fea = fp_fea.unsqueeze(1)

        prompt_proj = self.text_proj(prompt_emb)
        key_padding_mask = prompt_mask.eq(0)

        attn_output, _ = self.cross_attn(
            query=fp_fea,
            key=prompt_proj,
            value=prompt_proj,
            key_padding_mask=key_padding_mask
        )

        x = self.norm1(fp_fea + attn_output)
        out = self.norm2(x + self.ffn(x))

        return out.squeeze(1)

class Cell_CrossAttention(nn.Module):
    def __init__(self, dim1, dim2, embed_dim=64, num_heads=4, out_dim=36):
        super().__init__()

        self.q_proj_1 = nn.Linear(dim1, embed_dim)
        self.k_proj_1 = nn.Linear(dim2, embed_dim)
        self.v_proj_1 = nn.Linear(dim2, embed_dim)


        self.q_proj_2 = nn.Linear(dim2, embed_dim)
        self.k_proj_2 = nn.Linear(dim1, embed_dim)
        self.v_proj_2 = nn.Linear(dim1, embed_dim)

        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, out_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.res_proj1 = nn.Linear(dim1, out_dim)
        self.res_proj2 = nn.Linear(dim2, out_dim)

        self.output_proj = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim)
        )

    def forward(self, feat1, feat2):

        q1 = self.q_proj_1(feat1).unsqueeze(1)
        k1 = self.k_proj_1(feat2).unsqueeze(1)
        v1 = self.v_proj_1(feat2).unsqueeze(1)
        out1, _ = self.attn(q1, k1, v1)

        q2 = self.q_proj_2(feat2).unsqueeze(1)
        k2 = self.k_proj_2(feat1).unsqueeze(1)
        v2 = self.v_proj_2(feat1).unsqueeze(1)
        out2, _ = self.attn(q2, k2, v2)

        fused = torch.cat([out1, out2], dim=-1).squeeze(1)
        fused = self.fusion(fused)

        residual = 0.5 * (self.res_proj1(feat1) + self.res_proj2(feat2))
        return self.output_proj(fused + residual)


class Drug_CrossAttention(nn.Module):
    def __init__(self, dim1=72, dim2=36, embed_dim=64, num_heads=4, out_dim=108):
        super().__init__()

        self.query_proj_1 = nn.Linear(dim1, embed_dim)
        self.key_proj_1 = nn.Linear(dim2, embed_dim)
        self.value_proj_1 = nn.Linear(dim2, embed_dim)

        self.query_proj_2 = nn.Linear(dim2, embed_dim)
        self.key_proj_2 = nn.Linear(dim1, embed_dim)
        self.value_proj_2 = nn.Linear(dim1, embed_dim)

        self.attn1 = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.attn2 = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, out_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.graph_proj = nn.Linear(dim1, out_dim)
        self.fp_proj = nn.Linear(dim2, out_dim)

        self.output_proj = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim)
        )

    def forward(self, drugfea_graph, drugfea_fp):

        q1 = self.query_proj_1(drugfea_graph).unsqueeze(1)
        k1 = self.key_proj_1(drugfea_fp).unsqueeze(1)
        v1 = self.value_proj_1(drugfea_fp).unsqueeze(1)
        out1, attn1 = self.attn1(q1, k1, v1)

        q2 = self.query_proj_2(drugfea_fp).unsqueeze(1)
        k2 = self.key_proj_2(drugfea_graph).unsqueeze(1)
        v2 = self.value_proj_2(drugfea_graph).unsqueeze(1)
        out2, attn2 = self.attn2(q2, k2, v2)

        fused = self.fusion(torch.cat([out1, out2], dim=-1).squeeze(1))
        residual = 0.5 * (self.graph_proj(drugfea_graph) + self.fp_proj(drugfea_fp))
        out = self.output_proj(fused + residual)

        return out, attn1, attn2


class MLP_end(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        hidden_size = 72
        self.linear = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_size, output_size),
        )
    def forward(self, x):
        return self.linear(x)


class DrugEmbedding(nn.Module):
    def __init__(self, out_dim):
        super(DrugEmbedding, self).__init__()

        self.morgan_fp = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, out_dim)
        )

    def forward(self, morgan_fp_input):
        return self.morgan_fp(morgan_fp_input)


class PromptEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super(PromptEncoder, self).__init__()
        if pretrained:

            self.main_model = BertModel.from_pretrained('../all_checkpoints/bert_pretrained/allenai/scibert_scivocab_uncased')

        self.embed = self.main_model.embeddings
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask):

        device = torch.device(f'cuda:0')
        self.main_model = self.main_model.to(device)

        typ = torch.zeros(input_ids.shape).long().to(device)
        prompt_emb = self.embed(input_ids, token_type_ids=typ)

        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        prompt_extended_mask = (1.0 - extended_attention_mask) * -10000.0

        return prompt_emb, prompt_extended_mask
