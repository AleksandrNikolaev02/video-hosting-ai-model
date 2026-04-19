# model/lightgcn.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix
import numpy as np

class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=128, n_layers=3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("Using device:", self.device)

        self.user_embedding = nn.Embedding(num_users, embedding_dim).to(self.device)
        self.item_embedding = nn.Embedding(num_items, embedding_dim).to(self.device)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

        self.A_norm = None  # to be built from interactions

    def build_graph(self, user_indices, item_indices):
        n = self.num_users + self.num_items
        rows = np.concatenate([user_indices, self.num_users + item_indices])
        cols = np.concatenate([self.num_users + item_indices, user_indices])
        data = np.ones(len(rows), dtype=np.float32)

        A = coo_matrix((data, (rows, cols)), shape=(n, n))
        rowsum = np.array(A.sum(axis=1)).flatten()
        d_inv_sqrt = np.power(rowsum, -0.5, where=rowsum!=0)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        D_inv_sqrt = coo_matrix((d_inv_sqrt, (np.arange(n), np.arange(n))), shape=(n, n))
        A_norm = D_inv_sqrt.dot(A).dot(D_inv_sqrt).tocoo()

        # convert to torch sparse
        indices = torch.tensor(
            np.vstack([A_norm.row, A_norm.col]),
            dtype=torch.long,
            device=self.device   # <-- сразу на GPU
        )
        values = torch.tensor(
            A_norm.data,
            dtype=torch.float32,
            device=self.device   # <-- сразу на GPU
        )

        shape = A_norm.shape
        self.A_norm = torch.sparse_coo_tensor(indices, values, torch.Size(shape)).coalesce()

        # safety
        self.A_norm = self.A_norm.to(self.device)


    def propagate(self):
        # perform propagation and return final embeddings for users and items
        all_embeddings = []
        emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0).to(self.device)  # (n, d)
        all_embeddings.append(emb)
        x = emb
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.A_norm, x)
            all_embeddings.append(x)
        all_embeddings = torch.stack(all_embeddings, dim=1)  # (n, layers+1, d)
        final_emb = torch.mean(all_embeddings, dim=1)
        users, items = final_emb[:self.num_users], final_emb[self.num_users:]
        return users, items

    def forward(self, users, pos_items, neg_items):
        # returns scores for (u,pos) and (u,neg)
        all_users, all_items = self.propagate()
        u_emb = all_users[users]
        pos_emb = all_items[pos_items]
        neg_emb = all_items[neg_items]
        pos_scores = torch.sum(u_emb * pos_emb, dim=1)
        neg_scores = torch.sum(u_emb * neg_emb, dim=1)
        return pos_scores, neg_scores

    def get_user_item_embeddings(self):
        users, items = self.propagate()
        return users.detach().cpu().numpy(), items.detach().cpu().numpy()
