# model/trainer.py
import torch
import torch.nn as nn
import numpy as np
import os
import random
 
class Trainer:
    def __init__(self, model, interactions, video_tags, tag_count, config):
        self.model = model
        self.user_idx, self.item_idx = interactions
        self.video_tags = video_tags  # dict: video_idx -> list(tag_idx)
        self.tag_count = tag_count
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.config = config
 
        self.use_tags = config.get("use_tags", True)
        self.alpha = config.get("tag_weight", 0.3)
 
        # Tag embeddings нужны только если use_tags=True
        if self.use_tags and tag_count > 0:
            self.tag_embeddings = nn.Embedding(tag_count, config["embedding_dim"]).to(self.device)
            nn.init.normal_(self.tag_embeddings.weight, std=0.01)
            extra_params = list(self.tag_embeddings.parameters())
        else:
            self.tag_embeddings = None
            extra_params = []
 
        self.optimizer = torch.optim.Adam(
            list(self.model.parameters()) + extra_params,
            lr=config.get("learning_rate", 0.001)
        )
 
    def sample_negative(self, batch_users, user_pos_set, num_items):
        negs = []
        for u in batch_users:
            while True:
                n = random.randint(0, num_items - 1)
                if n not in user_pos_set[u]:
                    negs.append(n)
                    break
        return np.array(negs, dtype=np.int64)
 
    def build_user_pos(self, num_users):
        user_pos = [set() for _ in range(num_users)]
        for u, v in zip(self.user_idx, self.item_idx):
            user_pos[u].add(v)
        return user_pos
 
    def bpr_loss(self, pos_scores, neg_scores):
        return -torch.mean(torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8))
 
    def train(self, num_epochs=10, batch_size=1024, save_path="./model"):
        num_users = self.model.num_users
        num_items = self.model.num_items
        user_pos = self.build_user_pos(num_users)
 
        self.model.build_graph(self.user_idx, self.item_idx)
 
        num_interactions = len(self.user_idx)
        idxs = np.arange(num_interactions)
 
        for epoch in range(num_epochs):
            np.random.shuffle(idxs)
            total_loss = 0.0
            for st in range(0, num_interactions, batch_size):
                batch_idx = idxs[st:st + batch_size]
                batch_users = self.user_idx[batch_idx]
                batch_pos = self.item_idx[batch_idx]
                batch_neg = self.sample_negative(batch_users, user_pos, num_items)
 
                users_t = torch.LongTensor(batch_users).to(self.device)
                pos_t = torch.LongTensor(batch_pos).to(self.device)
                neg_t = torch.LongTensor(batch_neg).to(self.device)
 
                pos_scores, neg_scores = self.model(users_t, pos_t, neg_t)
                loss = self.bpr_loss(pos_scores, neg_scores)
 
                reg = 1e-4 * (
                    self.model.user_embedding(users_t).norm(2).pow(2) +
                    self.model.item_embedding(pos_t).norm(2).pow(2) +
                    self.model.item_embedding(neg_t).norm(2).pow(2)
                ).mean()
                loss = loss + reg
 
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += float(loss.item()) * len(batch_idx)
 
            avg_loss = total_loss / num_interactions
            print(f"Epoch {epoch + 1}/{num_epochs} avg_loss={avg_loss:.6f}")
 
        # Финальные эмбеддинги
        user_embs, item_embs = self.model.get_user_item_embeddings()
 
        # Примешиваем теги к item-эмбеддингам только если use_tags=True
        if self.use_tags and self.tag_embeddings is not None:
            tag_embs = self.tag_embeddings.weight.detach().cpu().numpy()
            for vid, tag_list in self.video_tags.items():
                if len(tag_list) > 0:
                    t_emb = tag_embs[tag_list].mean(axis=0)
                    item_embs[vid] = item_embs[vid] + self.alpha * t_emb
            np.save(os.path.join(save_path, "tag_embeddings.npy"), tag_embs)
            print("Теги применены к item-эмбеддингам (alpha={})".format(self.alpha))
        else:
            print("Теги не используются (use_tags=False или теги не заданы).")
 
        os.makedirs(save_path, exist_ok=True)
        np.save(os.path.join(save_path, "user_embeddings.npy"), user_embs)
        np.save(os.path.join(save_path, "video_embeddings.npy"), item_embs)
        print("Сохранены эмбеддинги в", save_path)