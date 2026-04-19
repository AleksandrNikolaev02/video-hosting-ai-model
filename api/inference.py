# api/inference.py
import numpy as np
import json
import os

class InferenceService:
    def __init__(self, model_path="./model", mappings_path="data/mappings"):
        self.model_path = model_path
        self.mappings_path = mappings_path
        self.user_emb = np.load(os.path.join(model_path, "user_embeddings.npy"))
        self.video_emb = np.load(os.path.join(model_path, "video_embeddings.npy"))
        with open(f"{mappings_path}/user2idx.json") as f:
            self.user2idx = json.load(f)
        with open(f"{mappings_path}/video2idx.json") as f:
            self.video2idx = json.load(f)
        # inverse video idx -> uuid
        self.idx2video = {int(v): k for k, v in self.video2idx.items()}

    def recommend_for_user(self, user_id, top_k=20):
        if str(user_id) not in self.user2idx:
            return []
        uidx = self.user2idx[str(user_id)]
        
        uemb = self.user_emb[uidx].reshape(1, -1)
        scores = (self.video_emb @ uemb.T).reshape(-1)  # dot product
        # exclude videos the user already liked? For MVP, we skip filtering here.
        idx = np.argpartition(-scores, range(top_k))[:top_k]
        idx_sorted = idx[np.argsort(-scores[idx])]
        return [{"videoId": self.idx2video[int(i)], "score": float(scores[int(i)])} for i in idx_sorted]

    def similar_videos(self, video_uuid, top_k=20):
        if video_uuid not in self.video2idx:
            return []
        vidx = int(self.video2idx[video_uuid])
        vemb = self.video_emb[vidx].reshape(1, -1)
        scores = (self.video_emb @ vemb.T).reshape(-1)
        # exclude itself
        scores[vidx] = -1e9
        idx = np.argpartition(-scores, range(top_k))[:top_k]
        idx_sorted = idx[np.argsort(-scores[idx])]
        return [{"videoId": self.idx2video[int(i)], "score": float(scores[int(i)])} for i in idx_sorted]
