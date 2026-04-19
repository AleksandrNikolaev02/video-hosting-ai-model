# train.py
import yaml
from db.db_client import DBClient, load_config
from pipeline.preprocess import build_mappings, save_mappings
from model.lightgcn import LightGCN
from model.trainer import Trainer
import numpy as np

def main():
    cfg = load_config("config/config.yaml")
    db = DBClient(cfg)
    likes = db.fetch_likes()             # list of (user_id, video_uuid)
    videos = db.fetch_videos()           # list of video_uuids
    videos_tags = db.fetch_videos_tags() # list of (video_uuid, tag_id)
    tags = db.fetch_tags()               # list of (tag_id, name)

    mappings, interactions, video_tags = build_mappings(likes, videos, videos_tags, tags)
    save_mappings(mappings)

    num_users = len(mappings["user2idx"])
    num_videos = len(mappings["video2idx"])
    num_tags = len(mappings["tag2idx"])

    print("users:", num_users, "videos:", num_videos, "tags:", num_tags)

    model = LightGCN(num_users, num_videos, embedding_dim=cfg["embedding_dim"], n_layers=cfg["lgn_layers"])
    trainer = Trainer(model, interactions, video_tags, num_tags, cfg)
    trainer.train(num_epochs=cfg["num_epochs"], batch_size=cfg["batch_size"], save_path=cfg["save_path"])

if __name__ == "__main__":
    main()
