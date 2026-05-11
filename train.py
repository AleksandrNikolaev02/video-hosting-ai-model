from db.db_client import DBClient, load_config
from pipeline.preprocess import merge_interactions, build_mappings, save_mappings
from model.lightgcn import LightGCN
from model.trainer import Trainer
 
 
def main():
    cfg = load_config("config/config.yaml")
 
    use_likes = cfg.get("use_likes", True)
    use_views = cfg.get("use_views", False)
    use_tags  = cfg.get("use_tags",  True)
 
    print(f"Режим взаимодействий: лайки={use_likes}, просмотры={use_views}, теги={use_tags}")
 
    db = DBClient(cfg)
 
    all_users = db.fetch_users()
    videos    = db.fetch_videos()
 
    likes = db.fetch_likes() if use_likes else []
    views = db.fetch_views() if use_views else []
 
    interactions_raw = merge_interactions(likes, views, use_likes, use_views)
 
    videos_tags = db.fetch_videos_tags()
    tags        = db.fetch_tags()
 
    mappings, interactions, video_tags = build_mappings(
        interactions_raw, all_users, videos, videos_tags, tags
    )
    save_mappings(mappings)
 
    num_users  = len(mappings["user2idx"])
    num_videos = len(mappings["video2idx"])
    num_tags   = len(mappings["tag2idx"])
 
    print(f"Пользователей: {num_users}, видео: {num_videos}, тегов: {num_tags}")
    print(f"Взаимодействий для обучения: {len(interactions[0])}")
 
    model = LightGCN(
        num_users,
        num_videos,
        embedding_dim=cfg["embedding_dim"],
        n_layers=cfg["lgn_layers"],
    )
    trainer = Trainer(model, interactions, video_tags, num_tags, cfg)
    trainer.train(
        num_epochs=cfg["num_epochs"],
        batch_size=cfg["batch_size"],
        save_path=cfg["save_path"],
    )
 
 
if __name__ == "__main__":
    main()