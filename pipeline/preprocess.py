# pipeline/preprocess.py
import json
import numpy as np
from collections import defaultdict

def build_mappings(likes, videos_list, videos_tags, tags):
    # likes: list of (user_id, video_uuid)
    users = sorted({u for u, _ in likes})
    videos = sorted({v for v in videos_list})
    tag_ids = sorted({t[0] for t in tags})

    user2idx = {u: i for i, u in enumerate(users)}
    video2idx = {v: i for i, v in enumerate(videos)}
    tag2idx = {tid: i for i, tid in enumerate(tag_ids)}

    # interactions
    user_indices = []
    video_indices = []
    for u, v in likes:
        if u in user2idx and v in video2idx:
            user_indices.append(user2idx[u])
            video_indices.append(video2idx[v])

    # video->tags mapping
    video_tags = defaultdict(list)
    for v, t in videos_tags:
        if v in video2idx and t in tag2idx:
            video_tags[video2idx[v]].append(tag2idx[t])

    # tag names mapping
    tagid2name = {t[0]: t[1] for t in tags}

    mappings = {
        "user2idx": user2idx,
        "video2idx": video2idx,
        "tag2idx": tag2idx,
        "tagid2name": tagid2name
    }
    return mappings, (np.array(user_indices, dtype=np.int64), np.array(video_indices, dtype=np.int64)), video_tags

def save_mappings(mappings, path="data/mappings"):
    import os
    os.makedirs(path, exist_ok=True)
    with open(f"{path}/user2idx.json", "w") as f:
        json.dump(mappings["user2idx"], f)
    with open(f"{path}/video2idx.json", "w") as f:
        json.dump(mappings["video2idx"], f)
    with open(f"{path}/tag2idx.json", "w") as f:
        json.dump(mappings["tag2idx"], f)
    with open(f"{path}/tagid2name.json", "w") as f:
        json.dump(mappings["tagid2name"], f)
