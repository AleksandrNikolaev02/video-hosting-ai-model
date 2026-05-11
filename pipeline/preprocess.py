# pipeline/preprocess.py
import json
import numpy as np
from collections import defaultdict


def merge_interactions(likes, views, use_likes: bool, use_views: bool):
    """
    Объединяет лайки и просмотры в единый список пар (user_id, video_uuid).

    Дубликаты убираются: если пользователь и лайкнул, и посмотрел видео,
    пара попадает в итоговый список только один раз.
    """
    if not use_likes and not use_views:
        raise ValueError(
            "Хотя бы один из флагов use_likes / use_views должен быть True. "
            "Проверь config/config.yaml."
        )

    combined = set()
    if use_likes:
        for pair in likes:
            combined.add(pair)
    if use_views:
        for pair in views:
            combined.add(pair)

    return list(combined)


def build_mappings(interactions, all_users, videos_list, videos_tags, tags):
    """
    Строит маппинги на основе ВСЕХ пользователей и видео из БД,
    независимо от того, какие взаимодействия используются.

    Это гарантирует одинаковый размер модели во всех экспериментах —
    меняется только обучающий сигнал, но не архитектура.

    Args:
        interactions:  список (user_id, video_uuid) — объединённые взаимодействия
        all_users:     список всех user_id из таблицы users
        videos_list:   список всех video_uuid из таблицы videos
        videos_tags:   список (video_uuid, tag_id)
        tags:          список (tag_id, name)

    Returns:
        mappings:      dict с user2idx, video2idx, tag2idx, tagid2name
        interactions:  кортеж (user_indices np.array, video_indices np.array)
        video_tags:    dict video_idx -> list[tag_idx]
    """
    # Фиксированные маппинги по всем пользователям и видео из БД
    users = sorted(set(all_users))
    videos = sorted(set(videos_list))
    tag_ids = sorted({t[0] for t in tags})

    user2idx = {u: i for i, u in enumerate(users)}
    video2idx = {v: i for i, v in enumerate(videos)}
    tag2idx = {tid: i for i, tid in enumerate(tag_ids)}

    # Индексируем только те взаимодействия, которые есть в маппингах
    # (защита от "грязных" данных — user/video не из основных таблиц)
    user_indices = []
    video_indices = []
    skipped = 0
    for u, v in interactions:
        if u in user2idx and v in video2idx:
            user_indices.append(user2idx[u])
            video_indices.append(video2idx[v])
        else:
            skipped += 1

    if skipped > 0:
        print(f"Пропущено взаимодействий (user/video не в БД): {skipped}")

    # video -> tags mapping
    video_tags = defaultdict(list)
    for v, t in videos_tags:
        if v in video2idx and t in tag2idx:
            video_tags[video2idx[v]].append(tag2idx[t])

    tagid2name = {t[0]: t[1] for t in tags}

    mappings = {
        "user2idx": user2idx,
        "video2idx": video2idx,
        "tag2idx": tag2idx,
        "tagid2name": tagid2name,
    }
    return (
        mappings,
        (np.array(user_indices, dtype=np.int64), np.array(video_indices, dtype=np.int64)),
        video_tags,
    )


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