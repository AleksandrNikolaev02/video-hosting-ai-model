# evaluate.py

import json
import argparse
import numpy as np
from collections import defaultdict
from db.db_client import DBClient, load_config


# ─────────────────────────────────────────────
# Train / Test split
# ─────────────────────────────────────────────
def train_test_split(likes, test_ratio=0.2, min_interactions=2, seed=42):
    rng = np.random.RandomState(seed)

    user_videos = defaultdict(list)
    for u, v in likes:
        user_videos[u].append(v)

    train = defaultdict(set)
    test  = defaultdict(set)

    for u, videos in user_videos.items():
        if len(videos) < min_interactions:
            for v in videos:
                train[u].add(v)
            continue

        videos_shuffled = rng.permutation(videos)
        n_test = max(1, int(len(videos_shuffled) * test_ratio))
        for v in videos_shuffled[:n_test]:
            test[u].add(v)
        for v in videos_shuffled[n_test:]:
            train[u].add(v)

    return train, test


# ─────────────────────────────────────────────
# Метрики
# ─────────────────────────────────────────────
def precision_at_k(recommended, relevant, k):
    """Доля релевантных среди топ-K рекомендаций."""
    recommended_k = recommended[:k]
    hits = sum(1 for v in recommended_k if v in relevant)
    return hits / k


def recall_at_k(recommended, relevant, k):
    """Доля релевантных видео, попавших в топ-K."""
    if len(relevant) == 0:
        return 0.0
    recommended_k = recommended[:k]
    hits = sum(1 for v in recommended_k if v in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    """
    Normalized Discounted Cumulative Gain@K.
    Учитывает позицию: попадание на 1 месте ценнее чем на 10.
    """
    recommended_k = recommended[:k]

    dcg = 0.0
    for rank, v in enumerate(recommended_k, start=1):
        if v in relevant:
            dcg += 1.0 / np.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    return dcg / idcg if idcg > 0 else 0.0


# ─────────────────────────────────────────────
# Рекомендации
# ─────────────────────────────────────────────
def get_recommendations(user_idx, user_emb, video_emb, train_videos, top_k=20):
    """
    Возвращает топ-K видео для пользователя по косинусному сходству,
    исключая видео из train (уже известные модели).
    """
    uemb = user_emb[user_idx].reshape(1, -1)
    scores = (video_emb @ uemb.T).reshape(-1)

    for v in train_videos:
        scores[v] = -1e9

    top_idx = np.argpartition(-scores, range(min(top_k, len(scores))))[:top_k]
    top_idx_sorted = top_idx[np.argsort(-scores[top_idx])]
    return top_idx_sorted.tolist()


# ─────────────────────────────────────────────
# Основная оценка
# ─────────────────────────────────────────────
def evaluate(config_path="config/config.yaml", ks=(10, 20)):
    cfg = load_config(config_path)

    use_likes = cfg.get("use_likes", True)
    use_views = cfg.get("use_views", False)
    use_tags  = cfg.get("use_tags",  True)

    model_path    = cfg.get("save_path", "./model")
    mappings_path = cfg.get("mappings_path", "data/mappings")

    print("=" * 55)
    print("Конфигурация:")
    print(f"  лайки={use_likes}  просмотры={use_views}  теги={use_tags}")
    print("=" * 55)

    try:
        user_emb  = np.load(f"{model_path}/user_embeddings.npy")
        video_emb = np.load(f"{model_path}/video_embeddings.npy")
    except FileNotFoundError:
        print("Ошибка: эмбеддинги не найдены. Сначала запусти train.py.")
        return None

    with open(f"{mappings_path}/user2idx.json") as f:
        user2idx = json.load(f)
    with open(f"{mappings_path}/video2idx.json") as f:
        video2idx = json.load(f)

    idx2video = {int(v): k for k, v in video2idx.items()}

    db = DBClient(cfg)
    likes_raw = db.fetch_likes()

    likes_indexed = []
    for u, v in likes_raw:
        u_str = str(u)
        if u_str in user2idx and v in video2idx:
            likes_indexed.append((user2idx[u_str], video2idx[v]))

    if len(likes_indexed) == 0:
        print("Ошибка: нет лайков для оценки.")
        return None

    print(f"Лайков для оценки: {len(likes_indexed)}")

    train_dict, test_dict = train_test_split(likes_indexed, test_ratio=0.2)

    users_with_test = [u for u, videos in test_dict.items() if len(videos) > 0]
    print(f"Пользователей с тестовыми лайками: {len(users_with_test)}")
    print()

    max_k = max(ks)
    results = {k: {"precision": [], "recall": [], "ndcg": []} for k in ks}

    for user_idx in users_with_test:
        train_videos = train_dict.get(user_idx, set())
        test_videos  = test_dict[user_idx]

        recommended = get_recommendations(user_idx, user_emb, video_emb, train_videos, top_k=max_k)

        for k in ks:
            results[k]["precision"].append(precision_at_k(recommended, test_videos, k))
            results[k]["recall"].append(recall_at_k(recommended, test_videos, k))
            results[k]["ndcg"].append(ndcg_at_k(recommended, test_videos, k))

    summary = {}
    print(f"{'Метрика':<20} " + " ".join(f"{'K='+str(k):>10}" for k in ks))
    print("-" * (20 + 11 * len(ks)))

    for metric in ("precision", "recall", "ndcg"):
        row = f"{metric.capitalize()+'@K':<20}"
        summary[metric] = {}
        for k in ks:
            val = float(np.mean(results[k][metric]))
            summary[metric][k] = val
            row += f"{val:>10.4f}"
        print(row)

    print()

    return {
        "use_likes": use_likes,
        "use_views": use_views,
        "use_tags":  use_tags,
        "metrics":   summary,
    }


# ─────────────────────────────────────────────
# Сравнение конфигураций (если передан --compare)
# ─────────────────────────────────────────────
def compare_configs(results_list, ks=(10, 20)):
    """
    Выводит сводную таблицу сравнения всех конфигураций.
    results_list — список словарей, возвращённых функцией evaluate().
    """
    if not results_list:
        return

    print()
    print("=" * 55)
    print("СВОДНАЯ ТАБЛИЦА СРАВНЕНИЯ КОНФИГУРАЦИЙ")
    print("=" * 55)

    for k in ks:
        print(f"\n--- K = {k} ---")
        header = f"{'Конфигурация':<35} {'Precision':>10} {'Recall':>10} {'NDCG':>10}"
        print(header)
        print("-" * len(header))
        for r in results_list:
            label = (
                f"likes={r['use_likes']} "
                f"views={r['use_views']} "
                f"tags={r['use_tags']}"
            )
            p = r["metrics"]["precision"][k]
            re = r["metrics"]["recall"][k]
            n = r["metrics"]["ndcg"][k]
            print(f"{label:<35} {p:>10.4f} {re:>10.4f} {n:>10.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Оценка рекомендательной модели")
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Путь к конфигу (default: config/config.yaml)",
    )
    args = parser.parse_args()

    evaluate(config_path=args.config)