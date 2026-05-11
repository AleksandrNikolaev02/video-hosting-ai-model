# scripts/generate_views.py

import sys
import os
import random
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from db.db_client import DBClient, load_config

ACTIVE_THRESHOLD   = 15   # лайков — порог "активного" пользователя
ACTIVE_MULTIPLIER  = 2.0  # во сколько раз больше доп. просмотров у активных
BASE_MULTIPLIER    = 1.0  # множитель для остальных
MIN_EXTRA_VIEWS    = 5    # минимум доп. просмотров на пользователя
RANDOM_SEED        = 42
# --------------------------------


def fetch_existing_views(conn):
    """Возвращает множество уже существующих пар (user_id, video_id)."""
    with conn.cursor() as cur:
        cur.execute("SELECT user_id, video_id FROM viewings")
        return set(cur.fetchall())


def fetch_likes_per_user(conn):
    """Возвращает dict user_id -> list[video_id] по лайкам."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT user_id, video_id FROM reactions WHERE type = 'like'"
        )
        result = defaultdict(list)
        for user_id, video_id in cur.fetchall():
            result[user_id].append(video_id)
    return result


def fetch_all_users(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM users")
        return [r[0] for r in cur.fetchall()]


def fetch_all_videos(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT filename FROM videos")
        return [r[0] for r in cur.fetchall()]


def generate_views(all_users, all_videos, likes_per_user, existing_views):
    """
    Возвращает список новых пар (user_id, video_id) для вставки.
    """
    random.seed(RANDOM_SEED)
    all_videos_set = set(all_videos)
    to_insert = set()

    for user_id in all_users:
        user_likes = set(likes_per_user.get(user_id, []))

        for video_id in user_likes:
            pair = (user_id, video_id)
            if pair not in existing_views:
                to_insert.add(pair)

        likes_count = len(user_likes)
        if likes_count >= ACTIVE_THRESHOLD:
            extra_count = int(likes_count * ACTIVE_MULTIPLIER)
        else:
            extra_count = int(likes_count * BASE_MULTIPLIER)
        extra_count = max(extra_count, MIN_EXTRA_VIEWS)

        candidates = list(all_videos_set - user_likes)
        if not candidates:
            continue

        extra_count = min(extra_count, len(candidates))
        sampled = random.sample(candidates, extra_count)

        for video_id in sampled:
            pair = (user_id, video_id)
            if pair not in existing_views:
                to_insert.add(pair)

    return list(to_insert)


def insert_views(conn, views):
    """Вставляет новые просмотры батчами."""
    BATCH_SIZE = 1000
    total = len(views)
    inserted = 0

    with conn.cursor() as cur:
        for i in range(0, total, BATCH_SIZE):
            batch = views[i:i + BATCH_SIZE]
            cur.executemany(
                "INSERT INTO viewings (user_id, video_id) VALUES (%s, %s) "
                "ON CONFLICT DO NOTHING",
                batch
            )
            inserted += len(batch)
            print(f"  Вставлено {inserted}/{total}...")

    conn.commit()


def main():
    parser = argparse.ArgumentParser(description="Генерация синтетических просмотров")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Только показать статистику, без вставки в БД"
    )
    args = parser.parse_args()

    cfg = load_config("config/config.yaml")
    db  = DBClient(cfg)
    conn = db.conn

    print("Загружаем данные из БД...")
    existing_views  = fetch_existing_views(conn)
    likes_per_user  = fetch_likes_per_user(conn)
    all_users       = fetch_all_users(conn)
    all_videos      = fetch_all_videos(conn)

    print(f"  Пользователей:         {len(all_users)}")
    print(f"  Видео:                 {len(all_videos)}")
    print(f"  Лайков:                {sum(len(v) for v in likes_per_user.values())}")
    print(f"  Просмотров в БД сейчас:{len(existing_views)}")

    print("\nГенерируем просмотры...")
    new_views = generate_views(all_users, all_videos, likes_per_user, existing_views)

    # Статистика
    from_likes  = sum(
        1 for (u, v) in new_views
        if v in set(likes_per_user.get(u, []))
    )
    extra = len(new_views) - from_likes

    print(f"\nБудет добавлено: {len(new_views)} записей")
    print(f"  из лайков (гарантированные): {from_likes}")
    print(f"  дополнительные просмотры:    {extra}")
    print(f"  итого в таблице после:       {len(existing_views) + len(new_views)}")

    if args.dry_run:
        print("\n[dry-run] Вставка пропущена.")
        return

    print("\nВставляем в БД...")
    insert_views(conn, new_views)
    print("Готово!")


if __name__ == "__main__":
    main()