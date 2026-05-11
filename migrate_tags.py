# migrate_tags.py

import re
import argparse
from collections import defaultdict
from db.db_client import DBClient, load_config


def get_canonical_mapping(tags):
    groups = defaultdict(list)
    for tag_id, tag_name in tags:
        clean_name = re.sub(r'_\d+$', '', tag_name)
        groups[clean_name].append(tag_id)

    mapping = {}
    for clean_name, ids in groups.items():
        canonical_id = min(ids)
        for tag_id in ids:
            mapping[tag_id] = canonical_id

    return mapping, groups


def preview(tags, groups):
    print("=" * 50)
    print("ПРЕВЬЮ МИГРАЦИИ ТЕГОВ")
    print("=" * 50)
    print(f"Тегов до миграции:  {len(tags)}")
    print(f"Тегов после миграции: {len(groups)}")
    print()
    print(f"{'Чистое имя':<20} {'IDs в группе'}")
    print("-" * 50)
    for clean_name, ids in sorted(groups.items()):
        canonical = min(ids)
        others = [i for i in ids if i != canonical]
        print(f"{clean_name:<20} canonical={canonical}, дубли={others}")
    print()
    print("Для применения запусти: python migrate_tags.py --apply")


def apply_migration(db, mapping, groups):
    conn = db.conn
    cur = conn.cursor()

    try:
        print("Начинаю миграцию...")

        print("Шаг 1: Обновляю имена канонических тегов...")
        for clean_name, ids in groups.items():
            canonical_id = min(ids)
            cur.execute(
                "UPDATE tags SET name = %s WHERE id = %s",
                (clean_name, canonical_id)
            )

        print("Шаг 2: Переношу связи videos_tags на канонические теги...")
        redirected = 0
        for tag_id, canonical_id in mapping.items():
            if tag_id == canonical_id:
                continue

            cur.execute("""
                UPDATE videos_tags
                SET tag_id = %s
                WHERE tag_id = %s
                  AND video_id NOT IN (
                      SELECT video_id FROM videos_tags WHERE tag_id = %s
                  )
            """, (canonical_id, tag_id, canonical_id))
            redirected += cur.rowcount

            cur.execute("DELETE FROM videos_tags WHERE tag_id = %s", (tag_id,))

        print(f"   Перенесено связей: {redirected}")

        print("Шаг 3: Удаляю дублирующиеся теги...")
        duplicate_ids = [tag_id for tag_id, canonical_id in mapping.items() if tag_id != canonical_id]
        if duplicate_ids:
            cur.execute(
                "DELETE FROM tags WHERE id = ANY(%s)",
                (duplicate_ids,)
            )
            print(f"   Удалено тегов: {len(duplicate_ids)}")

        conn.commit()
        print()
        print("Миграция успешно применена!")
        print(f"Тегов осталось: {len(groups)}")

    except Exception as e:
        conn.rollback()
        print(f"Ошибка при миграции: {e}")
        raise
    finally:
        cur.close()


def main():
    parser = argparse.ArgumentParser(description="Миграция тегов")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Применить миграцию (без флага только превью)"
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Путь к конфигу"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    db = DBClient(cfg)

    tags = db.fetch_tags()
    mapping, groups = get_canonical_mapping(tags)

    if not args.apply:
        preview(tags, groups)
    else:
        preview(tags, groups)
        confirm = input("Применить миграцию? (yes/no): ").strip().lower()
        if confirm == "yes":
            apply_migration(db, mapping, groups)
        else:
            print("Миграция отменена.")


if __name__ == "__main__":
    main()