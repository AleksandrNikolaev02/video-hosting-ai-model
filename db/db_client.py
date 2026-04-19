# db/db_client.py
import psycopg2
import yaml

def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

class DBClient:
    def __init__(self, config):
        db = config["database"]
        self.conn = psycopg2.connect(
            host=db["host"],
            port=db.get("port", 5432),
            user=db["user"],
            password=db["password"],
            dbname=db["name"]
        )
    def fetch_likes(self):
        # returns list of tuples (user_id, video_uuid)
        q = """
        SELECT user_id, video_id
        FROM reactions
        WHERE type = 'like'
        """
        with self.conn.cursor() as cur:
            cur.execute(q)
            return cur.fetchall()

    def fetch_videos(self):
        q = "SELECT filename FROM videos"
        with self.conn.cursor() as cur:
            cur.execute(q)
            return [r[0] for r in cur.fetchall()]

    def fetch_videos_tags(self):
        # adjust join column names if needed
        q = "SELECT video_id, tag_id FROM videos_tags"
        with self.conn.cursor() as cur:
            cur.execute(q)
            return cur.fetchall()

    def fetch_tags(self):
        q = "SELECT id, name FROM tags"
        with self.conn.cursor() as cur:
            cur.execute(q)
            return cur.fetchall()
