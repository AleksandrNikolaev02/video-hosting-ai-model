# api/server.py
from fastapi import FastAPI
from api.inference import InferenceService
import uvicorn
import os

app = FastAPI()
MODEL_PATH = os.environ.get("MODEL_PATH", "./model")
MAPPINGS_PATH = os.environ.get("MAPPINGS_PATH", "data/mappings")
svc = InferenceService(MODEL_PATH, MAPPINGS_PATH)

@app.get("/recommend/user/{user_id}")
def recommend_user(user_id: int, topK: int = 20):
    res = svc.recommend_for_user(user_id, top_k=topK)
    return res

@app.get("/recommend/video/{video_uuid}")
def recommend_video(video_uuid: str, topK: int = 20):
    res = svc.similar_videos(video_uuid, top_k=topK)
    return res

@app.get("/")
def start_page():
    return {"message": "Welcome to the Video Recommendation API! Use /recommend/user/{user_id} or /recommend/video/{video_uuid} endpoints."}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
