import logging
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routers import generate, memory_chat, tts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("AIGuruBackend")

app = FastAPI(
    title="AI Guru Backend",
    description="Backend API for AI Guru (Dharma Sahayak) with persistent memory, auto-naming, and satsang intelligence.",
    version="1.0.0"
)

# Enable CORS for local dev & frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(memory_chat.router)
app.include_router(generate.router)
app.include_router(tts.router)


@app.get("/")
def read_root():
    return {
        "app": "AI Guru Backend",
        "status": "online",
        "docs_url": "/docs"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True, timeout_keep_alive=65, limit_concurrency=250)
