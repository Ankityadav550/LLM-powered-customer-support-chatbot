# Optional API: pip install fastapi uvicorn, then uvicorn src.api:app --reload
from fastapi import FastAPI
from pydantic import BaseModel
from src.chatbot import SupportChatbot
app = FastAPI(title="Customer Support Chatbot API", version="1.0")
bot = SupportChatbot()
class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []
@app.get("/health")
def health(): return {"status":"ok"}
@app.post("/chat")
def chat(req: ChatRequest): return bot.reply(req.message, req.history)
