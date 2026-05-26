from typing import List, Dict

from pydantic import BaseModel


class ChatRequest(BaseModel):
    query: str
    user_id: str
    session_id: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict]