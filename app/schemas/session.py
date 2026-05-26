from pydantic import BaseModel


class CreateSessionRequest(BaseModel):
    user_id: str
    title: str = "Untitled Session"


class RenameSessionRequest(BaseModel):
    user_id: str
    title: str


class SessionResponse(BaseModel):
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    doc_count: int
    chunk_count: int
