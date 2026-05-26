from pydantic import BaseModel


class UploadResponse(BaseModel):
    success: bool
    filename: str
    user_id: str
    session_id: str
    parsed_blocks: int
    chunk_count: int
    dense_inserted: int
    bm25_inserted: int