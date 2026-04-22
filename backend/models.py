from pydantic import BaseModel
from typing import List

class AskRequest(BaseModel):
    document_id: str
    question: str

class AskResponse(BaseModel):
    answer: str
    sources: List[int]
