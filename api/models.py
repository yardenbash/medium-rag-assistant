from pydantic import BaseModel
from typing import List


class QuestionRequest(BaseModel):
    question: str


class ContextChunk(BaseModel):
    article_id: str
    title: str
    chunk: str
    score: float


class AugmentedPrompt(BaseModel):
    System: str
    User: str


class AnswerResponse(BaseModel):
    response: str
    context: List[ContextChunk]
    Augmented_prompt: AugmentedPrompt


class StatsResponse(BaseModel):
    chunk_size: int
    overlap_ratio: float
    top_k: int
