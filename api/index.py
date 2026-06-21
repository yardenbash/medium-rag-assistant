import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone as PineconeClient

from api.config import (
    CHAT_MODEL,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    OVERLAP_RATIO,
    TOP_K,
    ADDITION_TO_TOP_K,
    THRESHOLD,
)
from api.models import AnswerResponse, AugmentedPrompt, ContextChunk, QuestionRequest, RootResponse, StatsResponse
from api.rag import build_context_block, build_system_prompt, select_context_passages

load_dotenv()

llm = ChatOpenAI(
    model=CHAT_MODEL,
)

embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    dimensions=EMBEDDING_DIMENSIONS,
)

# Pinecone vector 
_pc = PineconeClient(api_key=os.environ["PINECONE_API_KEY"])
_index = _pc.Index(name=os.environ["PINECONE_INDEX_NAME"])
_namespace = os.getenv("PINECONE_NAMESPACE", "medium-articles")

vector_store = PineconeVectorStore(
    index=_index,
    embedding=embeddings,
    namespace=_namespace,
)

# FastAPI app 
app = FastAPI(title="Medium Article RAG Assistant")


@app.get("/", response_model=RootResponse)
def root():
    return RootResponse(
        service="Medium Article RAG Assistant",
        status="ok",
        endpoints={
            "GET /": "this service info",
            "GET /ping": "health check",
            "GET /api/stats": "retrieval hyperparameters",
            "POST /api/prompt": "ask a question about the Medium articles",
        },
    )


@app.get("/ping")
def ping():
    return {"status": "ok"}


@app.get("/api/stats", response_model=StatsResponse)
def get_stats():
    return StatsResponse(
        chunk_size=CHUNK_SIZE,
        overlap_ratio=OVERLAP_RATIO,
        top_k=TOP_K,
    )


@app.post("/api/prompt", response_model=AnswerResponse)
def handle_prompt(request: QuestionRequest):
    prompt = request.question

    if not prompt.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    raw_results = vector_store.similarity_search_with_score(
        query=prompt, k=TOP_K+ADDITION_TO_TOP_K
    )
    results = select_context_passages(raw_results, max_total_passages=TOP_K,score_threshold=THRESHOLD)

    context_block = build_context_block(results)
    system_prompt = build_system_prompt(context_block)

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=request.question)]
    llm_reply = llm.invoke(messages)
    response = (str)(llm_reply.content)

    context_items = [
        ContextChunk(
            article_id=doc.metadata.get("article_id", str(i)),
            title=doc.metadata.get("title", "Unknown"),
            chunk=doc.page_content,
            score=float(score),
        )
        for i, (doc, score) in enumerate(results)
    ]

    return AnswerResponse(
        response=response,
        context=context_items,
        Augmented_prompt=AugmentedPrompt(System=system_prompt, User=request.question),
    )
