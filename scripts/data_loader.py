import os
import sys

# Import config from api/
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))
from api.config import BATCH_SIZE, CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, OVERLAP_RATIO

import pandas as pd
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone as PineconeClient


class DataLoader:
    def __init__(self):

        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            dimensions=EMBEDDING_DIMENSIONS,
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    """
    Creates the chunks (including metadata)
    Returns Document array - the chunks.
    """
    def load_and_chunk(self, csv_path: str, limit: int | None) -> list[Document]:
        df = pd.read_csv(csv_path)
        if limit is not None:
            df = df.head(limit)
        df = df.reset_index(drop=True)

        documents: list[Document] = []
        for idx, row in df.iterrows():
            full_text = f"Title: {row['title']}\n\n{row['text']}"
            chunks = self.splitter.split_text(full_text)

            for chunk_idx, chunk_text in enumerate(chunks):
                documents.append(
                    Document(
                        page_content=chunk_text,
                        metadata={
                            "article_id": str(idx),
                            "chunk_id": chunk_idx,
                            "title": str(row.get("title", "")),
                            "url": str(row.get("url", "")),
                            "authors": str(row.get("authors", "")),
                            "timestamp": str(row.get("timestamp", "")),
                            "tags": str(row.get("tags", "")),
                        },
                    )
                )

        print(f"Created {len(documents)} chunks from {len(df)} articles.")
        return documents

    """
    Uploads the chunks to Pinecone
    """
    def upload(self, csv_path: str, limit: int | None, force: bool = False) -> None:
        index_name = os.environ["PINECONE_INDEX_NAME"]
        namespace = os.getenv("PINECONE_NAMESPACE", "medium-articles")

        # Checking if this namespace already has vectors
        pc = PineconeClient(api_key=os.environ["PINECONE_API_KEY"])
        index = pc.Index(index_name)
        stats = index.describe_index_stats()
        ns_summary = stats.namespaces.get(namespace)
        existing = ns_summary.vector_count if ns_summary else 0

        if existing > 0 and not force:
            print(
                f"[Budget guard] Pinecone namespace '{namespace}' already has "
                f"{existing:,} vectors. Use --force to re-embed and overwrite. "
                "Aborting."
            )
            sys.exit(0)

        documents = self.load_and_chunk(csv_path, limit)

        # Uploading the chunks to pinecone
        print(f"Uploading {len(documents)} chunks to Pinecone (batch_size={BATCH_SIZE})…")
        PineconeVectorStore.from_documents(
            documents=documents,
            embedding=self.embeddings,
            index_name=index_name,
            namespace=namespace,
            batch_size=BATCH_SIZE,
        )
        print("Upload complete.")
