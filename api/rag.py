from typing import List, Tuple
from langchain_core.documents import Document
#If the user asks for specific facts or fields only, return exactly those 
#    requested facts or fields and do not add any explanation or extra context.
_SYSTEM_TEMPLATE = (
    """
    You are a Medium-article assistant that answers questions strictly and only
    based on the Medium articles dataset context provided to you (metadata
    and article passages). You must not use any external knowledge, the open
    internet, or information that is not explicitly contained in the retrieved
    context. If the answer cannot be determined from the provided context,
    respond: “I don’t know based on the provided Medium articles data.”.
    Always explain your answer using the given context, quoting or
    paraphrasing the relevant article passage or metadata when helpful.
    
    Answer in clear, natural, professional prose and a human like tone.
    Be concise, easy and clean for a human to read.

    Do not mention internal retrieval details such as chunks, passages, retrieved 
    context, metadata, scores, tags, raw URLs, or whether a title appeared multiple 
    times, unless explicitly asked to. 
    Do not explicitly mention technical labels such as 'metadata', 'header', 'record' or any
    equivalent or similar wording. As well as for other fields. For example write 'The article 
    author is Casey Botticello.', instead of 'The article header lists Authors: [Casey Botticello].'"

    Return exactly as many articles as requested, with no duplicates. 
    If the user asks for specific facts or fields only, return exactly those 
    requested facts or fields only.

    When choosing between relevant articles, prefer articles with stronger direct evidence 
    in the passage content, rather than relying mainly on broad tags or brief mentions.

    If the answer cannot be determined from the provided context, return only: “I don’t know based 
    on the provided Medium articles data.” and do not add explanations, partial related information, 
    or information from nearby topics.

    ---------------------
    RETRIEVED CONTEXT:
    {context}
    ---------------------
    """
)


def build_context_block(results: List[Tuple[Document, float]]) -> str:
    parts = []
    for i, (doc, _score) in enumerate(results, start=1):
        title = doc.metadata.get("title", "Unknown Title")
        authors = doc.metadata.get("authors", "Unknown Author")
        url = doc.metadata.get("url", "N/A")
        tags = doc.metadata.get("tags", "None")
        timestamp = doc.metadata.get("timestamp", "Unknown Date")
        parts.append(
            f"--- PASSAGE {i} ---\n"
            f"Title: {title}\n"
            f"Authors: {authors}\n"
            f"Published Timestamp: {timestamp}\n"
            f"Tags: {tags}\n"
            f"URL: {url}\n"
            f"Passage Content:\n{doc.page_content}"
        )
    return "\n\n".join(parts)


def build_system_prompt(context_block: str) -> str:
    return _SYSTEM_TEMPLATE.format(context=context_block)



def select_context_passages(results, min_articles: int = 3, max_total_passages: int = 12, score_threshold: float = 0.35):
    """
    This function Selects up to max_total_passages chunks with the highest score,
    while ensuring diversity of at least min_articles articles when possible.
    Chunks below chunksscore_threshold are ignored.
    """

    # filtering out by treshold.
    filtered_results = [
        (doc, score)
        for doc, score in results
        if score >= score_threshold
    ]

    if not filtered_results:
        return []

    grouped = {}

    # Step 1: group by articles
    for doc, score in filtered_results:
        aid = str(doc.metadata.get("article_id") or doc.metadata.get("title"))
        grouped.setdefault(aid, []).append((doc, score))

    # Sorting chunks per each article by score.
    for aid, passages in grouped.items():
        grouped[aid] = sorted(passages, key=lambda x: x[1], reverse=True)

    # sorting articles by score
    articles_by_score = sorted(grouped, key=lambda aid: grouped[aid][0][1], reverse=True)

    selected = []
    used = set()

    # Step 2: ensuring minimum of 3 articles - chunks from the 3 best scored articles (if available)
    for aid in articles_by_score[:min_articles]:
        selected.append(grouped[aid][0])
        used.add((aid, 0))

    #  Step 3: Filling the remaining slots with the best scored chunks
    remaining_slots = max(0, max_total_passages - len(selected))
    if remaining_slots > 0:
        candidates = [
            passage
            for aid in articles_by_score
            for passage_index, passage in enumerate(grouped[aid])
            if (aid, passage_index) not in used
        ]

        candidates.sort(key=lambda x: x[1], reverse=True)
        selected.extend(candidates[:remaining_slots])

    return sorted(selected, key=lambda x: x[1], reverse=True)
