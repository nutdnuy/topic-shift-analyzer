"""Topic-shifting pipeline — modernized reproduction of Dai et al. (2026).

Paper: "Controlling the narrative: managers' topic-shifting behavior
        in conference calls"
Review of Accounting Studies · https://doi.org/10.1007/s11142-026-09952-5

Original method:  LDA (50 topics) → cosine distance between topic vectors
                  of analyst question vs. manager response.
This app:         LLM embeddings (text-embedding-3-large/small) replace LDA.
                  Same core metric:  topic_shift = 1 − cos(embed_Q, embed_A).

Pipeline:
  raw Q&A text  →  LLM parse into (analyst, question, manager, response) pairs
  →  embed each Q and A  →  cosine sim  →  topic_shift per pair
  →  call-level Topic_shifting = mean across pairs.
"""

from __future__ import annotations

import numpy as np
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field


# =============================================================================
# Q-A pair parser — structured output
# =============================================================================

PARSER_SYSTEM = """You parse the Q&A section of an earnings conference call transcript
into structured question-response pairs.

## Rules
- Each pair consists of one ANALYST question and the MANAGER's immediate response.
- Identify the speaker's name and role when visible (e.g., "John Smith - Goldman Sachs").
- If a single analyst turn contains multiple sub-questions, keep them together as one question block.
- If a single manager turn is an extended response, keep it as one response block.
- Preserve the FULL text of each question and response — do NOT summarize or truncate.
- Ignore greetings, "thank you" pleasantries, and operator instructions.
- If you cannot determine analyst vs manager, use "Unknown Analyst" / "Unknown Manager".
- Return ALL pairs in the order they appear in the transcript.
"""


class QAPair(BaseModel):
    analyst: str = Field(description="Analyst name and affiliation if visible")
    question: str = Field(description="Full text of the analyst's question")
    manager: str = Field(description="Manager name and title if visible")
    response: str = Field(description="Full text of the manager's response")


class ParsedQA(BaseModel):
    pairs: list[QAPair] = Field(description="Ordered list of question-response pairs from the Q&A session")


def parse_qa_pairs(transcript: str, llm: ChatOpenAI) -> list[QAPair]:
    """Use LLM to parse raw Q&A transcript into structured pairs."""
    if not transcript.strip():
        return []
    structured = llm.with_structured_output(ParsedQA)
    result = structured.invoke([
        {"role": "system", "content": PARSER_SYSTEM},
        {"role": "user", "content": f"Q&A Transcript:\n\n{transcript}"},
    ])
    return result.pairs


# =============================================================================
# Embedding + cosine similarity
# =============================================================================

def embed_texts(texts: list[str], embedder: OpenAIEmbeddings) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1))
    vecs = embedder.embed_documents(texts)
    return np.asarray(vecs, dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# =============================================================================
# Topic-shifting computation — paper §3.2
# =============================================================================

def compute_topic_shifting(
    pairs: list[QAPair],
    embedder: OpenAIEmbeddings,
) -> dict:
    """Compute topic-shifting for each Q-A pair and the call-level average.

    topic_shift_i = 1 − cos(embed(Q_i), embed(A_i))
    Topic_shifting = (1/N) Σ topic_shift_i

    Paper §3.2: "We measure managerial topic-shifting at the question-response
    pairwise level as 1 − Cos(θ_{Q,A})"
    """
    if not pairs:
        return {
            "call_score": None,
            "warning": "No Q-A pairs found",
            "per_pair": [],
        }

    questions = [p.question for p in pairs]
    responses = [p.response for p in pairs]

    q_emb = embed_texts(questions, embedder)
    r_emb = embed_texts(responses, embedder)

    per_pair = []
    for i, pair in enumerate(pairs):
        cos_sim = cosine_similarity(q_emb[i], r_emb[i])
        shift = 1.0 - cos_sim

        per_pair.append({
            "index": i + 1,
            "analyst": pair.analyst,
            "question_preview": pair.question[:200] + ("..." if len(pair.question) > 200 else ""),
            "question_full": pair.question,
            "manager": pair.manager,
            "response_preview": pair.response[:200] + ("..." if len(pair.response) > 200 else ""),
            "response_full": pair.response,
            "cosine_similarity": cos_sim,
            "topic_shift": shift,
            "shift_level": (
                "high" if shift > 0.35
                else "medium" if shift > 0.20
                else "low"
            ),
        })

    shifts = [p["topic_shift"] for p in per_pair]
    call_score = float(np.mean(shifts))

    n_high = sum(1 for p in per_pair if p["shift_level"] == "high")
    n_med = sum(1 for p in per_pair if p["shift_level"] == "medium")
    n_low = sum(1 for p in per_pair if p["shift_level"] == "low")

    return {
        "call_score": call_score,
        "n_pairs": len(per_pair),
        "n_high": n_high,
        "n_medium": n_med,
        "n_low": n_low,
        "std": float(np.std(shifts)),
        "max_shift": float(np.max(shifts)),
        "min_shift": float(np.min(shifts)),
        "per_pair": per_pair,
    }


# =============================================================================
# Interpretation — maps score to paper's findings
# =============================================================================

def interpret_score(score: float) -> tuple[str, str]:
    """Map call-level topic-shifting score to narrative.

    Paper findings (§4-5):
    - Mean topic-shifting = 0.669 (SD 0.105) using LDA cosine distance
    - Embedding-based scores will have a DIFFERENT scale (typically lower
      because embeddings capture more semantic similarity than LDA topic vectors)
    - Positively associated with firm performance (proactive disclosure)
    - +1 SD in topic-shifting → +10.7% ERC increase
    - Higher when: better performance, powerful CEOs, weak info environment
    - Lower when: All-Star analysts, high question specificity
    """
    if score < 0.15:
        return (
            "🟢 Very low topic-shifting",
            "Manager responds very on-topic to analyst questions. "
            "Low narrative control — answers stay within question scope. "
            "Paper finds this pattern when analysts are All-Stars or questions "
            "are highly specific.",
        )
    if score < 0.25:
        return (
            "🟢 Low topic-shifting",
            "Mostly direct responses with minor tangents. "
            "Consistent with firms where information environment is strong "
            "(many analysts, regular guidance) — less need to shift.",
        )
    if score < 0.35:
        return (
            "🟡 Moderate topic-shifting",
            "Manager occasionally steers away from analyst questions. "
            "Could reflect proactive disclosure (contextualizing performance) "
            "OR mild evasion — check per-pair breakdown for which pairs shift most.",
        )
    if score < 0.45:
        return (
            "🟠 Elevated topic-shifting",
            "Significant narrative control. Paper associates this level with "
            "powerful CEOs and firms with better current/future performance. "
            "But also check if specific high-shift pairs look evasive.",
        )
    return (
        "🔴 High topic-shifting",
        "Manager substantially redirects discussion away from analyst questions. "
        "Paper: positively associated with ERC (+10.7% per SD), suggesting markets "
        "view this as *proactive disclosure*. However, if combined with many non-answers, "
        "could signal obfuscation. Examine the highest-shift pairs.",
    )
