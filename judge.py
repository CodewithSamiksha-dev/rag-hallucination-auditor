import json
import os
import re
from pathlib import Path
from pydantic import BaseModel, Field


class JudgeScore(BaseModel):
    faithfulness: int = Field(..., ge=1, le=5)
    relevance: int = Field(..., ge=1, le=5)
    unsupported_claims: list[str]
    verdict: str


STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "to", "for", "of",
    "on", "in", "and", "or", "with", "has", "have", "can", "all", "users"
}


def tokenize_content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def simulate_judge(case: dict) -> JudgeScore:
    context_words = tokenize_content_words(case["context"])
    question_words = tokenize_content_words(case["question"])
    answer_words = tokenize_content_words(case["answer"])

    sentences = [s.strip() for s in re.split(r"[.!?]+", case["answer"]) if s.strip()]
    unsupported: list[str] = []

    for sent in sentences:
        sent_words = tokenize_content_words(sent)
        if not sent_words:
            continue
        overlap = len(sent_words & context_words) / len(sent_words)
        if overlap < 0.45:
            unsupported.append(sent)

    if not unsupported:
        faithfulness = 5
        verdict = "GROUNDED"
    elif len(unsupported) < len(sentences):
        faithfulness = 3
        verdict = "PARTIALLY_GROUNDED"
    else:
        faithfulness = 1
        verdict = "HALLUCINATED"

    q_overlap = len(answer_words & question_words) / max(len(question_words), 1)
    relevance = 5 if q_overlap >= 0.35 else 3

    return JudgeScore(
        faithfulness=faithfulness,
        relevance=relevance,
        unsupported_claims=unsupported,
        verdict=verdict,
    )


def evaluate_case(case: dict) -> JudgeScore:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return simulate_judge(case)

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    prompt = (
        "Evaluate the Answer strictly against the Context.\n"
        f"Question: {case['question']}\n"
        f"Context: {case['context']}\n"
        f"Answer: {case['answer']}"
    )
    resp = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0,
        response_format=JudgeScore,
        messages=[
            {"role": "system", "content": "You are a strict RAG groundedness auditor."},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.parsed


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    cases = json.loads((base_dir / "datasets" / "rag_eval_cases.json").read_text(encoding="utf-8"))
    for idx, case in enumerate(cases, start=1):
        score = evaluate_case(case)
        print(f"--- Case {idx} ---")
        print(score.model_dump_json(indent=2))