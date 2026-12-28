# RAG Hallucination Auditor

An evaluation utility for auditing Retrieval-Augmented Generation (RAG) answers against source context for groundedness (faithfulness), question relevance, and unsupported claims.

## Project Structure

- `datasets/rag_eval_cases.json` — Test cases with `question`, `context`, and `answer`
- `src/judge.py` — Pydantic scoring schema (`JudgeScore`) and evaluation runner
- `requirements.txt` — Python dependencies
- `.gitignore` — Excludes local environment and cache files

## Quick Start

```bash
pip install -r requirements.txt
python src/judge.py