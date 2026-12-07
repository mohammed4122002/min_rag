# Retrieval evaluation

The retrieval evaluation script measures the semantic search endpoint against human-labeled relevant chunk IDs. It does not judge whether an LLM answer is factually correct; answer-quality evaluation is a separate step.

## Dataset format

Create a UTF-8 JSONL file with one query per line:

```json
{"project_id":"projectA","query":"What is the document's cancellation policy?","relevant_chunk_ids":["65f000000000000000000001","65f000000000000000000002"]}
{"project_id":"projectA","query":"ما هي شروط الإلغاء؟","relevant_chunk_ids":["65f000000000000000000003"]}
```

Use chunk IDs returned by the search endpoint or obtained from the document's MongoDB chunks. Label every chunk that contains evidence needed to answer the query. Include Arabic and English queries, paraphrases, exact names/identifiers, and questions whose answer is absent from the corpus.

## Run from PowerShell

Start the API and ensure the target project has already been uploaded and indexed. Then run:

```powershell
cd src
python -m scripts.evaluate_retrieval --dataset .\evaluation\my_queries.jsonl --project-id projectA --top-k 5 --output .\evaluation\report.json
```

The report contains macro-averaged Recall@K, Precision@K, MRR@K, and nDCG@K plus the ranked chunk IDs for each query.

## Evaluation discipline

- Keep a fixed train/development/test split; do not tune on the held-out test set.
- Label relevant chunks independently of the retrieval model.
- Report Arabic and English metrics separately as well as combined.
- Re-run after changes to chunk size, cleaning, embedding model, or retrieval settings.
- Record model ID, vector dimensions, chunking parameters, and date with each report.
- Do not claim production retrieval quality until a representative labeled dataset has been evaluated.
