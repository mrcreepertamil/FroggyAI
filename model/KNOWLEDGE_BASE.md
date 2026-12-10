# Curated knowledge retrieval

FroggyAI's inference API can answer from a small curated knowledge file without
retraining FCT. This is retrieval, not model learning: answers are copied from
reviewed entries when the user's question has a sufficiently strong keyword
match. If no entry matches confidently, normal FCT generation and its existing
response guard are used.

## Add knowledge

Edit `model/knowledge.json`. It must be a JSON array of entries:

```json
[
  {
    "title": "FroggyAI model",
    "keywords": ["FCT", "FroggyAI", "model", "byte tokenizer"],
    "answer": "FCT is the language model developed for FroggyAI."
  }
]
```

- Keep answers accurate, short, and reviewed.
- Add several useful keywords and common ways someone might ask about the topic.
- Use only information you have permission to publish.
- Do not put passwords, API tokens, private chats, or personal records here.
- The current retrieval is keyword-based; it is not semantic search and can miss
  paraphrases. A confident match returns the curated answer directly.
- The API health endpoint reports how many entries were loaded. Restart/redeploy
  the service after changing the file.

The default file contains two small examples. Add domain knowledge relevant to
your app rather than treating those examples as a complete knowledge base.
