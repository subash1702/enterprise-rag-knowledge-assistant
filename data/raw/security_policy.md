# Security Policy

The assistant must cite internal sources, store conversation lineage, and avoid unsupported claims. Similarity threshold cutoffs are required. When retrieved context is weak, the assistant must say that evidence is insufficient.

MongoDB stores session turns, retrieved context snippets, metadata filters, and generated answers. Redis stores short-lived cached responses for repeated questions.
