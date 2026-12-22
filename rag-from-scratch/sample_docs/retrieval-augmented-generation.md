# Retrieval Augmented Generation

Retrieval augmented generation, or RAG, grounds a language model in external documents. Instead of answering purely from weights memorised during training, the system first retrieves relevant passages from a knowledge base and then conditions the answer on those passages. This reduces hallucination because the model can quote and cite real sources rather than inventing plausible text.

A typical RAG pipeline has five stages. Documents are loaded and split into chunks. Each chunk is embedded into a vector that captures its meaning or its important terms. The vectors are stored in an index. At question time the query is embedded the same way and the nearest chunks are retrieved. Finally an answer is composed from the retrieved evidence with citations.

Chunk size is a trade-off. Small chunks are precise but may lose context, while large chunks keep context but dilute relevance and waste prompt space. Overlap between neighbouring chunks protects ideas that fall across a boundary.
