# Embeddings and Vector Search

An embedding maps text to a list of numbers so that similar meanings end up close together. Classic sparse embeddings such as TF-IDF weight each term by how frequent it is in a document and how rare it is across the corpus. Modern dense embeddings are learned by neural networks and capture synonyms and paraphrases.

Cosine similarity measures the angle between two vectors. A score near one means the vectors point the same way and the texts are closely related, while a score near zero means they share little. Vector databases accelerate nearest-neighbour search with approximate indexes so retrieval stays fast over millions of chunks.

Hybrid search combines keyword matching with dense vectors, then merges the rankings, which often beats either method alone on real questions.
