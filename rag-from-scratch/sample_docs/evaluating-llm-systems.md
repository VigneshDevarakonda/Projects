# Evaluating LLM Systems

Evaluation turns opinions about an AI system into measurements. For retrieval, recall at k checks whether the correct passage appears in the top k results. For answers, faithfulness checks whether every claim is supported by the retrieved evidence, and citation accuracy checks whether the cited source actually contains the claim.

A good eval set includes questions the system should refuse, such as topics absent from the corpus. Refusing out-of-corpus questions is a feature, not a failure, because a confident invented answer is worse than an honest refusal.

Regression tests should run on every change so that improving one behaviour does not silently break another.
