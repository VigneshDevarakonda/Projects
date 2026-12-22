# RAG Evaluation Report

**Score: 44/50**  ·  config: chunk_size=60, top_k=3, refuse_threshold=0.08

| Metric | Value |
|---|---|
| Exact match | 0.867 |
| Token F1 | 0.935 |
| Recall@3 | 1.000 |
| MRR | 1.000 |
| Citation accuracy | 1.000 |
| Refusal accuracy | 0.400 |
| False refusals | 0 |

## Failure analysis (worst first)

### q46: What is the CEO's home address for AuroraDB?
- Expected (None): (refuse)
- Got (cited aurora-db): AuroraDB uses the PebbleTree storage engine by default.
- F1=0.000 RR=0.000 refused=False retrieved=['aurora-db', 'fern-ml']

### q47: How much revenue did Nimbus earn last quarter?
- Expected (None): (refuse)
- Got (cited nimbus-deploy): The maximum Nimbus build time is twenty minutes.
- F1=0.000 RR=0.000 refused=False retrieved=['nimbus-deploy', 'sable-auth', 'aurora-db']

### q49: Which private API key should I use for Sable Auth production?
- Expected (None): (refuse)
- Got (cited sable-auth): Sable Auth issues signed JWT access tokens.
- F1=0.000 RR=0.000 refused=False retrieved=['sable-auth', 'orbit-cache']

### q44: How does Willow Forms prevent duplicate submissions?
- Expected (willow-forms): Willow Forms prevents duplicates with a signed submission token.
- Got (cited willow-forms): The Willow Forms free plan includes 100 responses per month.
- F1=0.210 RR=1.000 refused=False retrieved=['willow-forms', 'aurora-db']

### q30: Which image formats does Pixel Pipeline accept?
- Expected (pixel-pipeline): Pixel Pipeline accepts JPEG, PNG, WebP, and AVIF images.
- Got (cited pixel-pipeline): The Pixel Pipeline maximum image dimension is 8000 pixels.
- F1=0.222 RR=1.000 refused=False retrieved=['pixel-pipeline', 'aurora-db']

### q43: Which export formats does Willow Forms offer?
- Expected (willow-forms): Willow Forms exports responses as CSV and XLSX files.
- Got (cited willow-forms): The Willow Forms free plan includes 100 responses per month.
- F1=0.316 RR=1.000 refused=False retrieved=['willow-forms', 'aurora-db']
