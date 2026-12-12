# Benchmark analysis

Numbers are in [benchmark_results.md](benchmark_results.md) (embedder `all-MiniLM-L6-v2`, 21 questions, 24 chunks, Windows, Python 3.14). Timings vary by machine; treat them as relative.

## Retrieval quality

- **All three modes scored Recall@1 = MRR = 1.00.** This does not show that they are equally good. It shows the evaluation set is too easy: the corpus is only 24 chunks and the questions reuse the vocabulary of the notes, so even plain BM25 finds the right page.
- With the offline `hashing` embedder (word overlap only) the picture is different: BM25 1.00, vector 0.86 Recall@1, hybrid 0.95. Hybrid recovered most of what weak vectors lost, which is the case for combining the two rankings.
- To separate the modes properly, the set needs paraphrased questions (little shared vocabulary), a larger corpus, and distractor documents. That is the main next step for the evaluation.

## Speed of the vector store

- The custom store returns the **same top-10 as FAISS `IndexFlatIP`** (agreement 1.00 at every size), so it is correct.
- It is **roughly 5x to 10x slower** than FAISS across the sizes tested (for example 157 ms vs 14 ms at 50,000 vectors in the run recorded in the results file). Both are O(n·d); FAISS wins on constant factors (SIMD, no Python loop). Our top-k step iterates over every score in Python to feed the heap, which dominates at large n. Absolute timings vary noticeably between runs on a laptop, so compare the ratio, not the exact milliseconds.
- For small personal corpora (thousands of chunks) the difference is a few milliseconds. For millions of chunks, an approximate index (HNSW/IVF) is the right tool, as noted in the README.

## Where the time goes in a hybrid query

- BM25 takes ~0.2 ms (it only touches the postings of the query terms).
- Hybrid/vector queries take ~40-50 ms here, almost all of it **embedding the query** with the transformer, not searching. This is why the LRU cache matters: a repeated question skips both steps.
