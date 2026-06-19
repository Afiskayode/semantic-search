# Simple Semantic Search with FAISS and Sentence Transformers

This project shows how to build a basic semantic search engine. It changes text into numbers called embeddings. Then, it uses Facebook AI Similarity Search (FAISS) to find the best match for your search query.

## What it Does

1. **Creates Data**: It starts with a small list of sentences about space, baking, and AI.
2. **Makes Embeddings**: It uses a smart AI model to turn sentences into vectors (lists of numbers).
3. **Normalizes Vectors**: It adjusts the numbers so it can look for matching angles (cosine similarity).
4. **Searches Fast**: It looks through the index to find the top 2 best answers for your question.

## Tools Needed

You need Python installed. Run this command to install the required libraries:

```bash
pip install faiss-cpu numpy sentence-transformers
```

*Note: If you have a special graphics card, you can use `faiss-gpu` instead.*

## How to Run the Code

1. Save your Python code in a file named `search.py`.
2. Open your terminal or command prompt.
3. Run this command:

```bash
python search.py
```

## What the Output Looks Like

When you run the code, it will search for: *"Tell me how to bake a dessert with chocolate chips."* 

It will print the top two matches:

```text
Query: Tell me how to bake a dessert with chocolate chips.

Top 2 Results:
Result 1 (Score: 0.8142)
Document: Baking chocolate chip cookies requires flour, butter, sugar, chocolate chips, and baking soda.

Result 2 (Score: 0.6974)
Document: A good recipe for chocolate chip cookies is to mix wet ingredients first, then add dry ones, and bake at 350F.
```
