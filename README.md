# RAG Strategy Evaluator

A tool that measures which retrieval strategy actually works for a given set of documents.

Given a folder of documents and a test set of questions with known answer locations, it runs several retrieval strategies (chunk sizes, keyword, semantic, hybrid, agentic), scores each with deterministic metrics first (recall at a fixed text budget, recall@k, MRR), and produces a ranked table plus the winning configuration.

Built in Marina Wyss's Launchpad Build Cohort (Oct–Nov 2026). AutoRAG exists and does something similar; this is a from-scratch harness and a comparison study, not a competing product.

## Status

Week 1 — building the test set and the grading rules. No retrieval code yet.
