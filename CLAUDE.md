# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A step-by-step learning project for building a GPT-2 style language model from scratch using Python and PyTorch. This is a learning/reproduction project — not production-scale. The goal is understanding every layer of how GPT-style models work, implemented incrementally in small, readable code.

## Build & Run

**Language:** Python
**Core dependencies:** PyTorch, Jupyter Notebook (or plain scripts), lightweight tokenizer

No build system or package manager is configured yet. As the project grows:
- Run scripts: `python <script>.py`
- Run notebooks: `jupyter notebook <notebook>.ipynb`
- Install dependencies when added: `pip install torch`

All code should be CPU-friendly. Prefer tiny datasets, small models, and short training runs.

## Project Constraints

These constraints are central to the project and must be followed when generating or suggesting code:

- Start from fundamentals — do not jump to full transformer implementations
- Keep implementations short, explicit, and readable
- Use toy datasets before any larger corpus
- One major concept per step
- No optimization work until the basic model works correctly
- No distributed training, deployment, or scaling topics in early stages
- Do not rely on black-box library calls without showing the underlying tensor operations
- Every step must produce something concrete: a script, notebook, testable output, or written explanation
- At every step, the code should make clear: input shape, output shape, what transformation happened, and why

## Development Roadmap

The project follows this incremental order:

1. PyTorch basics (tensors, shapes, matmul, modules, gradients, optimization)
2. Tiny next-token prediction model (no attention)
3. Tokenization pipeline
4. Embeddings and positional encoding
5. Self-attention from scratch
6. Single transformer block
7. Multi-block GPT-style model
8. Training on tiny dataset
9. Comparison with GPT-2 architecture
10. Scaling topics (only after everything above is solid)

Do not skip ahead. Each step should be explainable in plain language before moving on.
When responding with substantial learning content, prefer saving the result into the appropriate `notes/step*.md` file rather than only replying in chat.
Each step note should include:
- the goal of the step
- the concepts covered
- small code examples
- a plain-language explanation
- a short summary of what was learned
