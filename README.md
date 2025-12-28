# RAG Project

Local development setup for a Retrieval-Augmented Generation (RAG) system using an event-driven architecture.

## Installation of dependencies

```bash
# install dependency
uv sync

# run backend
uv run uvicorn main:app

```

## To run inngest dev server

```bash

npx --ignore-scripts=false inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery

```

## Qdrant DB And Ollama setup

This project uses QdrantDB to store vector data and Docker for service management.
LLMs run locally using Ollama.

- Embedding model: `nomic-embed-text`
- Reasoning model: `saqada/llama-3.2-3b-instruct-4bit-mov:q4_k_m`

```bash
# start services
docker compose up -d

# pull the embedding
docker exec ollama ollama pull nomic-embed-text

# pull reasoning model
docker exec ollama ollama pull saqada/llama-3.2-3b-instruct-4bit-mov:q4_k_m

```

## The Streamlit

Streamlit is used for the ui development

```bash

uv run streamlit run streamlit_app.py

```
