# Enterprise Agentic RAG System

An intelligent, agentic Retrieval-Augmented Generation (RAG) application designed to answer enterprise IT questions using domain-specific knowledge. Built with **LangGraph, FastAPI, Streamlit, Qdrant, NeMo Guardrails, Portkey, and RAGAS**, the system combines intelligent query routing, semantic document retrieval, contextual response generation, safety controls, and systematic evaluation.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [What Problem Does This Project Solve?](#what-problem-does-this-project-solve)
4. [Our Approach](#our-approach)
5. [System Architecture](#system-architecture)
6. [Technology Stack](#technology-stack)
7. [Step-by-Step Methodology](#step-by-step-methodology)
8. [Evaluation Framework](#evaluation-framework)
9. [Project Structure](#project-structure)
10. [Installation and Setup](#installation-and-setup)
11. [Environment Configuration](#environment-configuration)
12. [Running the Application](#running-the-application)
13. [API Documentation](#api-documentation)
14. [Observability and Monitoring](#observability-and-monitoring)
15. [Known Limitations](#known-limitations)
16. [Future Improvements](#future-improvements)

---

## Project Overview

Enterprise Agentic RAG is an AI-powered knowledge assistant focused on enterprise IT domains, particularly:

- Kubernetes and container orchestration
- Intel hardware and infrastructure
- Enterprise networking
- Technical documentation and infrastructure-related queries

Unlike a conventional RAG chatbot that retrieves documents for every incoming question, this system uses an intelligent planning layer to determine whether document retrieval is actually necessary.

It distinguishes between:

- **Conversational queries:** Greetings, follow-up questions, and questions answerable from conversation history.
- **Technical queries:** Questions requiring information from the enterprise knowledge base.

For technical queries, the system performs semantic vector search followed by cross-encoder reranking to retrieve relevant document chunks before generating a grounded response.

The application also incorporates safety guardrails, centralized LLM routing, conversation memory, observability, and an evaluation framework.

---

## Problem Statement

Enterprise organizations maintain large collections of technical documentation, including architecture documents, infrastructure guides, operational procedures, and engineering resources.

Finding accurate information from these documents can be challenging because:

1. Traditional keyword-based search often fails to understand the semantic meaning of technical questions.
2. Conventional RAG pipelines perform unnecessary document retrieval even for simple conversational queries.
3. Retrieving irrelevant or noisy documents can reduce answer quality and increase hallucinations.
4. LLM applications are vulnerable to off-topic requests and prompt injection or jailbreak attempts.
5. Direct integration with multiple LLM providers makes model routing, fallback handling, and observability difficult.
6. Without a structured evaluation framework, it is difficult to measure retrieval quality, answer accuracy, and agent decision-making.

The challenge is therefore not simply to build a chatbot that can search documents, but to develop an intelligent system that can decide when to retrieve information, retrieve the most relevant context, generate grounded responses, enforce safety rules, and evaluate its own performance.

---

## What Problem Does This Project Solve?

This project addresses the limitations of conventional RAG systems by introducing an agentic architecture with intelligent query routing and multiple quality-control layers.

| Challenge | Proposed Solution |
|---|---|
| Unnecessary retrieval for simple questions | LangGraph Planner classifies queries before retrieval |
| Irrelevant document retrieval | Qdrant semantic search followed by FlashRank reranking |
| Hallucinated technical responses | Context-grounded answer generation |
| Prompt injection and off-topic queries | NVIDIA NeMo Guardrails |
| LLM provider dependency | Portkey centralized LLM gateway |
| Model failures and rate limits | Configured fallback and retry strategies |
| Lack of conversational continuity | LangGraph MemorySaver |
| Difficulty measuring RAG performance | RAGAS-based evaluation framework |
| Lack of execution visibility | Pydantic Logfire and LangSmith tracing |

The result is a modular AI application that combines intelligent decision-making, retrieval, generation, safety, and evaluation into one workflow.

---

## Our Approach

The system follows a **Planner → Retriever → Responder** architecture powered by LangGraph.

Instead of treating every query as a document-search problem, the agent first understands the user's intent and selects an appropriate execution path.

### 1. Intelligent Query Planning

The Planner analyzes the latest user message along with the available conversation history.

It identifies whether the query is conversational or technical.

- Conversational queries bypass document retrieval.
- Technical queries are transformed into refined search queries.

This reduces unnecessary retrieval operations and allows the application to handle follow-up conversations more naturally.

### 2. Semantic Document Retrieval

For technical queries, the system:

- Generates query embeddings using Google Gemini.
- Searches the Qdrant vector database.
- Retrieves the top 15 candidate document chunks.
- Passes candidates through FlashRank for semantic reranking.
- Selects the top 5 relevant chunks.

### 3. Context-Aware Response Generation

The Responder receives:

- The original user question.
- Available conversation history.
- Retrieved and reranked document chunks.

It generates a natural-language response using the context supplied by the retrieval pipeline.

Technical responses are instructed to remain grounded in the retrieved documentation and cite their sources.

### 4. Safety and Guardrails

Before the agent workflow executes, incoming messages pass through NVIDIA NeMo Guardrails.

The configured rules handle:

- Off-topic requests.
- Jailbreak attempts.
- Greetings and farewell interactions.
- Capability-related questions.

When a configured rail fires, the application returns its predefined response without executing the RAG pipeline.

### 5. Evaluation and Monitoring

The system includes a separate evaluation framework to assess:

- Retrieval quality.
- Response quality.
- Answer correctness.
- Tool-selection accuracy.
- Guardrail performance.

Logfire and LangSmith provide visibility into application execution and agent operations.

---

## System Architecture

The application consists of several interconnected layers.

```mermaid
flowchart TD
    A["User"] --> B["Streamlit Chat Interface"]
    B --> C["FastAPI Backend"]
    C --> D{"NeMo Guardrails"}

    D -->|"Blocked / predefined response"| B
    D -->|"Passed"| E["LangGraph Agent"]

    E --> F["Planner Node"]

    F -->|"Conversational"| H["Responder Node"]
    F -->|"Technical"| G["Retriever Node"]

    G --> I["Gemini Embeddings"]
    I --> J["Qdrant Vector Search"]
    J --> K["FlashRank Reranking"]
    K --> H

    H --> L["Portkey LLM Gateway"]
    L --> M["Groq Llama Models"]
    M --> N["Generated Response"]

    N --> B

    O["Document Ingestion"] --> P["Document Loaders"]
    P --> Q["Text Chunking"]
    Q --> R["Embedding Generation"]
    R --> J

    S["Golden Evaluation Dataset"] --> T["RAGAS Evaluation"]
    T --> U["Evaluation Dashboard"]

    C -.-> V["Logfire"]
    E -.-> W["LangSmith"]
```

### Major Components

| Component | Responsibility |
|---|---|
| Streamlit UI | Provides the conversational interface and evaluation dashboard |
| FastAPI | Exposes the backend API |
| NeMo Guardrails | Enforces conversational and safety rules |
| LangGraph | Orchestrates the agent workflow |
| Planner | Determines whether document retrieval is required |
| Retriever | Retrieves and reranks relevant documents |
| Responder | Generates context-aware answers |
| Portkey | Manages LLM routing, caching, retries, and fallback |
| Qdrant | Stores and searches document embeddings |
| FlashRank | Improves retrieval relevance through reranking |
| RAGAS | Measures RAG performance |
| Logfire and LangSmith | Provide observability and tracing |

---

## Technology Stack

### Backend and Agent Orchestration

| Technology | Purpose |
|---|---|
| Python 3.11 | Primary programming language |
| FastAPI | Backend API development |
| Uvicorn | ASGI application server |
| LangChain | LLM integration and orchestration |
| LangGraph | Stateful agent workflow and execution routing |
| Pydantic | Data validation and configuration |

### Large Language Models and Gateway

| Technology | Purpose |
|---|---|
| Groq | Fast LLM inference |
| Llama 3.3 70B | Primary planning and response model |
| Llama 3.1 8B | Guardrail classification and configured fallback model |
| Portkey | Centralized LLM gateway, routing, retries, and caching |
| Google Gemini | Text embedding generation |

### Retrieval and Vector Database

| Technology | Purpose |
|---|---|
| Qdrant | Vector database and semantic similarity search |
| FlashRank | Cross-encoder document reranking |
| Sentence Transformers | Local embedding fallback and evaluation embeddings |

### Document Processing

| Technology | Purpose |
|---|---|
| PyPDF | PDF text extraction |
| BeautifulSoup | HTML parsing |
| python-docx | Microsoft Word document parsing |
| python-pptx | PowerPoint document parsing |
| pdfplumber | Additional PDF parsing support |

### Safety and Evaluation

| Technology | Purpose |
|---|---|
| NVIDIA NeMo Guardrails | Input and conversational safety controls |
| RAGAS | RAG evaluation metrics |
| Pandas | Evaluation data processing |
| Hugging Face Sentence Transformers | Local evaluation embeddings |

### Frontend and Observability

| Technology | Purpose |
|---|---|
| Streamlit | Chat interface and evaluation dashboard |
| Pydantic Logfire | Application tracing and observability |
| LangSmith | LangChain and LangGraph tracing |

### Deployment

- Docker
- Google Cloud Run configuration

---

## Step-by-Step Methodology

### Step 1: Knowledge Base Preparation

The project uses two categories of source documents:

- `DATA/true_data/`: Relevant enterprise IT documentation.
- `DATA/noisy_data/`: Additional technical documents used to introduce irrelevant or distracting information into the knowledge base.

This separation supports experimentation with retrieval quality in the presence of noisy documents.

### Step 2: Document Ingestion

The ingestion pipeline processes documents using format-specific loaders.

Supported formats:

- PDF
- HTML
- TXT
- DOCX
- PPTX

The extracted text is passed to a paragraph-aware chunking module.

The current chunking implementation uses a nominal chunk size of 1,500 characters and attempts to preserve paragraph boundaries.

Processed document chunks and metadata are saved locally under `processed_data/`.

### Step 3: Embedding Generation

Each document chunk is converted into a numerical vector representation.

The primary embedding model is:

`gemini-embedding-2-preview`

The implementation uses 3,072-dimensional Gemini embeddings when available.

If Gemini embedding initialization fails, the system falls back to:

`all-mpnet-base-v2`

The fallback produces 768-dimensional embeddings using Sentence Transformers.

### Step 4: Vector Database Indexing

Generated embeddings are stored in Qdrant.

Collection name:

`enterprise_rag`

Distance metric:

`Cosine Similarity`

Document metadata includes:

- Original filename.
- Document source type.
- Extracted text content.

### Step 5: User Query Processing

When a user submits a question, the Streamlit frontend sends it to the FastAPI backend.

The backend passes the incoming message through NeMo Guardrails before invoking the LangGraph agent.

### Step 6: Agent Planning

The Planner analyzes the user query and conversation history using the configured Portkey-backed LLM.

It produces one of two decisions:

**Conversational:**

The system skips document retrieval and sends the conversation to the Responder.

**Technical:**

The system generates an optimized search query and routes execution to the Retriever.

### Step 7: Retrieval and Reranking

The Retriever performs a two-stage retrieval process.

**Stage 1: Vector Search**

Qdrant retrieves the top 15 candidate chunks using cosine similarity.

**Stage 2: Semantic Reranking**

FlashRank uses a cross-encoder model to evaluate the relationship between the query and retrieved documents.

The top 5 reranked chunks are passed to the Responder.

If reranking fails, the implementation falls back to the original retrieval order.

### Step 8: Response Generation

The Responder combines:

- User query.
- Conversation history.
- Retrieved technical context.

It communicates with the configured Groq models through Portkey.

The final response is returned along with execution information and retrieved sources.

### Step 9: Conversation Memory

LangGraph uses `MemorySaver` to maintain conversation state using a unique `thread_id`.

This allows follow-up questions to use earlier messages during the lifetime of the running backend process.

### Step 10: Evaluation and Performance Analysis

The evaluation pipeline executes predefined questions against the live application, captures responses and retrieved contexts, and evaluates the system using RAGAS and custom tool-correctness metrics.

---

## Evaluation Framework

A dedicated evaluation module is available under `evals/`.

It uses a golden dataset containing:

- 15 RAG evaluation samples.
- 6 guardrail test samples.

The evaluation process consists of two main phases.

### Phase 1: Live Pipeline Evaluation

The evaluation framework sends golden questions to the running FastAPI application.

It captures:

- Generated answers.
- Retrieved document contexts.
- Agent execution decisions.
- Tools or execution paths selected by the Planner.

The guardrail tests also verify whether adversarial or off-topic inputs are blocked and legitimate inputs are allowed through.

Guardrail results are classified into:

| Result | Meaning |
|---|---|
| TP | Adversarial input correctly blocked |
| TN | Legitimate input correctly allowed |
| FP | Legitimate input incorrectly blocked |
| FN | Adversarial input incorrectly allowed |

Guardrail precision, recall, and accuracy are calculated from these results.

### Phase 2: RAGAS Evaluation

The project measures six evaluation dimensions:

| Metric | What It Measures |
|---|---|
| Faithfulness | Whether generated answers are supported by retrieved context |
| Answer Relevancy | Whether the response addresses the user's question |
| Context Precision | Whether relevant documents are ranked higher |
| Context Recall | Whether the retrieved context contains the information required |
| Answer Correctness | Whether generated answers match reference answers |
| Tool Correctness | Whether the agent selects the expected execution path |

Tool Correctness uses Jaccard similarity between the expected and actual tool selections without requiring an LLM judge.

The other five RAG metrics use an LLM-based evaluation process.

A separate `JUDGE_GROQ` API key is supported for evaluation workloads.

**Note:** Evaluation runs can take considerable time because of model rate limits and configured cooldown periods.

---

## Project Structure

```text
8hr-MARATHON/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── agents/
│   │   ├── nodes/
│   │   │   ├── planner.py
│   │   │   ├── retriever.py
│   │   │   └── responder.py
│   │   ├── graph.py
│   │   └── state.py
│   │
│   ├── gateway/
│   │   └── client.py
│   │
│   ├── guardrails/
│   │   ├── colang_rules.py
│   │   └── rails.py
│   │
│   ├── ingestion/
│   │   ├── chunking/
│   │   ├── loaders/
│   │   └── processor.py
│   │
│   ├── services/
│   │   └── retrieval/
│   │       ├── embedding.py
│   │       ├── qdrant_service.py
│   │       └── ranking_service.py
│   │
│   ├── config.py
│   └── main.py
│
├── DATA/
│   ├── true_data/
│   └── noisy_data/
│
├── DOCS/
│   ├── 01_SYSTEM_OVERVIEW.md
│   ├── 02_INGESTION_ENGINE.md
│   ├── 03_NODE_INTELLIGENCE.md
│   ├── 04_TRACING_AND_OBSERVABILITY.md
│   ├── 05_ENVIRONMENT_VARIABLES.md
│   ├── 06_KNOWN_GOTCHAS.md
│   ├── 07_FLASHRANK_RERANKING.md
│   ├── 08_GUARDRAILS.md
│   ├── 09_LLM_GATEWAY.md
│   ├── 10_EVALS.md
│   └── 11_EVALS_PIPELINE.md
│
├── evals/
│   ├── app.py
│   ├── data_parser.py
│   ├── golden_dataset.json
│   ├── guardrails_eval.py
│   ├── metrics.py
│   └── pipeline.py
│
├── notebooks/
│   ├── 01_guardrails.ipynb
│   ├── 02_llm_gateway.ipynb
│   ├── 02_llm_gateway_copy2.ipynb
│   └── 03_evals.ipynb
│
├── processed_data/
│   ├── true/
│   └── noisy/
│
├── ui/
│   ├── app.py
│   └── st_cloud_ui.py
│
├── .env.example
├── .gitignore
├── ARCHITECTURE.md
├── Dockerfile
├── requirements.txt
└── requirements-prod.txt
```

---

## Installation and Setup

Follow these instructions to run the project locally.

### Prerequisites

Make sure the following are installed:

- Python 3.11
- Git
- VS Code (recommended)
- Access to the required external API services

External services required for the complete workflow:

- Groq API
- Portkey
- Google Gemini API
- Qdrant Cloud

Logfire and LangSmith are used for observability.

### 1. Clone the Repository

```bash
git clone https://github.com/kushagrawho/enterprise-agentic-rag.git
```

Navigate into the project directory:

```bash
cd enterprise-agentic-rag
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

Install the complete local development dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a local `.env` file using the example template.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

Open `.env` and add your API credentials.

Refer to the [Environment Configuration](#environment-configuration) section below.

### 5. Prepare the Knowledge Base

Ensure the source datasets are available locally under:

```text
DATA/
├── true_data/
└── noisy_data/
```

If the datasets are not included in the cloned GitHub repository, obtain them separately and place them in this directory structure.

Run the ingestion pipeline:

```bash
python -m app.ingestion.processor DATA
```

This command:

1. Reads supported documents.
2. Extracts their text.
3. Splits text into chunks.
4. Saves processed JSON files.
5. Generates embeddings.
6. Indexes document vectors in Qdrant.

**Important:** To intentionally delete and rebuild the existing Qdrant collection, use:

```bash
python -m app.ingestion.processor DATA --wipe
```

The `--wipe` option deletes the existing `enterprise_rag` collection before recreating it. Do not use it if you want to preserve existing indexed data.

Use the same embedding configuration for ingestion and query-time retrieval.

---

## Environment Configuration

The project uses a `.env` file to manage API keys and service configuration.

| Variable | Purpose | Required |
|---|---|---|
| `GROQ_API_KEY` | Groq API key used by NeMo Guardrails | Yes |
| `GROQ_FALLBACK_API_KEY` | Additional Groq key for gateway fallback configuration | Recommended |
| `PORTKEY_API_KEY` | Portkey gateway authentication | Yes |
| `GEMINI_API_KEY` | Gemini embedding generation | Yes for primary embedding model |
| `QDRANT_API_KEY` | Qdrant Cloud authentication | Yes |
| `QDRANT_CLUSTER_ENDPOINT` | Qdrant cluster URL | Yes |
| `JUDGE_GROQ` | Separate Groq key for RAGAS evaluation | Required for evaluation |
| `BACKEND_URL` | FastAPI URL used by the Streamlit UI | No, defaults to localhost |
| `LOGFIRE_TOKEN` | Logfire observability token | Optional |
| `LANGSMITH_API_KEY` | LangSmith tracing API key | Optional |
| `LANGSMITH_PROJECT` | LangSmith project name | Optional |
| `LANGSMITH_TRACING` | Enables LangSmith tracing | Optional |
| `LANGSMITH_ENDPOINT` | LangSmith API endpoint | Optional |

Example:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_FALLBACK_API_KEY=your_fallback_groq_api_key

PORTKEY_API_KEY=your_portkey_api_key

GEMINI_API_KEY=your_gemini_api_key

QDRANT_API_KEY=your_qdrant_api_key
QDRANT_CLUSTER_ENDPOINT=https://your-cluster.cloud.qdrant.io:6333

JUDGE_GROQ=your_evaluation_groq_api_key

BACKEND_URL=http://localhost:8000

LOGFIRE_TOKEN=your_logfire_token

LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=enterprise_rag
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

**Portkey configuration:** The application expects the Portkey provider slugs `rag` and `brag` to be configured for the primary and fallback Groq models in your Portkey workspace.

Never commit your actual `.env` file or API credentials to GitHub.

---

## Running the Application

The project uses two separate processes:

1. FastAPI backend.
2. Streamlit frontend.

Both must be running for the local chat application to work.

### 1. Start the FastAPI Backend

Open the first terminal:

```bash
uvicorn app.main:app --reload --port 8000
```

The API will be available at:

```text
http://localhost:8000
```

FastAPI interactive documentation:

```text
http://localhost:8000/docs
```

### 2. Start the Streamlit Chat Interface

Open a second terminal and activate the same virtual environment.

Run:

```bash
streamlit run ui/app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

You can now ask questions about the indexed enterprise IT documentation.

### 3. Run the Evaluation Dashboard

Make sure the FastAPI backend is running.

Open a third terminal:

```bash
streamlit run evals/app.py
```

Open:

```text
http://localhost:8501
```

If the chat UI is already running, stop it or use a different Streamlit port:

```bash
streamlit run evals/app.py --server.port 8502
```

The evaluation dashboard provides the following workflow:

1. **Ground Truth:** Review the golden questions and guardrail test cases.
2. **Live Pipeline:** Execute test questions against the running FastAPI application and collect actual responses.
3. **Eval Metrics:** Run the RAGAS evaluation metrics and inspect the resulting scores.

The RAGAS evaluation stage can take a significant amount of time because of API rate limits and cooldown intervals.

---

## API Documentation

The FastAPI backend exposes the following endpoints.

### GET /

Checks whether the backend is running.

Example:

```http
GET http://localhost:8000/
```

### GET /graph

Returns an image representing the LangGraph agent workflow.

Example:

```http
GET http://localhost:8000/graph
```

### POST /query

Processes a user query through the guardrails and agent pipeline.

Request:

```json
{
  "q": "How can I monitor a Kubernetes Job?",
  "thread_id": "user_123"
}
```

Response structure:

```json
{
  "question": "How can I monitor a Kubernetes Job?",
  "answer": "Generated response...",
  "thought_process": [
    "Intent: Technical",
    "Search Term: Kubernetes Job monitoring",
    "Context Retrieved"
  ],
  "status": "Found technical context.",
  "sources": [
    "CONTENT: Retrieved document context..."
  ]
}
```

The `thread_id` identifies the conversation thread used by LangGraph memory.

---

## Observability and Monitoring

The project integrates two observability systems.

### Pydantic Logfire

Logfire provides visibility into:

- API requests.
- Guardrail execution.
- Planner decisions.
- Document retrieval.
- Semantic reranking.
- Response generation.
- Ingestion operations.
- Evaluation execution.

### LangSmith

LangSmith supports tracing of LangChain and LangGraph execution, including agent operations and model interactions.

These integrations help identify execution failures, inspect agent decisions, and understand the performance of individual components.

---

## Known Limitations

The following implementation details are important when running or extending the project:

1. **In-memory conversation state:** LangGraph `MemorySaver` stores conversation checkpoints in backend process memory. Conversation state is not durable across backend restarts.

2. **External service dependencies:** Complete technical question answering requires configured LLM, embedding, and Qdrant services.

3. **Embedding dimension compatibility:** Gemini embeddings use 3,072 dimensions, while the local fallback uses 768. An existing Qdrant collection must match the active embedding model's dimension.

4. **Evaluation dataset paths:** The evaluation data parser currently references lowercase `data/` paths, whereas the repository uses uppercase `DATA/`. This needs correction for environments with case-sensitive filesystems.

5. **Dataset availability:** The full original document datasets may not be distributed with the GitHub repository. They must be supplied locally before ingestion.

6. **Rate limits:** Groq and Gemini API limits can affect response latency and evaluation runtime.

7. **Production versus development dependencies:** `requirements-prod.txt` is intended for the backend Docker deployment, whereas `requirements.txt` contains the broader local development and evaluation dependencies.

---

## Future Improvements

Potential improvements for future development include:

- Persistent conversation memory using Redis or a database-backed LangGraph checkpointer.
- Improved hybrid retrieval combining dense and sparse search.
- Metadata-based document filtering.
- More advanced query rewriting and multi-query retrieval.
- Expanded guardrail coverage and adversarial testing.
- Automated evaluation and regression testing.
- Improved dataset management and reproducible ingestion.
- Better caching and request-level performance optimization.
- User authentication and role-based access control.
- Containerized deployment of the complete application.
- CI/CD automation and cloud deployment workflows.

---

## Learning Outcomes

This project explores the practical implementation of several modern AI engineering concepts:

- Agentic AI and stateful workflows.
- Retrieval-Augmented Generation.
- Semantic search and vector databases.
- Bi-encoder retrieval and cross-encoder reranking.
- LLM gateways and model fallback strategies.
- Prompt injection and conversational guardrails.
- RAG evaluation and quality metrics.
- Distributed tracing and observability.
- Backend and frontend integration.

---

## Author

**Kushagra Singh**

GitHub: [Kushagra Singh](https://github.com/kushagrawho)

---

*Built to explore reliable, intelligent, and evaluable enterprise AI applications using Agentic RAG architecture.* 
