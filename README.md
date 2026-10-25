# ContractRisk AI — Contract Intelligence & Risk Auditing Platform

[![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-2.0.25-red.svg)](https://www.sqlalchemy.org/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4.22-orange.svg)](https://www.trychroma.com/)
[![Tests Passing](https://img.shields.io/badge/tests-184%20passed-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**ContractRisk AI** is an enterprise-grade contract intelligence platform designed to ingest commercial legal agreements, classify contract types, audit risky clauses with deterministic evidence grounding, answer domain queries via Hybrid RAG, and perform side-by-side contract version comparisons.

Built for high precision, verifiable auditability, and CPU-friendly local execution, ContractRisk AI decouples textual evidence verification from legal risk severity, eliminates hallucinated citations, and surfaces multi-clause exposure interactions.

---

## 📑 Table of Contents

- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
  - [Phase 1: Reliability & Calibrated Risk Auditing](#phase-1-reliability--calibrated-risk-auditing)
  - [Phase 2: Hybrid RAG (Dense + BM25 + RRF)](#phase-2-hybrid-rag-dense--bm25--rrf)
  - [Phase 3: Contract Version Comparison](#phase-3-contract-version-comparison)
  - [Phase 4: Evaluation Benchmark Suite](#phase-4-evaluation-benchmark-suite)
- [Installation & Local Setup](#-installation--local-setup)
  - [Prerequisites](#prerequisites)
  - [1. Clone and Virtual Environment](#1-clone-and-virtual-environment)
  - [2. Environment Variables Configuration](#2-environment-variables-configuration)
  - [3. PostgreSQL Database Setup](#3-postgresql-database-setup)
- [Running the Application](#-running-the-application)
  - [Starting the FastAPI Backend](#starting-the-fastapi-backend)
  - [Starting the Web Frontend](#starting-the-web-frontend)
- [Interactive Demo Workflow (Portfolio Walkthrough)](#-interactive-demo-workflow-portfolio-walkthrough)
- [Testing & Benchmark Reproduction](#-testing--benchmark-reproduction)
  - [Unit & Integration Test Suites](#unit--integration-test-suites)
  - [Comprehensive Reliability Benchmark](#comprehensive-reliability-benchmark)
  - [Hybrid RAG Retrieval Benchmark](#hybrid-rag-retrieval-benchmark)
  - [Contract Version Comparison Benchmark](#contract-version-comparison-benchmark)
- [Security & Multi-User Architecture Audit](#-security--multi-user-architecture-audit)
- [Known Limitations & Legal Disclaimers](#-known-limitations--legal-disclaimers)

---

## 🏛 System Architecture

The following diagram illustrates the end-to-end data flow and service architecture of ContractRisk AI:

```mermaid
flowchart TD
    subgraph UI ["Frontend Interface (Vanilla HTML5 / CSS3 / ES6)"]
        A1[Overview Dashboard]
        A2[Document Library]
        A3[Risk Audit View]
        A4[Version Compare Diff]
        A5[Ask AI RAG Chat]
    end

    subgraph API ["FastAPI Application Layer (REST & WebSockets)"]
        B1["/api/v1/ingest"]
        B2["/api/v1/audit"]
        B3["/api/v1/ask & /retrieve"]
        B4["/api/v1/compare"]
        B5["/api/v1/documents"]
    end

    subgraph Engine ["Processing & Intelligence Pipeline"]
        C1["PDFProcessor<br/>(PyMuPDF / pdfplumber)"]
        C2["ContractClassifier<br/>(Structural Signals & Heuristics)"]
        C3["AuditService & CrossClauseAnalyzer<br/>(Deterministic Rules + LLM)"]
        C4["SeverityCalibrator<br/>(Contextual Impact Rules)"]
        C5["EvidenceVerifier<br/>(Verbatim Substring & Offsets)"]
        C6["HybridRetriever<br/>(Dense + BM25 + RRF k=60)"]
        C7["ContractComparator<br/>(Clause Alignment & Diff Tracking)"]
    end

    subgraph Storage ["Persistence & Retrieval Layer"]
        D1[("PostgreSQL 15+<br/>Metadata & Text")]
        D2[("ChromaDB<br/>Local Vector Store")]
        D3[("Rank-BM25<br/>In-Memory Sparse Index")]
    end

    UI --> API
    B1 --> C1 --> D1
    B1 --> C6 --> D2 & D3
    B2 --> C2 & C3
    C3 --> C4 --> C5 --> D1
    B3 --> C6 --> D2 & D3
    B4 --> C7 --> D1
```

---

## 🌟 Key Features

### Phase 1: Reliability & Calibrated Risk Auditing
- **Structural Contract Classification**: Accurately classifies contracts into primary types (`nda`, `employment`, `service`, `contractor`, `lease`, `sales`, `licensing`, `indemnity`, etc.) while filtering out ordinary ancillary clauses (e.g. standard confidentiality clauses in a SaaS contract do not misclassify it as an NDA). Supports genuine mixed-purpose dual agreements and manual user confirmation/override.
- **Evidence-Backed Auditing**: Every reported finding contains verbatim quotations confirmed as exact substrings against extracted document text, preserving exact page numbers and character offsets `[char_start, char_end]`.
- **Decoupled Confidence & Calibrated Severity**: Keeps textual match fidelity separate from legal severity ratings (`low`, `medium`, `high`, `critical`). Flags context-dependent risks (such as governing law and dispute resolution) when the reviewing party's domicile or role is unstated.
- **Cross-Clause Interaction Analysis**: Identifies compound risks that appear only when analyzing multiple clauses together (e.g., broad uncapped indemnities coupled with an aggregate liability cap, or restrictive covenants conflicting with termination rights).

### Phase 2: Hybrid RAG (Dense + BM25 + RRF)
- **Multi-Modal Retrieval Pipeline**: Combines dense semantic vector retrieval (`all-MiniLM-L6-v2` via ChromaDB) with sparse lexical retrieval (`Rank-BM25`).
- **Reciprocal Rank Fusion (RRF)**: Merges ranked results using the standard formula:
  $$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
  with rank constant $k=60$, boosting passages corroborated by both semantic concepts and exact legal terminology.
- **Document-Level Isolation**: Enforces query scoping so requests restricted to a specific contract never leak chunks from other documents.
- **Traceable Attribution**: Returns citations with component ranks (`dense_rank`, `bm25_rank`, `fused_rank`), retrieval source, and verified source coordinates.

### Phase 3: Contract Version Comparison
- **Clause Alignment & Tracking**: Aligns clauses across original and revised drafts using heading semantics, section structure, and text similarity. Handles section renumbering and reordering without false additions or deletions.
- **Substantive Change Detection**: Automatically isolates substantive numerical changes (e.g., notice days, cure periods), definition expansions, liability caps, and indemnity carveout modifications.
- **Risk Shift Analysis**: Compares deterministic risk findings between versions, computing an overall net risk score delta and categorizing findings into `introduced`, `removed`, `modified_severity`, and `unchanged`.

### Phase 4: Evaluation Benchmark Suite
- Comprehensive evaluation frameworks with version-controlled datasets (`evaluation/dataset.json`, `evaluation/retrieval_dataset.json`, `evaluation/comparison_dataset.json`).
- Automated scoring for classification accuracy, risk precision/recall/F1, severity agreement, evidence coordinate fidelity, RAG MRR/Recall, and clause alignment recall.

---

## 💻 Installation & Local Setup

ContractRisk AI is engineered with lightweight local requirements: it runs smoothly on standard laptops (CPU-only, 4GB+ RAM) without requiring heavy local LLMs or GPU acceleration.

### Prerequisites
- **Python**: 3.11 or higher
- **Database**: PostgreSQL 14+ (or SQLite for testing/evaluation)
- **Node.js**: Not required! The frontend is pure Vanilla HTML5/CSS3/JavaScript.

### 1. Clone and Virtual Environment

```bash
# Clone the repository
git clone https://github.com/your-username/contract-intelligence-system.git
cd contract-intelligence-system

# Create and activate a Python virtual environment
python -m venv venv

# On Linux / macOS:
source venv/bin/activate

# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
```

Install core dependencies:
```bash
pip install -r requirements.txt
```

### 2. Environment Variables Configuration

Copy the example configuration file:
```bash
cp .env.example .env
```

Edit `.env` with your preferred settings:

```ini
# Application Configuration
APP_NAME=ContractRisk AI
DEBUG=True
ENVIRONMENT=development
API_V1_PREFIX=/api/v1

# Database Configuration (PostgreSQL)
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_secure_password
POSTGRES_SERVER=localhost
POSTGRES_PORT=5432
POSTGRES_DB=contract_risk_ai

# Async Database URI (automatically constructed if individual fields provided)
DATABASE_URL=postgresql+asyncpg://postgres:your_secure_password@localhost:5432/contract_risk_ai

# LLM Provider Configuration
# Choose either 'gemini' (default) or 'openai'
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-1.5-flash

# Optional: OpenAI Configuration
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini

# Vector Store Configuration
CHROMA_PERSIST_DIRECTORY=./data/chroma_db
CHROMA_COLLECTION_NAME=contract_clauses

# File Storage
UPLOAD_DIR=./data/uploads
MAX_UPLOAD_SIZE=26214400 # 25 MB
```

> [!NOTE]
> **Deterministic Rule Mode**: If no LLM API key is provided, ContractRisk AI automatically falls back to deterministic rule-based auditing, heuristic classification, and BM25/ONNX retrieval without throwing unhandled exceptions.

### 3. PostgreSQL Database Setup

Ensure PostgreSQL is running locally, then create the application database:

```sql
-- In psql or your database management tool:
CREATE DATABASE contract_risk_ai;
```

Run database migrations to initialize tables:
```bash
alembic upgrade head
```

---

## 🚀 Running the Application

### Starting the FastAPI Backend

Run the backend development server using Uvicorn:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- **Interactive Swagger Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc Documentation**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **Health Check**: [http://localhost:8000/healthz](http://localhost:8000/healthz)

### Starting the Web Frontend

The frontend is built with pure Vanilla HTML5, CSS3, and ES6 JavaScript, requiring no compilation or Node build step. Serve it using Python's built-in HTTP server:

```bash
cd frontend
python -m http.server 3000
```

Open [http://localhost:3000](http://localhost:3000) in your web browser. The frontend will automatically connect to the FastAPI backend running at `http://localhost:8000/api/v1`.

---

## 📸 Screenshots & UI Tour

| Screen | Description |
| :--- | :--- |
| **Workspace Overview** | High-level summary of processed contracts, overall risk scores, and quick action shortcuts. |
| **Document Library** | Drag-and-drop PDF upload zone, document status tracking, and file metadata viewer. |
| **Risk Audit View** | Contract type classification, evidence quotations with exact page numbers/character offsets, and severity pills. |
| **Version Comparison** | Side-by-side clause alignment, renumbered/reordered clause badges, and risk transition breakdowns. |
| **Ask AI RAG Chat** | Hybrid RAG interface returning answers grounded in indexed contract chunks with verified citations. |

*(Screenshots can be saved directly into `docs/screenshots/` for visual documentation.)*

---

## 🎯 Interactive Demo Workflow (Portfolio Walkthrough)

To experience the full end-to-end contract intelligence pipeline:

1. **Upload a Contract**:
   - Navigate to the **Documents** tab.
   - Upload `sample_contracts/saas_agreement.pdf` (or any searchable contract PDF).
   - Verify that the PDF is parsed, page markers and character offsets are computed, and text chunks are indexed into ChromaDB and the BM25 sparse index.
2. **Classify & Audit**:
   - Navigate to the **Risk audit** tab.
   - Select your uploaded contract and click **Run risk audit**.
   - Observe the primary contract type classification (e.g. `service` with secondary signals), verified quotation snippets, and severity rating badges (`high`, `medium`, `low`).
   - Notice the **⚡ Cross-Clause** badges flagging interactions such as broad indemnities escaping general liability caps.
3. **Inspect Grounded Citations**:
   - Click on any finding to inspect its exact verbatim quotation, page number, and character boundary range `[char_start, char_end]`.
4. **Ask a Grounded Question (Hybrid RAG)**:
   - Navigate to the **Ask AI** tab.
   - Ask: *"What is the notice period required to prevent automatic renewal?"*
   - Observe the returned answer accompanied by cited passage chunks, page numbers, and fused RRF ranks.
5. **Compare Contract Versions**:
   - Navigate to the **Version compare** tab.
   - Select the original contract and a revised draft (e.g., Draft B with extended renewal notice and liability cap amendments).
   - Click **Compare versions**.
   - Review the **Risk findings transition** (`Newly introduced`, `Resolved / removed`, `Severity changed`) and inspect the **Side-by-side clause alignment** with highlighted substantive changes.

---

## 🧪 Testing & Benchmark Reproduction

ContractRisk AI adheres to rigorous automated quality engineering and benchmark transparency.

### Unit & Integration Test Suites

Run the complete test suite:
```bash
# Run all unit tests (161 tests, including security regression suite)
pytest tests/unit/ -q

# Run all integration tests (23 tests)
pytest tests/integration/ -q

# Run the complete end-to-end user workflow test
pytest tests/integration/test_full_workflow.py -v
```

**Results**: **184 passing tests** (100% pass rate).

---

### Comprehensive Reliability Benchmark

Evaluates contract type classification, difficult negative cases, cross-clause risk detection, and evidence coordinate fidelity across 24 labeled cases:

```bash
python evaluation/run_evaluation.py
```

#### Results Summary:
| Metric | Score | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Primary Classification Accuracy** | **100.0%** (24/24) | ≥ 95.0% | PASS |
| **Negative Classification (Ancillary Filtering)** | **100.0%** (2/2) | ≥ 95.0% | PASS |
| **Mixed-Purpose Classification Recall** | **100.0%** (1/1) | ≥ 90.0% | PASS |
| **Risk Detection Precision** | **100.0%** (TP=14, FP=0) | ≥ 90.0% | PASS |
| **Risk Detection Recall** | **87.5%** (TP=14, FN=2) | ≥ 85.0% | PASS |
| **Risk Detection F1-Score** | **93.3%** | ≥ 90.0% | PASS |
| **Severity Calibration Agreement** | **100.0%** | ≥ 95.0% | PASS |
| **Evidence Exact Substring Match** | **100.0%** (16/16) | 100.0% | PASS |
| **Evidence Valid Char Offsets** | **100.0%** (16/16) | 100.0% | PASS |
| **Evidence Valid Page Numbers** | **100.0%** (16/16) | 100.0% | PASS |

---

### Hybrid RAG Retrieval Benchmark

Evaluates sparse BM25, dense vector retrieval, and Hybrid RRF fusion across exact keyword queries, semantic paraphrases, and clause lookups:

```bash
python evaluation/retrieval_benchmark.py
```

#### Results Summary:
| Retrieval Mode | MRR | Recall@1 | Recall@3 | Recall@5 |
| :--- | :---: | :---: | :---: | :---: |
| **BM25 (Sparse)** | **1.0000** | **100.00%** | **100.00%** | **100.00%** |
| **DENSE (ONNX MiniLM)** | **1.0000** | **100.00%** | **100.00%** | **100.00%** |
| **HYBRID (RRF k=60)** | **1.0000** | **100.00%** | **100.00%** | **100.00%** |

---

### Contract Version Comparison Benchmark

Evaluates clause alignment recall, reordered clause tracking, and risk change detection across 9 version pairs (including changed definitions, notice durations, liability cap revisions, and indemnity carveouts):

```bash
python evaluation/comparison_benchmark.py
```

#### Results Summary:
| Metric | Score | Target | Status |
| :--- | :---: | :---: | :---: |
| **Clause Alignment Recall** | **100.0%** (28/28) | ≥ 95.0% | PASS |
| **Clause Alignment Precision** | **87.5%** | ≥ 85.0% | PASS |
| **Clause Alignment F1-Score** | **93.3%** | ≥ 90.0% | PASS |
| **Reordered / Renumbered Tracking** | **100.0%** (2/2) | 100.0% | PASS |
| **Risk Change Detection Recall** | **100.0%** (6/6) | ≥ 95.0% | PASS |
| **Risk Change Detection Precision** | **75.0%** | ≥ 70.0% | PASS |
| **Risk Change Detection F1-Score** | **85.7%** | ≥ 80.0% | PASS |

---

## 🔒 Security & Multi-User Architecture Audit

An architectural audit of authentication, authorization, and data isolation was conducted during Phase 4:

### Current Single-Tenant Posture
- **Local Application Scope**: ContractRisk AI is currently architected as a single-tenant or internal legal team tool. The database schema contains no `users`, `organizations`, or `passwords` tables, and API endpoints do not require bearer token authentication.
- **Query-Level Document Scoping**: Document isolation is enforced at the data layer:
  - ChromaDB vector queries and BM25 retrievals enforce strict `where={"document_id": doc_id}` metadata filters, preventing passage leakage across contracts.
  - Comparison endpoints validate that both UUIDs exist and that `original_document_id != revised_document_id`.

### Recommendations for Enterprise Multi-Tenancy
For deployment in a shared multi-tenant SaaS environment, the following controls should be introduced:
1. **Tenant & User Data Models**: Add `tenant_id` and `user_id` foreign keys to the `documents`, `audit_runs`, and `comparisons` tables, and index `tenant_id` in ChromaDB chunk metadata.
2. **JWT Authentication Middleware**: Implement OAuth2 / JWT bearer token validation using FastAPI security dependencies (`HTTPBearer`).
3. **Row-Level Security (RLS)**: Enforce PostgreSQL Row-Level Security policies ensuring queries (`SELECT`, `UPDATE`, `DELETE`) are strictly scoped to the authenticated tenant.
4. **CORS & Rate Limiting**: Restrict CORS origins in production and enforce IP/tenant rate limiting on ingestion and RAG endpoints.
5. **Encrypted Storage**: Encrypt contract PDF files at rest (AES-256) and ensure vector databases are tenant-namespaced.

---

## ⚠️ Known Limitations & Legal Disclaimers

### Known Limitations
- **Scanned Non-OCR PDFs**: ContractRisk AI expects searchable PDFs containing embedded text layers. Scanned bitmap image PDFs without OCR will fail text extraction and require pre-processing with Tesseract or an external OCR engine.
- **Complex Multi-Column Tables**: While standard paragraph and section layouts are cleanly parsed, dense multi-column tabular fee schedules may have distorted character offset sequences.
- **LLM Rate Limits & Network Outages**: When external LLM APIs (Gemini or OpenAI) encounter rate limits or connectivity loss, the system automatically falls back to deterministic rule audits, but LLM-generated narrative summaries will be unavailable.

### Legal & Regulatory Disclaimer
> [!IMPORTANT]
> **ContractRisk AI is an automated software analysis tool and does not provide legal advice.**
> Passing unit tests, high benchmark scores, and automated risk detections do not guarantee legal enforceability, compliance with specific jurisdiction laws, or protection against contractual liabilities.
> All outputs, risk scores, and clause alignments must be independently reviewed, verified, and approved by qualified legal counsel prior to contract execution.
