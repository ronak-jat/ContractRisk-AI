# ContractRisk AI

**ContractRisk AI** is an AI-powered contract analysis application that helps users review PDF agreements, identify potentially risky clauses, ask questions about contract content, and compare different contract versions.

The project combines rule-based analysis with large language models (LLMs) and retrieval-augmented generation (RAG) to provide contract findings with supporting text from the source document.

## Features

- **PDF processing:** Upload and extract text from searchable PDF contracts.
- **Contract classification:** Identify the likely type of agreement, such as an NDA, employment agreement, service agreement, or lease.
- **Risk auditing:** Detect potentially risky clauses and assign severity levels.
- **Cross-clause analysis:** Examine how multiple clauses may interact to create additional risks.
- **Evidence verification:** Check whether supporting quotations appear in the extracted contract text and retain page and character-position information.
- **Contract Q&A:** Ask questions about an uploaded contract using hybrid retrieval (BM25 keyword search and vector search) with Reciprocal Rank Fusion (RRF).
- **Version comparison:** Compare two contract drafts and identify clause changes and changes in detected risks.

## Tech Stack

- **Backend:** Python, FastAPI, SQLAlchemy
- **Database:** PostgreSQL
- **Vector database:** ChromaDB
- **AI / LLM:** Google Gemini or OpenAI
- **Retrieval:** BM25, vector search, Reciprocal Rank Fusion
- **PDF processing:** PyPDF2, pdfplumber
- **Frontend:** HTML, CSS, JavaScript
- **Testing:** pytest

## Getting Started

### Prerequisites

- Python 3.11 or later
- PostgreSQL
- A Gemini or OpenAI API key for LLM-powered features

### 1. Clone the repository

```bash
git clone https://github.com/ronak-jat/ContractRisk-AI.git
cd ContractRisk-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows PowerShell**
```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and update the values. At minimum, configure your database connection and preferred LLM provider.

Example:

```env
DATABASE_URL=postgresql+asyncpg://postgres:your_password@localhost:5432/contract_intelligence
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

For OpenAI, set `LLM_PROVIDER=openai` and provide `OPENAI_API_KEY` instead.

Create a PostgreSQL database named `contract_intelligence` (or use the database name in your `DATABASE_URL`).

The application uses a default maximum upload size of **10 MB**. Other settings, including the ChromaDB persistence directory, can be configured through the environment variables defined in `app/core/config.py`.

### 5. Run the application

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Then open:

- **Web application:** http://localhost:8000/ui/
- **API documentation:** http://localhost:8000/docs
- **Health check:** http://localhost:8000/healthz

The frontend is served by the FastAPI application, so a separate frontend build step is not required.

## Evaluation

The repository includes evaluation datasets, scripts, and saved reports for:

- Contract classification and risk detection
- Hybrid retrieval
- Contract version comparison

See the `evaluation/` directory for the datasets, scripts, and previously generated results. Benchmark results depend on the evaluation data and configuration; they should not be interpreted as a guarantee of performance on every contract.

## Limitations

- The application is currently designed for local, single-tenant use and does not include user authentication or multi-tenant access controls.
- Scanned PDFs without an embedded text layer may not be processed correctly.
- Complex tables and unusual PDF layouts can affect text extraction and page/character references.
- LLM-powered features depend on the configured provider, API availability, and rate limits.
- Risk findings and generated explanations may be incomplete or incorrect and should be reviewed by a qualified professional.

## Disclaimer

ContractRisk AI is a software tool for assisting with contract review. It does **not** provide legal advice and should not be used as a substitute for review by a qualified legal professional.

---

Built as an AI and backend engineering project.
