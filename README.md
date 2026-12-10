# Agentic IT Support Assistant

A Streamlit-based IT support demo that combines a LangGraph conversational workflow, a hybrid-search knowledge base, ticket tools, and SQLite persistence. It is designed to demonstrate retrieval-augmented generation (RAG), explicit user confirmation for ticket creation, role-aware ticket operations, and consent-based long-term memory.

> **Project status:** This repository is an educational prototype, not a production-ready service desk. In particular, entering an Employee ID is identification only; it is not authentication. Read [Security and production readiness](#security-and-production-readiness) before using real employee or support-ticket data.

## Contents

- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Local setup](#local-setup)
- [Configuration](#configuration)
- [Knowledge base and retrieval](#knowledge-base-and-retrieval)
- [Conversation and user memory](#conversation-and-user-memory)
- [Ticket workflows](#ticket-workflows)
- [Employee directory and roles](#employee-directory-and-roles)
- [Tests and developer utilities](#tests-and-developer-utilities)
- [Data, logging, and operations](#data-logging-and-operations)
- [Troubleshooting](#troubleshooting)
- [Security and production readiness](#security-and-production-readiness)
- [Repository layout](#repository-layout)

## Capabilities

- Answer IT support questions using only retrieved content from the configured knowledge base.
- Search PDF, Markdown, DOCX, and TXT articles using OpenAI embeddings, FAISS, BM25, and Reciprocal Rank Fusion (RRF).
- Show retrieved references in a separate Sources panel (up to two sources per answer). The app suppresses the panel when the answer explicitly says the knowledge base has no relevant article. Answers do not receive inline citations.
- Route supported IT and ticket requests through a LangGraph agent with tools for knowledge search, ticket lookup, ticket preparation, escalation, closure requests, and administrator updates.
- Require a preview and explicit yes/no confirmation before creating a ticket.
- Keep each employee's ticket lookup scoped to the current employee ID; restrict ticket status updates to records assigned the `it_admin` role.
- Persist short-term conversation checkpoints in SQLite and keep explicitly requested long-term user memories separately.
- Apply deterministic input and output checks for common injection patterns, secret-like values, unsupported answers, and invalid citations.

The model, tools, relevance threshold, and prompts are not a substitute for human IT review. Validate retrieval quality against the actual knowledge base before relying on answers.

## Architecture

```text
Streamlit UI (app.py)
  |
  +-- Employee-ID lookup, chat display, Sources panel, admin dashboard
  |
  +-- LangGraph (agent/graph.py)
  |     request routing -> scope classification -> agent/tool loop
  |     -> response guardrails -> final answer
  |
  +-- Tools (tools/)
  |     knowledge search | ticket lookup | ticket preparation
  |     escalation | closure request | administrator status update
  |
  +-- RAG (rag/)
  |     document loading -> chunking -> embeddings -> FAISS + BM25
  |     -> RRF ranking -> cosine-relevance filter -> source artifacts
  |
  +-- SQLite
        employee directory, tickets, status history, long-term memories,
        and LangGraph checkpoints (separate configured database files)
```

### Request flow

1. The app checks message length, common prompt-injection patterns, and common secret formats.
2. Before the first answer, the user supplies an Employee ID. The app looks it up in SQLite and uses the resulting employee record for tool access. This lookup is not secure authentication.
3. The graph handles special routes (for example, previous-question recall or explicit memory commands), then uses a model-based scope classifier.
4. For an IT support question, the first agent call is forced to use `knowledge_search`. The search results are passed to the answering model as context.
5. Tools receive the current user identity from graph state rather than taking an employee identity from the model's arguments.
6. The output guardrail checks for prompt leakage, redacts API-key-like strings, removes inline citation text, and replaces unsupported answers when the knowledge search returned no source.
7. The UI displays no more than two retrieved sources, except when the answer says there is no relevant article. Displayed sources are taken from retrieval metadata, not generated citation text.

The scope classifier adds a model call. If classification fails, the current graph logs the error and continues through the normal agent route; this is a fail-open behavior and is one reason the application should not be treated as a security boundary.

## Requirements

- Windows, macOS, or Linux. Windows PowerShell commands are used in the setup below.
- Python 3.11 or 3.12 is recommended for the project environment.
- An OpenAI API key with access to the configured chat and embedding models.
- Network access to OpenAI when running the application or creating embeddings.

OpenAI API use is billed separately from a ChatGPT subscription. Dependencies are declared in `requirements.txt` using minimum versions rather than a fully locked environment. For a controlled deployment, resolve and pin a tested dependency set.

## Local setup

Run commands from the repository root. Environment paths such as `DATABASE_PATH` are interpreted relative to the process working directory when given as relative paths.

### 1. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents activation due to its execution policy, use your organization's approved policy or invoke the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Configure the environment

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set `OPENAI_API_KEY` to a valid key. Keep `.env` private; it is excluded by `.gitignore`. Do not paste credentials into chat or commit them to source control.

### 4. Initialize local data

The application calls `init_db()` at startup. To initialize the database manually:

```powershell
python -c "from database.db import init_db; init_db(); print('Database initialized')"
```

Database initialization creates or migrates the SQLite schema and imports the employee directory from `employees.csv`. The last five rows in that CSV are assigned the demo `it_admin` role.

### 5. Build the knowledge index

```powershell
python build_index.py
```

This loads and chunks the current knowledge base, calls the configured embedding model, and writes the FAISS index and its document metadata under `VECTOR_STORE_PATH`. It requires OpenAI API access and may incur charges. The retriever also checks the index fingerprint on initialization and rebuilds it when the source documents or embedding configuration have changed.

### 6. Run the application

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. The first chat message is held while the app asks for an Employee ID; after a matching ID is supplied, the original question is submitted.

## Configuration

Configuration is loaded by `config.py` from environment variables and the repository-root `.env` file. Defaults below reflect `.env.example` and `config.py`.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | Empty; required | Authenticates chat and embedding API calls. The graph refuses to initialize without it. |
| `OPENAI_CHAT_MODEL` | `gpt-4.1-mini` | Chat and classification model. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model used for knowledge documents and queries. |
| `OPENAI_EMBEDDING_DIMENSIONS` | `1536` | Embedding vector dimensions; changing it invalidates the existing FAISS index. |
| `DATABASE_PATH` | `database/it_support.db` | Employee, ticket, status-history, and long-term-memory database. |
| `CHECKPOINT_PATH` | `database/checkpoints.db` | LangGraph short-term conversation checkpoint database. |
| `KNOWLEDGE_BASE_PATH` | `knowledge_base` | Root directory searched recursively for supported documents. |
| `VECTOR_STORE_PATH` | `database/faiss_openai` | FAISS index and JSON document metadata. |
| `CHUNK_SIZE` | `900` | Target chunk size in characters. |
| `CHUNK_OVERLAP` | `140` | Overlap in characters between adjacent chunks. Must be less than `CHUNK_SIZE`. |
| `RETRIEVAL_TOP_K` | `4` | Declared in configuration, but currently not consumed by the retriever. `HybridRetriever.search()` uses its own default of four unless called with an explicit `top_k`. |
| `MIN_RELEVANCE_SCORE` | `0.30` | Minimum cosine similarity for a chunk to be returned. |
| `MAX_INPUT_LENGTH` | `1500` | Maximum user-message length in characters. |
| `SERVICE_DESK_CONTACT` | `helpdesk@example.com or ext. 5000` | Contact detail used in fixed not-available responses. |
| `MAX_ID_ATTEMPTS` | `3` | Failed Employee ID attempts allowed in the current Streamlit session. |
| `ID_LOCKOUT_SECONDS` | `300` | Lockout duration after the configured number of failed attempts. |

Use `python check_retrieval.py "your example question"` to inspect candidate scores while tuning `MIN_RELEVANCE_SCORE`. Choose a threshold using both supported and unsupported questions against your actual corpus; a permissive threshold can surface unrelated articles. Changing the embedding model or dimensions requires rebuilding the index.

Although `RETRIEVAL_TOP_K` is present in `.env.example` and `config.py`, changing it currently does not change the search result count. The current retriever default is four results.

## Knowledge base and retrieval

### Supported files

The loader recursively scans `KNOWLEDGE_BASE_PATH` for:

- `.pdf` - loaded with LangChain's `PyPDFLoader`. Recognized article headings retain their article ID, title, source file, and starting page. Generic PDFs fall back to one entry per page.
- `.md` - loaded as text and split by level-two (`##`) headings into separately identified sections.
- `.docx` - paragraphs and table rows are extracted with `python-docx`. Legacy `.doc` files are not supported.
- `.txt` - loaded as a single citable document.

Scanned/image-only PDFs are not OCR-processed. Documents that cannot be read are logged and skipped; duplicate article IDs or an empty supported corpus raise an error. Keep source documents accurate and approved, and do not place secrets or personal data in them unless the deployment has been explicitly approved to handle that data.

### Retrieval pipeline

```text
Files -> loaders -> metadata-preserving chunks
      -> OpenAI embeddings -> FAISS semantic candidates
      -> BM25 lexical candidates -> reciprocal-rank fusion
      -> cosine-similarity threshold -> knowledge_search tool
```

The hybrid retriever ranks candidate chunks using reciprocal-rank fusion of semantic and lexical results, then applies the cosine similarity threshold. This means lexical overlap alone is not sufficient for a chunk to pass. The model is instructed to answer IT how-to questions only from returned knowledge-base content and to offer a ticket when the content does not address the question.

The chat's Sources panel is a presentation aid, not a relevance guarantee: it displays up to two retrieved results, ordered by score, and is omitted when the answer explicitly indicates that no relevant article exists. The app does not add inline citations or generate sentence-level citations. Inspect retrieval results and model answers before deployment.

### Rebuild or inspect the index

Rebuild after changing source files, chunking settings, embedding model, or embedding dimensions:

```powershell
python build_index.py
```

Inspect candidate matches and scores:

```powershell
python check_retrieval.py "my VPN will not connect"
python check_retrieval.py "I am having a Bluetooth issue"
```

The inspection script prints candidate matches using a zero score threshold so that both accepted and below-threshold candidates can be reviewed. It uses the configured embedding service and therefore requires API access.

## Conversation and user memory

The application has three distinct state stores:

| State | Storage | Lifetime and purpose |
|---|---|---|
| UI state | Streamlit session state | Current browser session's messages, thread ID, sign-in state, and tool activity. |
| Short-term conversation | LangGraph SQLite checkpointer at `CHECKPOINT_PATH` | Graph messages and state keyed by a conversation `thread_id`. The model receives a summary of older turns, up to 10 recent completed Q&A turns, and the active turn. |
| Long-term user memory | `user_memories` table in `DATABASE_PATH` | Explicitly saved facts keyed by the current Employee ID, available across conversation threads. |

When conversation history exceeds the recent window, the graph incrementally summarizes older completed turns. Summary generation uses the configured chat model. Previous-question recall reads the messages stored in the current graph thread; it is not a cross-user or cross-thread search.

Use explicit commands to manage long-term memory:

```text
Remember that I prefer concise troubleshooting steps.
Forget concise troubleshooting steps.
Forget all my memories.
```

Memory saves require a signed-in user and text between 5 and 500 characters. The implementation rejects a limited set of sensitive-data keywords, but this is not comprehensive sensitive-data detection. Users can also inspect and clear saved memories from the sidebar. Clearing a conversation or signing out deletes its current checkpoint; saved long-term memories are retained.

## Ticket workflows

Tools are defined under `tools/`; ticket rules are enforced in the database layer as well as described to the model.

### Employee operations

- **List or filter tickets:** list the signed-in employee's tickets, optionally by status or category/description keyword. Status matching is case-insensitive. The lookup returns at most 10 tickets.
- **Create a ticket:** the assistant gathers category, description, and priority, prepares a validated preview, and asks for explicit confirmation. The ticket is inserted only after a confirmation response is routed through the graph.
- **Escalate:** an employee can request escalation of their own unresolved ticket after four hours from creation. Early, duplicate, ineligible, and not-found requests return a result without creating a new ticket. Successful escalation updates the existing ticket and records escalation time and note.
- **Request closure:** the employee can request closure only after the ticket is `Resolved`. The request changes the status to `Closure Requested`; it does not close the ticket.

### IT Admin operations

The IT Admin Dashboard lists tickets and provides status updates with an optional note. The `ticket_update` database operation checks the current user's role. A ticket can be marked `Closed` only after the employee has requested closure; closed tickets cannot be changed through this operation.

Allowed administrator statuses are `Open`, `In Progress`, `Pending`, `Escalated`, `Resolved`, and `Closed`. `Closure Requested` is an intermediate employee-request status, not an administrator target status.

Administrator status updates and employee closure requests are written to `ticket_status_history`. Escalation details are stored on the ticket row (`escalated_at` and `escalation_note`). These application-level records are not a substitute for a tamper-resistant production audit system.

## Employee directory and roles

`employees.csv` must contain these column names:

| Column | Meaning |
|---|---|
| `employee_id` | Unique employee identifier |
| `name` | Employee display name |
| `department` | Department |
| `email_id` | Email address |

The importer normalizes IDs to uppercase, rejects duplicate or incomplete entries, and marks records not present in the current CSV inactive while retaining them for historical ticket references. **The final five rows in CSV order are assigned `it_admin`; all other imported rows are employees.** This is a demo convenience, not a safe production role-management policy.

The chat accepts an ID that exists in the directory and uses the resulting record to scope employee tools. There is no password, SSO, identity-provider assertion, or second factor. Anyone who knows an ID may be able to act as that user, including an administrator. Do not expose this sign-in mechanism to an untrusted network.

## Tests and developer utilities

Run the automated suite from the repository root:

```powershell
python -m pytest -q
```

The tests use a scripted chat model, a deterministic fake embedder, and temporary SQLite/FAISS paths. They are intended to run offline and do not validate real OpenAI answer quality, production retrieval thresholds, or API availability.

Additional utilities:

```powershell
python build_index.py       # Build/update the local knowledge index
python check_retrieval.py "query text"  # Inspect candidate relevance scores
python draw_graph.py        # Export the LangGraph Mermaid diagram to docs/
```

`draw_graph.py` always writes `docs/graph.mmd`; rendering a PNG may require internet access. Tests are organized by app flow, graph behavior, memory, retrieval, guardrails, identity, ticket behavior, and document loading under `tests/`.

## Data, logging, and operations

The application uses local files by default:

- `database/it_support.db` - employee records, tickets, status history, and long-term memories.
- `database/checkpoints.db` - LangGraph short-term conversation checkpoints.
- `database/faiss_openai/` - FAISS vectors and retrieved-document metadata.
- `logs/app.log` - application log output.

These files may contain employee identifiers, conversations, ticket information, or knowledge-base text. Protect them with appropriate filesystem permissions, backup controls, retention limits, and deletion procedures. The `.gitignore` excludes `.env`, logs, SQLite database files, virtual environments, caches, and the default FAISS directory; verify ignore rules if you configure storage elsewhere.

Database setup runs `init_db()` when `app.py` starts. The initializer applies additive schema migrations and refreshes the employee directory. Back up the database files before upgrades or manual changes. Do not assume the local SQLite setup is suitable for high-concurrency multi-instance deployment.

## Troubleshooting

| Symptom | Checks |
|---|---|
| `OPENAI_API_KEY is missing` | Set a valid key in `.env`, ensure the file is in the repository root, and restart Streamlit. |
| Authentication or model errors | Check API access, project billing/limits, model availability, network connectivity, and the configured model names. |
| No useful knowledge results | Confirm files are under `KNOWLEDGE_BASE_PATH`, review supported formats and loader logs, rebuild the index, and inspect scores with `check_retrieval.py`. |
| Irrelevant results appear | Review candidate scores for representative supported and unsupported queries; raise or recalibrate `MIN_RELEVANCE_SCORE` and rebuild if the embedding configuration changed. |
| Duplicate article ID error | Ensure article IDs are unique across all loaded documents. |
| Employee ID is not accepted | Check the CSV headers, row contents, duplicate IDs, current working directory, and the imported SQLite directory. |
| Ticket or checkpoint state is missing | Confirm the configured database paths and that the same `thread_id` is being used. Clearing a conversation or signing out intentionally removes that thread's checkpoint. |
| FAISS or native-package installation fails | Confirm the chosen Python version and platform are compatible with the installed `faiss-cpu` wheel; install from a clean virtual environment. |

## Security and production readiness

This project includes useful demonstrations of role checks and guardrails, but it is **not production-ready**. Before any real organizational use:

1. Replace Employee-ID-only lookup with a trusted identity provider (for example, SSO/OIDC), secure session management, and MFA where appropriate. Derive roles from a trusted source; never let a user select or supply a role.
2. Keep authorization checks in server-side tool/database operations. Add negative authorization tests for every employee and administrator operation.
3. Review prompt injection, retrieval poisoning, tool arguments, data exfiltration, and model failure paths. Pattern-based input checks and prompts are not security controls.
4. Establish privacy, retention, deletion, consent, data residency, and access policies for chat history, ticket data, memory, logs, embeddings, and source documents.
5. Use managed secret storage, least-privilege service identities, network restrictions, encrypted storage/backups, monitoring, rate limits, and cost controls.
6. Define operational controls for SQLite concurrency or migrate to an appropriate managed database before scaling across workers or hosts. Plan schema migrations, backup restoration, index rebuilds, and incident response.
7. Review the external model provider's data handling terms and obtain organizational approval before sending employee or support data to it.
8. Add production observability and auditing that avoid logging secrets or unnecessary personal data. Current logs and local files require operational protection.
9. Pin and regularly review dependencies; run tests, dependency/security scanning, and deployment checks in CI.

Input/output checks, model classifications, source retrieval, employee-ID lookups, and SQLite role checks reduce some application risks but do not guarantee safe or correct behavior. A human service desk should remain available for unsupported or high-impact issues.

## Repository layout

```text
.
├── app.py                       # Streamlit UI and request handling
├── config.py                    # Environment-backed settings
├── build_index.py               # Knowledge index build command
├── check_retrieval.py           # Retrieval score inspection
├── draw_graph.py                # LangGraph diagram export
├── agent/
│   ├── graph.py                 # LangGraph nodes, routing, and checkpointer
│   ├── state.py                 # Typed graph state
│   ├── prompts.py               # Agent and scope-classifier instructions
│   ├── output_guard.py          # Final-answer checks
│   └── responses.py             # Deterministic response text
├── database/
│   ├── db.py                    # SQLite operations and migrations
│   └── schema.sql               # Base schema
├── memory/
│   ├── conversation_memory.py   # Recent context and rolling summary
│   └── long_term_memory.py      # Explicit, employee-scoped memories
├── rag/
│   ├── document_loader.py       # PDF, Markdown, DOCX, and TXT loading
│   ├── chunking.py              # Metadata-preserving text chunks
│   ├── embeddings.py            # OpenAI embeddings client
│   ├── vector_store.py          # FAISS storage
│   ├── bm25_retriever.py        # Lexical retrieval
│   ├── hybrid_retriever.py      # RRF hybrid retrieval and threshold
│   └── citations.py             # Retrieved-source collection and formatting
├── tools/                       # Knowledge and ticket tools
├── utils/                       # Input guardrails, identity, validation, logging
├── knowledge_base/              # Approved support articles
├── tests/                       # Offline automated tests
├── employees.csv                # Demo employee directory source
├── requirements.txt             # Python dependencies
└── .env.example                 # Configuration template
```
