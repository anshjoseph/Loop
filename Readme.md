# Loop

An intelligent personal notepad with AI-powered memory, semantic search, and chat — powered by a local LLM via LM Studio.

![Loop Screenshot](res/images.png)

## Features

- **Notes** — create, edit, delete notes with auto-generated titles and section classification
- **Sections** — notes are automatically grouped into sections by the LLM
- **Vector Memory** — every note is broken into atomic facts, embedded, and stored for semantic recall (dedup threshold: 0.92 cosine similarity)
- **Semantic Search** — query your notes by meaning, not just keywords
- **Tasks / Todos** — manage tasks with `low / normal / high` priority; the AI can create them automatically mid-chat
- **AI Chat** — context-aware assistant that pulls relevant memories from your notes into every reply
- **User Profile** — persistent profile injected into every chat session
- **Auto-save from chat** — say `[SAVE: section]` in a reply and the AI saves the note automatically

## How It Works

### Note Ingestion Pipeline

When you save a note, Loop runs it through a 3-step pipeline:

```
Note text
   │
   ├─► LLM: auto-generate title (max 6 words)
   ├─► LLM: classify into a section (or create a new one)
   └─► LLM: extract atomic facts → embed each fact → store in memory
```

Facts that are too similar to existing ones (cosine similarity > 0.92) are silently dropped to avoid duplication. Editing a note wipes its old facts and re-runs the pipeline on the new text.

### Vector Memory & Semantic Search

Every fact extracted from your notes is converted into a float vector using the embedding model. At search time, the query is embedded the same way and compared against all stored vectors using cosine similarity. The top-k closest facts are returned — no keyword matching involved.

```
Query → embed → cosine similarity against all facts → ranked results
```

The same mechanism runs silently before every chat message, so the AI always has the most relevant context from your notes injected into its system prompt.

### AI Chat Flow

```
User message
   │
   ├─► semantic search over memory (top 6 facts)
   ├─► build system prompt: profile + open tasks + memory context
   ├─► send full conversation to LLM
   └─► parse reply for special tokens:
         [SAVE: section] → auto-create note from user message
         [TASK: text]    → auto-create task
```

The AI is aware of your profile, open tasks, and relevant notes on every turn — without you having to reference them explicitly.

### Persistence

Everything lives in plain JSON files under `loop_data/`. There is no database. The entire state is loaded into memory at startup and flushed to disk after every write operation.

## Stack

- Python 3.10+
- Flask
- OpenAI-compatible client → LM Studio (`http://127.0.0.1:1234/v1`)
- LLM: `qwen3-1.7b`
- Embeddings: `text-embedding-nomic-embed-text-v1.5@f16`

## Setup

```bash
pip install -r requirements.txt
```

Make sure LM Studio is running locally with both the chat and embedding models loaded.

```bash
python src/main.py
```

App runs at `http://127.0.0.1:5000`.

## Data

All data is persisted to `loop_data/` as JSON files:

| File | Contents |
|---|---|
| `notes.json` | All notes |
| `memory.json` | Extracted facts + embeddings |
| `tasks.json` | Tasks / todos |
| `profile.json` | User profile |

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/notes` | List notes (optional `?section=`) |
| POST | `/api/notes` | Create note |
| PUT | `/api/notes/<id>` | Update note |
| DELETE | `/api/notes/<id>` | Delete note |
| GET | `/api/sections` | List sections with note counts |
| GET | `/api/tasks` | List tasks |
| POST | `/api/tasks` | Create task |
| PUT | `/api/tasks/<id>` | Update task |
| DELETE | `/api/tasks/<id>` | Delete task |
| GET | `/api/memory` | Browse facts (optional `?section=` `?tag=`) |
| POST | `/api/search` | Semantic search over memory |
| POST | `/api/chat` | Chat with Loop AI |
| GET | `/api/stats` | Notes / facts / tasks counts |
| GET | `/api/profile` | Get user profile |
| POST | `/api/profile` | Update user profile |

## Project Structure

```
Loop/
├── src/
│   ├── main.py          # Flask backend — all routes, AI logic, persistence
│   └── templates/
│       └── index.html   # Frontend
├── loop_data/           # Auto-created at runtime
├── requirements.txt
└── Readme.md
```

## License

MIT License — © 2026 Ansh Joseph

See [LICENSE](LICENSE) for full details.
