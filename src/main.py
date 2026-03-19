"""
Loop Notepad — Flask Backend
Handles: notes CRUD, sections, tasks/todos, vector memory, semantic search, AI chat
"""

import json, math, os, re, uuid
from datetime import datetime
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from openai import OpenAI

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_URL    = "http://127.0.0.1:1234/v1"
API_KEY     = "LM_STUDIO"
LLM_MODEL   = "qwen3-1.7b"
EMBED_MODEL = "text-embedding-nomic-embed-text-v1.5@f16"
DATA_DIR    = Path("loop_data")
DATA_DIR.mkdir(exist_ok=True)

NOTES_FILE   = DATA_DIR / "notes.json"
MEMORY_FILE  = DATA_DIR / "memory.json"
TASKS_FILE   = DATA_DIR / "tasks.json"
PROFILE_FILE = DATA_DIR / "profile.json"

DEDUP_THRESH = 0.92

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
app    = Flask(__name__, static_folder="static", template_folder="templates")

# ── In-memory state ────────────────────────────────────────────────────────────
notes_db:   dict[str, dict] = {}
memory_db:  dict[str, dict] = {}
tasks_db:   dict[str, dict] = {}
profile_db: dict             = {}

# ── Helpers ────────────────────────────────────────────────────────────────────

def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

def _chat(system: str, user: str, temperature: float = 0.3) -> str:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role":"system","content":system},
                  {"role":"user","content":user}],
        temperature=temperature,
    )
    return _strip_think(resp.choices[0].message.content or "")

def _chat_messages(messages: list[dict], temperature: float = 0.7) -> str:
    resp = client.chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=temperature,
    )
    return _strip_think(resp.choices[0].message.content or "")

def _embed(text: str) -> list[float]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=text[:2000])
    return resp.data[0].embedding

def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x*y for x,y in zip(a,b))
    na  = math.sqrt(sum(x*x for x in a))
    nb  = math.sqrt(sum(x*x for x in b))
    return dot/(na*nb) if na and nb else 0.0

def _parse_json(raw: str) -> dict | list:
    raw = re.sub(r"^```[a-z]*\n?","",raw.strip())
    raw = re.sub(r"\n?```$","",raw.strip()).strip()
    try:    return json.loads(raw)
    except: return {}

def _now() -> str:
    return datetime.now().isoformat()

# ── Persistence ────────────────────────────────────────────────────────────────

def _save_notes():
    with open(NOTES_FILE,"w") as f: json.dump(notes_db, f, indent=2)

def _save_memory():
    with open(MEMORY_FILE,"w") as f: json.dump(memory_db, f, indent=2)

def _save_tasks():
    with open(TASKS_FILE,"w") as f: json.dump(tasks_db, f, indent=2)

def _save_profile():
    with open(PROFILE_FILE,"w") as f: json.dump(profile_db, f, indent=2)

def _load_all():
    global notes_db, memory_db, tasks_db, profile_db
    if NOTES_FILE.exists():
        notes_db = json.loads(NOTES_FILE.read_text())
    if MEMORY_FILE.exists():
        memory_db = json.loads(MEMORY_FILE.read_text())
    if TASKS_FILE.exists():
        tasks_db = json.loads(TASKS_FILE.read_text())
    if PROFILE_FILE.exists():
        profile_db = json.loads(PROFILE_FILE.read_text())

# ── AI helpers ─────────────────────────────────────────────────────────────────

def _extract_facts(text: str, section: str) -> list[dict]:
    raw = _chat(
        system=(
            "Extract every distinct atomic fact from the text. "
            "For each fact also suggest a short category tag (1-2 words). "
            'Return ONLY JSON array: [{"fact": str, "tag": str}]. No fences.'
        ),
        user=f"Section: {section}\n\nText:\n{text}",
        temperature=0.1,
    )
    result = _parse_json(raw)
    if isinstance(result, list):
        return [r for r in result if isinstance(r, dict) and r.get("fact")]
    return []

def _auto_section(text: str, existing_sections: list[str]) -> str:
    raw = _chat(
        system=(
            "Given a note, decide which section it belongs to from the list. "
            "If none fit well, suggest a new short section name (1-3 words, title case). "
            f"Existing sections: {existing_sections}. "
            'Return ONLY JSON: {"section": str}. No fences.'
        ),
        user=f"Note text:\n{text[:500]}",
        temperature=0.1,
    )
    result = _parse_json(raw)
    if isinstance(result, dict) and result.get("section"):
        return result["section"]
    return "General"

def _auto_title(text: str) -> str:
    raw = _chat(
        system="Generate a short title (max 6 words) for this note. Return ONLY the title text, nothing else.",
        user=text[:500],
        temperature=0.3,
    )
    return raw.strip('"').strip()[:80]

# ── Memory ─────────────────────────────────────────────────────────────────────

def _add_facts_to_memory(facts: list[dict], note_id: str, section: str):
    added = 0
    for item in facts:
        fact_text = item.get("fact","")
        tag       = item.get("tag","general")
        if not fact_text: continue
        emb = _embed(fact_text)
        duplicate = any(
            _cosine(emb, m["embedding"]) > DEDUP_THRESH
            for m in memory_db.values()
        )
        if not duplicate:
            fid = uuid.uuid4().hex[:8]
            memory_db[fid] = {
                "id": fid, "fact": fact_text, "tag": tag,
                "section": section, "note_id": note_id,
                "embedding": emb, "created": _now(), "hits": 0,
            }
            added += 1
    _save_memory()
    return added

def _search_memory(query: str, top_k: int = 8, section: str = None) -> list[dict]:
    if not memory_db: return []
    q_emb = _embed(query)
    scored = []
    for fid, m in memory_db.items():
        if section and m.get("section") != section: continue
        score = _cosine(q_emb, m["embedding"])
        scored.append((score, fid))
    scored.sort(reverse=True)
    results = []
    for score, fid in scored[:top_k]:
        m = memory_db[fid]
        memory_db[fid]["hits"] += 1
        results.append({**m, "score": round(score, 3), "embedding": None})
    _save_memory()
    return results

def _build_chat_system(memory_context: str) -> str:
    profile_str = json.dumps(profile_db, indent=2) if profile_db else "No profile yet."
    open_tasks  = [t for t in tasks_db.values() if not t.get("done")]
    tasks_str   = "\n".join(f'• [{t["priority"]}] {t["text"]}' for t in open_tasks[:10]) or "No open tasks."
    return f"""You are Loop — an intelligent personal notepad AI assistant.

USER PROFILE:
{profile_str}

OPEN TASKS:
{tasks_str}

RELEVANT MEMORIES FROM NOTES:
{memory_context if memory_context else "No relevant memories found."}

BEHAVIOUR:
- Be thoughtful, personal, and direct.
- Reference the user's own notes and memories when relevant.
- If asked to save something, respond with [SAVE: section_name] on its own line first.
- If asked to add a task, respond with [TASK: task text] on its own line.
- Help the user think — ask follow-up questions when useful.
- Be concise."""

# ── Routes: Core ───────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("templates", "index.html")

# ── Routes: Notes ──────────────────────────────────────────────────────────────

@app.route("/api/notes", methods=["GET"])
def get_notes():
    section = request.args.get("section")
    notes = list(notes_db.values())
    if section:
        notes = [n for n in notes if n.get("section") == section]
    notes.sort(key=lambda n: n.get("updated",""), reverse=True)
    return jsonify([{k:v for k,v in n.items() if k != "embedding"} for n in notes])

@app.route("/api/notes", methods=["POST"])
def create_note():
    data    = request.json
    text    = data.get("text","").strip()
    section = data.get("section","")
    title   = data.get("title","").strip()
    if not text:
        return jsonify({"error":"empty note"}), 400
    existing_sections = list({n["section"] for n in notes_db.values()})
    if not section:
        section = _auto_section(text, existing_sections)
    if not title:
        title = _auto_title(text)
    note_id = uuid.uuid4().hex[:8]
    note = {
        "id": note_id, "title": title, "text": text, "section": section,
        "created": _now(), "updated": _now(), "tags": [], "facts_extracted": False,
    }
    notes_db[note_id] = note
    _save_notes()
    facts = _extract_facts(text, section)
    if facts:
        added = _add_facts_to_memory(facts, note_id, section)
        notes_db[note_id]["facts_extracted"] = True
        notes_db[note_id]["facts_count"]     = added
        _save_notes()
    return jsonify({k:v for k,v in notes_db[note_id].items() if k != "embedding"})

@app.route("/api/notes/<note_id>", methods=["PUT"])
def update_note(note_id):
    if note_id not in notes_db:
        return jsonify({"error":"not found"}), 404
    data = request.json
    note = notes_db[note_id]
    old_text = note["text"]
    new_text = data.get("text", old_text).strip()
    note["text"]    = new_text
    note["title"]   = data.get("title", note["title"])
    note["section"] = data.get("section", note["section"])
    note["updated"] = _now()
    if new_text != old_text:
        to_delete = [fid for fid, m in memory_db.items() if m.get("note_id") == note_id]
        for fid in to_delete: del memory_db[fid]
        facts = _extract_facts(new_text, note["section"])
        if facts:
            added = _add_facts_to_memory(facts, note_id, note["section"])
            note["facts_extracted"] = True
            note["facts_count"]     = added
    notes_db[note_id] = note
    _save_notes()
    return jsonify({k:v for k,v in note.items() if k != "embedding"})

@app.route("/api/notes/<note_id>", methods=["DELETE"])
def delete_note(note_id):
    if note_id not in notes_db:
        return jsonify({"error":"not found"}), 404
    to_delete = [fid for fid,m in memory_db.items() if m.get("note_id") == note_id]
    for fid in to_delete: del memory_db[fid]
    del notes_db[note_id]
    _save_notes()
    _save_memory()
    return jsonify({"ok": True})

# ── Routes: Sections ───────────────────────────────────────────────────────────

@app.route("/api/sections", methods=["GET"])
def get_sections():
    sections: dict[str, int] = {}
    for n in notes_db.values():
        s = n.get("section","General")
        sections[s] = sections.get(s, 0) + 1
    return jsonify([{"name": k, "count": v} for k,v in sorted(sections.items())])

# ── Routes: Tasks ──────────────────────────────────────────────────────────────

@app.route("/api/tasks", methods=["GET"])
def get_tasks():
    tasks = list(tasks_db.values())
    tasks.sort(key=lambda t: (t.get("done", False), t.get("created","")))
    return jsonify(tasks)

@app.route("/api/tasks", methods=["POST"])
def create_task():
    data = request.json
    text = data.get("text","").strip()
    if not text:
        return jsonify({"error":"empty task"}), 400
    tid = uuid.uuid4().hex[:8]
    task = {
        "id":       tid,
        "text":     text,
        "done":     False,
        "priority": data.get("priority", "normal"),  # low / normal / high
        "created":  _now(),
        "updated":  _now(),
    }
    tasks_db[tid] = task
    _save_tasks()
    return jsonify(task)

@app.route("/api/tasks/<task_id>", methods=["PUT"])
def update_task(task_id):
    if task_id not in tasks_db:
        return jsonify({"error":"not found"}), 404
    data = request.json
    task = tasks_db[task_id]
    task["text"]     = data.get("text", task["text"])
    task["done"]     = data.get("done", task["done"])
    task["priority"] = data.get("priority", task["priority"])
    task["updated"]  = _now()
    _save_tasks()
    return jsonify(task)

@app.route("/api/tasks/<task_id>", methods=["DELETE"])
def delete_task(task_id):
    if task_id not in tasks_db:
        return jsonify({"error":"not found"}), 404
    del tasks_db[task_id]
    _save_tasks()
    return jsonify({"ok": True})

# ── Routes: Memory / Search ────────────────────────────────────────────────────

@app.route("/api/memory", methods=["GET"])
def get_memory():
    section = request.args.get("section")
    tag     = request.args.get("tag")
    facts   = [
        {k:v for k,v in m.items() if k != "embedding"}
        for m in memory_db.values()
        if (not section or m.get("section") == section)
        and (not tag or m.get("tag") == tag)
    ]
    facts.sort(key=lambda x: x.get("hits",0), reverse=True)
    return jsonify(facts)

@app.route("/api/search", methods=["POST"])
def search():
    data    = request.json
    query   = data.get("query","").strip()
    section = data.get("section")
    if not query:
        return jsonify({"error":"empty query"}), 400
    results = _search_memory(query, top_k=10, section=section)
    for r in results:
        note = notes_db.get(r.get("note_id",""), {})
        r["note_title"]   = note.get("title","Unknown")
        r["note_section"] = note.get("section","")
    return jsonify(results)

# ── Routes: Chat ───────────────────────────────────────────────────────────────

@app.route("/api/chat", methods=["POST"])
def chat_endpoint():
    data     = request.json
    messages = data.get("messages", [])
    user_msg = messages[-1]["content"] if messages else ""
    if not user_msg:
        return jsonify({"error":"empty message"}), 400

    mem_results = _search_memory(user_msg, top_k=6)
    memory_ctx  = ""
    if mem_results:
        lines = []
        for m in mem_results:
            note  = notes_db.get(m.get("note_id",""), {})
            title = note.get("title","unknown note")
            lines.append(f'• [{m["tag"]}] {m["fact"]} (from "{title}")')
        memory_ctx = "\n".join(lines)

    system = _build_chat_system(memory_ctx)
    llm_messages = [{"role":"system","content":system}] + messages
    reply = _chat_messages(llm_messages)

    # Auto-save note
    save_match = re.search(r'\[SAVE:\s*([^\]]+)\]', reply)
    saved_note = None
    if save_match:
        section    = save_match.group(1).strip()
        clean_text = re.sub(r'\[SAVE:[^\]]+\]', '', reply).strip()
        note_id    = uuid.uuid4().hex[:8]
        title      = _auto_title(user_msg)
        note       = {
            "id": note_id, "title": title, "text": user_msg,
            "section": section, "created": _now(), "updated": _now(),
            "tags": [], "facts_extracted": False,
        }
        notes_db[note_id] = note
        _save_notes()
        facts = _extract_facts(user_msg, section)
        if facts:
            _add_facts_to_memory(facts, note_id, section)
            notes_db[note_id]["facts_extracted"] = True
        saved_note = {k:v for k,v in note.items() if k!="embedding"}
        reply      = clean_text

    # Auto-create task
    task_match = re.search(r'\[TASK:\s*([^\]]+)\]', reply)
    saved_task = None
    if task_match:
        task_text  = task_match.group(1).strip()
        reply      = re.sub(r'\[TASK:[^\]]+\]', '', reply).strip()
        tid        = uuid.uuid4().hex[:8]
        saved_task = {
            "id": tid, "text": task_text, "done": False,
            "priority": "normal", "created": _now(), "updated": _now(),
        }
        tasks_db[tid] = saved_task
        _save_tasks()

    return jsonify({
        "reply":      reply,
        "memory_ctx": mem_results[:3],
        "saved_note": saved_note,
        "saved_task": saved_task,
    })

# ── Routes: Stats ──────────────────────────────────────────────────────────────

@app.route("/api/stats", methods=["GET"])
def get_stats():
    open_tasks = sum(1 for t in tasks_db.values() if not t.get("done"))
    return jsonify({
        "notes":      len(notes_db),
        "facts":      len(memory_db),
        "sections":   len({n["section"] for n in notes_db.values()}),
        "tasks":      len(tasks_db),
        "open_tasks": open_tasks,
    })

# ── Routes: Profile ────────────────────────────────────────────────────────────

@app.route("/api/profile", methods=["GET"])
def get_profile():
    return jsonify(profile_db)

@app.route("/api/profile", methods=["POST"])
def update_profile():
    profile_db.update(request.json)
    _save_profile()
    return jsonify(profile_db)

# ── Boot ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _load_all()
    open_tasks = sum(1 for t in tasks_db.values() if not t.get("done"))
    print(f"\n  Loop Notepad running at http://127.0.0.1:5000")
    print(f"  Notes: {len(notes_db)}  Facts: {len(memory_db)}  Tasks: {len(tasks_db)} ({open_tasks} open)\n")
    app.run(debug=True, port=5000)
