# SpeakerRAGent

**A voice-anchored memory layer for LLMs.** SpeakerRAG recognises *who* is speaking from the sound of their voice, remembers what each person has said, and hands an LLM a structured **fact sheet** so it can answer questions about people, conversations and their emotions without any login, name or transcript from the user.

```
 audio + question ──► who is speaking? (voice embedding)
                     ├─► what did they say before? (semantic search)
                     ├─► who/what are they connected to? (knowledge graph)
                     └─► FACT SHEET ──► any LLM ──► grounded answer
```

The backend never has to produce the final answer itself: it returns the fact sheet and a ready-made prompt, so the answering LLM can be swapped freely. A local Qwen3-14B is also exposed through `/llm/generate` for self-contained demos.

---

## Features

- **Speaker identification from voice alone:** NVIDIA Titanet embeddings stored in ChromaDB. A probe clip is matched against every enrolled voice, and several probe files are reconciled into identities with union-find clustering.
- **One-pass audio understanding:** Voxtral Mini 3B (served with vLLM) returns transcription, language, gender, age bracket, vocal emotion and semantic emotion in a single call.
- **Semantic memory:** every utterance is embedded with `all-MiniLM-L6-v2` and retrieved by meaning, filtered to the identified speaker.
- **Knowledge graph:** a NetworkX graph of `speaker`, `utterance`, `entity` and `dialogue` nodes, with `SAID`, `MENTIONS`, `KNOWS`, `CONTAINS` and `HAS_PARTICIPANT` edges. An LLM extracts entities and typed facts, and an entity resolver de-duplicates them.
- **Question routing:** count questions ("how many times…"), ranking questions ("who shows joy most…") and participant questions ("who else was there…") go to graph aggregates instead of plain similarity search.
- **Multi-speaker conversations:** pyannote diarization plus Titanet clustering. Each cluster is matched against known voices, so people are recognised again in later recordings. A Teams/Meet `.vtt` transcript can replace diarization.
- **Text chat sessions:** user/LLM chat turns can be enrolled into the same memory.
- **Two Gradio front-ends:** a full research/evaluation UI, and a simplified Italian booth UI built for Maker Faire Rome.

---

## Repository layout

```
speaker_rag/                    Core library
  rag.py                        SpeakerRAG orchestrator: index_audio, index_conversation,
                                index_chat_session, build_context (the query pipeline)
  identification_service.py     Titanet embeddings + speaker collection in ChromaDB
  voxtral_extractor.py          Voxtral Mini 3B (vLLM): transcript + language/age/gender/emotion
  semantic_service.py           Sentence-transformer embeddings + semantic search
  diarization_service.py        pyannote diarization, VAD, clustering, VTT parsing
  graph_service.py              Knowledge graph (NetworkX, persisted as JSON)
  llm_extractor.py              Entity/fact extraction via the Claude API
  local_llm_extractor.py        Same interface, backed by local Qwen3-14B-AWQ
  entity_resolver.py            Entity de-duplication
  model_loader.py               Loads Titanet, MiniLM and Voxtral at startup
api/endpoints.py                FastAPI application
gradio_ui/app_ui.py             Research UI: enrollment, Q&A, graph, benchmarks (port 7860)
gradio_ui/rome_makefair_ui.py   Maker Faire booth UI: thin client, no GPU needed (port 7861)
tests/                          Benchmark generation + evaluation scripts
download_models.py              Pre-fetches Titanet + Voxtral at image build time
Dockerfile.cuda12               Recommended image (CUDA 12.8, needed by vLLM 0.13)
Dockerfile.cuda13               Older CUDA 13 image (does not work with vLLM)
gunicorn_conf.py                Gunicorn + Uvicorn worker on :8007
```

---

## Requirements

- An NVIDIA GPU. Voxtral, Titanet and Qwen3-14B-AWQ together need a large-memory card (Qwen3-14B-AWQ alone uses ~8 GB of VRAM).
- Docker with the NVIDIA Container Toolkit (recommended), or Python 3.12 with CUDA 12.8.
- A **Hugging Face token** with access to the gated `pyannote/speaker-diarization-3.1` model (only needed for conversation diarization).
- An **Anthropic API key** (optional), if you want entity extraction through Claude instead of the local Qwen model.

---

## Quick start (Docker)

```bash
# Build: downloads Titanet + Voxtral into the image
docker build -f Dockerfile.cuda12 -t speaker-rag .

# Run: the enrolled_data volume keeps ChromaDB + the knowledge graph across restarts
docker run --gpus all \
  -p 8007:8007 \
  -e HF_AUTH_TOKEN=hf_xxx \
  -v "$(pwd)/enrolled_data:/app/enrolled_data" \
  speaker-rag
```

The API is now served at `http://localhost:8007` and the interactive docs at `http://localhost:8007/docs`.

### Turn on the knowledge-graph extractor

The backend starts with the extractor in **`off`** mode. In this mode the graph only gets speaker nodes, and `/llm/generate` returns 409. Pick a mode:

```bash
# Local Qwen3-14B (~30 s once cached, ~10 min on first download)
curl -X POST localhost:8007/admin/extractor_mode \
     -H 'Content-Type: application/json' -d '{"mode": "local"}'

# …or the Claude API (set a key via /admin/llm_key or ANTHROPIC_API_KEY)
curl -X POST localhost:8007/admin/extractor_mode \
     -H 'Content-Type: application/json' -d '{"mode": "anthropic"}'
```

Utterances ingested while the extractor was off are queued. Run `POST /admin/dedupe_entities` to process that backlog.

### Run without Docker

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install --use-deprecated=legacy-resolver -r requirements-cuda12.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128
python download_models.py
export HF_AUTH_TOKEN=hf_xxx            # optional: DEVICE=cuda|cpu
gunicorn --config gunicorn_conf.py api.endpoints:app
```

---

## Using the API

### Enroll a speaker

```bash
curl -X POST localhost:8007/rag/index \
  -F "audios=@giulia.wav" -F "user_ids=Giulia"
```

Enrolling more clips under the same `user_id` strengthens that person's voice profile.

### Ask a question with a probe clip

```bash
curl -X POST localhost:8007/rag/retrieve \
  -F "audios=@unknown_voice.wav" \
  -F "question=Who is the speaker and where are they from?"
```

The response contains `fact_sheet` (who was matched, the probe's attributes, relevant past statements and graph facts) and `recommended_prompt`. Send the prompt to any LLM, or to the built-in one:

```bash
curl -X POST localhost:8007/llm/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "<recommended_prompt>", "max_new_tokens": 300}'
```

Without audio, `/rag/retrieve` works as a text-only query over the memory. Speaker names mentioned in the question are used as filters.

### Main endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness + whether models are loaded |
| `POST` | `/rag/index` | Enroll one or more single-speaker clips |
| `POST` | `/rag/index_conversation` | Enroll a multi-speaker recording (diarization, speaker map, or `.vtt`) |
| `POST` | `/rag/index_chat_session` | Enroll a text chat session |
| `POST` | `/rag/retrieve` | Build a fact sheet + prompt for a question (optional probe audio) |
| `GET` | `/rag/enrolled` | List enrolled speakers |
| `GET` | `/rag/graph_viz` | Speaker–entity graph for visualisation |
| `DELETE` | `/rag/clear` | Wipe ChromaDB and the knowledge graph |
| `GET`/`POST` | `/admin/extractor_mode` | Read / switch `off`, `local`, `anthropic` |
| `GET`/`POST`/`DELETE` | `/admin/llm_key` | Manage the Anthropic API key |
| `POST` | `/llm/generate` | Answer with local Qwen3-14B (`local` mode only) |
| `POST` | `/admin/dedupe_entities` | Entity resolution pass + flush the extraction backlog |
| `POST` | `/admin/probe_similarity` | Debug voice-similarity scores |
| `POST` | `/admin/reload_diarization` | Reload the pyannote pipeline |

Dataset-ingestion helpers for evaluation live under `/admin/ingest_meld`, `/admin/ingest_voxceleb`, `/admin/longmemeval/*` and `/admin/mlcslm/*`.

---

## Gradio front-ends

Both UIs talk to the backend over HTTP. `FASTAPI_URL` at the top of each file defaults to `http://127.0.0.1:8006`, which assumes an SSH port forward to a remote GPU server, for example:

```bash
ssh -L 8006:localhost:8007 user@gpu-server
```

Edit `FASTAPI_URL` if your backend is somewhere else.

**Research UI:** enrollment, Q&A, graph view, and the benchmark/evaluation runners.
```bash
python gradio_ui/app_ui.py          # http://localhost:7860
```

**Maker Faire booth UI:** a visitor-facing, Italian-language thin client with no torch dependency. It has four tabs: *Registrati* (enroll from mic or file, with automatic chunking of long audio), *Chiedi* (side-by-side answer with vs. without memory), *La memoria* (live graph) and *Regia* (operator controls: activate local mode, seed colleagues, reset).
```bash
pip install gradio requests pyvis librosa soundfile
python gradio_ui/rome_makefair_ui.py   # open http://localhost:7861
```
Browsers only allow microphone capture on a secure context, so open it on `localhost`, not a LAN IP.

---

## How a query works

1. Each probe clip is embedded with Titanet and stored temporarily.
2. It is compared with all enrolled voices (cosine similarity, threshold 0.45). Clips that match each other are merged with union-find so several files from one person resolve to one identity.
3. Voxtral extracts the probe's transcript and attributes.
4. The question is classified (`default`, `profile_count`, `profile_rank` or `dialogue_participants`).
5. Semantic search retrieves the identified speaker's relevant past statements, and the graph adds entity facts, emotion aggregates or dialogue participants depending on the route.
6. The fact sheet and recommended prompt are returned, and the temporary probe embeddings are deleted.

Persistent state lives in `enrolled_data/`: ChromaDB collections in `enrolled_data/chroma/` and the graph in `enrolled_data/knowledge_graph.json`.

---

## Evaluation

`tests/` contains the benchmark generators and runners. The runners call a backend that is already running:

| Script | Benchmark |
|---|---|
| `MELD_based_benchmark_generation_v*.py`, `MELD_v2_benchmark_evaluation.py` | Custom MELD Q&A benchmark (identity, emotion-grounded, semantic recall, graph reasoning, emotion profile) |
| `run_vox1_cli.py`, `eval_speaker_verification.py` | VoxCeleb1-O speaker verification: audio-LLM direct vs. RAG |
| `run_longmemeval_cli.py`, `run_longmemeval_llm_only_cli.py` | LongMemEval long-term memory |
| `run_mlcslm_*.py`, `analyze_mlcslm_results.py` | MLC-SLM multi-speaker conversational speech |
| `supermemory_benchmark_evaluation.py` | Supermemory-style memory benchmark |

Example:
```bash
python -m tests.run_vox1_cli --exp 2,3 --n-pairs 500
```

---

## Privacy note

SpeakerRAG stores **voiceprints**, which are biometric data. Enroll people only with their consent. There is currently no per-person delete endpoint: removing someone means `DELETE /rag/clear`.

---


