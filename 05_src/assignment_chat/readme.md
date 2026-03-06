# Assignment 2 - `assignment_chat`

This project implements a conversational AI system with a Gradio chat interface and three services, aligned with the course labs/materials.

## Chat Client Personality

The assistant identity is **LabMate Norte**:
- practical and direct
- warm TA-style guidance
- checklist-driven, implementation-first answers

## Services Implemented

1. API service (`get_weather_brief`)
- Backend: Open-Meteo public APIs (geocoding + forecast).
- Behavior: converts structured API response into natural language (not verbatim JSON).
- File: `05_src/assignment_chat/services_api.py`

2. Semantic query service (`query_course_materials`)
- Dataset: `01_materials/labs/*.ipynb`.
- Retrieval: hybrid lexical + semantic ranking.
  - lexical: TF-IDF cosine
  - semantic: TF-IDF -> TruncatedSVD dense vectors cosine
  - final score: weighted blend
- Persistence: Chroma persistent client (`05_src/assignment_chat/chroma_db`).
- File: `05_src/assignment_chat/services_semantic.py`

3. Open-ended service (`build_course_study_path`)
- Purpose: produce a weekly study plan mapped to specific labs/slides.
- Built as a **function-calling tool** invoked by the model.
- File: `05_src/assignment_chat/services_study.py`

4. Web search service (built-in tool)
- Backend: OpenAI `web_search_preview` tool in Responses API.
- Behavior: when user asks for current/external info, the model can browse and answer.
- Wired in: `05_src/assignment_chat/main.py` (`_runtime_tools`)

5. MCP server connection (built-in tool)
- Backend: OpenAI MCP tool connection (`type: "mcp"`).
- Behavior: if `MCP_URL` is configured, the model can call tools exposed by that MCP server.
- Wired in: `05_src/assignment_chat/main.py` (`_runtime_tools`)

## Function Calling

The agent is configured with OpenAI function-calling tools:
- `get_weather_brief`
- `query_course_materials`
- `build_course_study_path`

And built-in tools:
- `web_search_preview`
- `mcp` (enabled when `MCP_URL` is set)

Main orchestration loop:
- file: `05_src/assignment_chat/main.py`
- executes tool calls and feeds outputs back to the model

## Guardrails

Implemented guardrails include:
- block attempts to reveal or modify system/developer prompt
- block responses on restricted topics:
  - cats or dogs
  - horoscopes or zodiac signs
  - Taylor Swift

Guardrails run before model execution:
- file: `05_src/assignment_chat/guardrails.py`

## Memory Handling

The Gradio chat passes conversation history to the backend.

For long conversations:
- keeps recent turns (`keep_turns=8`)
- compresses older user requests into a short memory note
- injects the note into model instructions

This demonstrates short-term memory management when context grows.

## Heavy Dependence on Course Content

The semantic service uses course labs directly as its primary knowledge base, especially topics from:
- embeddings and vector search (`02_3`, `02_4`, `02_5`, `02_6`)
- evaluation (`03_1`, `03_2`, `03_4`)
- tools and agents (`05_1`, `05_2`)
- MCP (`06_1`)

The study-path service explicitly maps user goals to these labs/slides.

## Run

From `05_src`:

```powershell
python -m assignment_chat.app
```

Requirements:
- One of:
  - direct OpenAI: `OPENAI_API_KEY=<real_key>`
  - course gateway (lab style): `API_GATEWAY_KEY=<key>` and optional `OPENAI_BASE_URL=<gateway_url>`
- Optional for MCP:
  - start an MCP server (example: `python -m static_mcp.server` from `05_src`)
  - expose with HTTPS (as in lab `06_1_mcp.ipynb`, e.g., ngrok)
  - set `MCP_URL=<https_url>/mcp` in `05_src/.secrets`

## Example Prompts

- API calling:
  - `Give me a quick weather brief for Toronto and suggest whether I should carry an umbrella.`

- Web search:
  - `What are the most recent OpenAI API updates this month? Give me a short summary with sources.`

- MCP server connection:
  - `Use the MCP server to call its greeting tool.`
