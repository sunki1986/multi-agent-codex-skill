# LangGraph Multi-Agent SOP Assistant

A modular, multi-agent assistant for answering HR, Finance, and IT policy questions using LangGraph, LangChain, and OpenAI. The assistant classifies user queries, retrieves relevant SOPs from a JSON knowledge base, and generates clear, user-facing answers.

## Features

- **Supervisor agent** orchestrates workflow and routing.
- **Intent classifier agent** determines the relevant department (HR, Finance, IT).
- **SOP retrieval agent** fetches the most relevant SOP entry from a JSON file.
- **Answer generator agent** produces a concise answer using LLM reasoning.
- **Shared state** tracks messages, query, department, SOP, answer, and execution order.
- **Tool-based routing** for modular, interpretable agent logic.

## Project Structure

```
.env
pyproject.toml
sop_assistant.py
policy/
  sops.json
agents/
  openai.yaml
references/
  routing-flow.md
```

## Setup

1. **Install dependencies** (requires Python 3.12+ and [uv](https://github.com/astral-sh/uv)):
   ```sh
   uv pip install -r pyproject.toml
   ```

2. **Configure OpenAI API**:
   - Copy `.env.example` to `.env` and add your OpenAI API key:
     ```
     OPENAI_API_KEY=sk-...
     OPENAI_MODEL=gpt-4o-mini
     ```

3. **Review or edit SOPs** in `policy/sops.json`.

## Usage

Run the assistant with a question:

```sh
uv run python sop_assistant.py "How do I claim travel expenses?"
```

Example queries:
- "Can I work remotely next month?"
- "How do I submit an expense claim?"
- "My laptop was stolen, what should I do?"

## Implementation Overview

- All logic is in `sop_assistant.py`.
- The assistant uses a LangGraph workflow:
  ```
  START
    -> supervisor
    -> intent_classifier
    -> supervisor
    -> sop_retrieval
    -> supervisor
    -> answer_generator
    -> supervisor
    -> END
  ```
- Tools:
  - `classify_department`: maps queries to HR, Finance, or IT.
  - `retrieve_sop`: fetches SOP content from JSON.
  - `summarize_sop`: generates a user-facing answer.

## Customization

- Add or edit SOPs in `policy/sops.json`.
- Adjust prompt logic or department keywords in `sop_assistant.py`.

## Testing

Run syntax and smoke tests:

```sh
python -m py_compile sop_assistant.py

uv run python sop_assistant.py "Can I work remotely next month?"
uv run python sop_assistant.py "How do I submit an expense claim?"
uv run python sop_assistant.py "My laptop was stolen, what should I do?"
```

## References

- [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
- [Routing flow reference](references/routing-flow.md)
- [Skill description](SKILL.md)

---

© 2024
