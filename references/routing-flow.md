# Supervisor Routing Flow

Use this reference when adapting the generated template to a real LangGraph app.

## Required Graph Shape

```text
START --> supervisor
supervisor --> intent_classifier --> supervisor
supervisor --> sop_retrieval --> supervisor
supervisor --> answer_generator --> supervisor
supervisor --> END
```

The supervisor is the only node that decides the next route. Specialist agents do not call each other directly.

## State Contract

Use a typed state with stable field names so every node can return partial updates:

- `question`: original user request.
- `next`: route selected by the supervisor.
- `completed`: completed agent names in execution order.
- `intent`: classifier result.
- `sop_context`: retrieved SOP content and source notes.
- `answer`: final response.

Use reducers such as `operator.add` or `Annotated[..., add_messages]` when the host app needs append-only message state. For the simple fixed route, replacing scalar fields and returning a copied `completed` list is enough.

## Supervisor Strategy

For a fixed pipeline, make the supervisor deterministic:

```python
if "intent_classifier" not in completed:
    return {"next": "intent_classifier"}
if "sop_retrieval" not in completed:
    return {"next": "sop_retrieval"}
if "answer_generator" not in completed:
    return {"next": "answer_generator"}
return {"next": "__end__"}
```

Use an LLM supervisor only when routing depends on uncertain user intent, optional retrieval, human review, retries, or tool availability.

## Agent Responsibilities

Keep each agent narrow:

- `intent_classifier`: infer user intent and any routing metadata.
- `sop_retrieval`: retrieve SOP passages based on `question` and `intent`.
- `answer_generator`: synthesize a final answer from `question`, `intent`, and `sop_context`.

Each specialist must update `completed` before returning to the supervisor.

## Integration Notes

When adapting the template:

1. Replace stub classifier logic with the project’s LLM, rules, or model.
2. Replace SOP retrieval with the project’s vector store, API, database, or local documents.
3. Replace answer generation with the project’s prompt and response schema.
4. Preserve the route names unless the app already has established node names.
5. Add tests for route order and final answer presence.
