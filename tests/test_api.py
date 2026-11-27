from fastapi.testclient import TestClient

import api


def test_answer_endpoint_returns_answer_and_source_references(monkeypatch):
    monkeypatch.setattr(api, "get_rag_services", lambda: ("embedder", "store", "llm"))
    monkeypatch.setattr(
        api,
        "retrieve",
        lambda *args, **kwargs: [
            {
                "id": "chunk-1",
                "content": "Support is open weekdays from 08:00 to 18:00 UTC.",
                "metadata": {"source": "support_hours.txt", "page": 0},
                "similarity": 0.91,
            }
        ],
    )
    monkeypatch.setattr(api, "generate_answer", lambda *args: "Support is open weekdays.")

    response = TestClient(api.app).post(
        "/answer",
        json={"question": "When is support open?", "top_k": 3},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "Support is open weekdays."
    assert payload["sources"] == [
        {
            "id": "chunk-1",
            "source": "support_hours.txt",
            "page": 0,
            "similarity": 0.91,
        }
    ]
