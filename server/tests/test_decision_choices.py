import pytest


def test_state_scoring_and_busy_recovery():
    client = pytest.importorskip("fastapi.testclient")
    from server.decision.choices import create_app

    def score(state):
        if state == "nested":
            assert submit(state="other").status_code == 503
        return {"winner": state}

    with client.TestClient(create_app(score)) as http:
        def submit(**kwargs):
            return http.post("/v1/decisions", json=kwargs)

        assert submit(state=" ").status_code == 400
        assert submit(state="one", checkpoint="remote").status_code == 422
        assert submit(state="nested").status_code == 200
        assert submit(state="new").json() == {"winner": "new"}
