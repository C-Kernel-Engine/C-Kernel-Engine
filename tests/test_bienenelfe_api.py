import json
from pathlib import Path

from tests.bienenelfe_replay.api import round_trip


CAPTURE = json.loads(
    (Path(__file__).resolve().parents[1] / "version/v8/bienenelfe/evidence/api.json").read_text()
)


class RecordedSession:
    def __init__(self):
        self.turns = []

    def count_tokens(self, prompt):
        return len(prompt)

    def generate(self, system, user, *, on_token, **kwargs):
        self.turns.append(user)
        raw = CAPTURE["raw"][len(self.turns) - 1]
        on_token(1, raw)
        return dict(prompt_tokens=12, generated_tokens=1, stop_reason=1)

    def cancel(self):
        pass

    def close(self):
        pass


def test_chat_completion_tool_follow_up():
    import re

    session = RecordedSession()
    template = """{% for message in messages %}{{message.role}} {{message.content}} {{message.get('tool_calls', [])|tojson}} {{message.get('tool_call_id','')}}{% endfor %}"""
    result = round_trip(session, template)
    assert result == {"request": CAPTURE["request"], "answer": CAPTURE["answer"]}
    assert len(session.turns) == 2
    ids = re.findall(r"call_\w+", session.turns[-1])
    assert len(ids) == 2 and ids[0] == ids[1]
    assert "17.25" not in session.turns[0] and "17.25" in session.turns[-1]
