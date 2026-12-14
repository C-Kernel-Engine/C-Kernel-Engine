from tests.bienenelfe_replay.api import round_trip


class RecordedSession:
    def __init__(self):
        self.turns = []

    def count_tokens(self, prompt):
        return len(prompt)

    def generate(self, system, user, *, on_token, **kwargs):
        self.turns.append(user)
        raw = (
            '<tool_call>{"name":"get_weather","arguments":{"city":"Heidelberg"}}</tool_call>'
            if len(self.turns) == 1
            else "The temperature is 17.25°C."
        )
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
    assert result["answer"] == "The temperature is 17.25°C."
    assert len(session.turns) == 2
    ids = re.findall(r"call_\w+", session.turns[-1])
    assert len(ids) == 2 and ids[0] == ids[1]
    assert "17.25" not in session.turns[0] and "17.25" in session.turns[-1]
