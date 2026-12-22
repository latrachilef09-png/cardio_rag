"""Le client LLM, testé SANS réseau grâce à un faux client Groq."""

from types import SimpleNamespace

from cardio_rag.generation.llm import GroqLLM


class FakeGroq:
    def __init__(self, reply):
        self.reply, self.n = reply, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.n += 1
        assert kwargs["temperature"] == 0.0
        assert [m["role"] for m in kwargs["messages"]] == ["system", "user"]
        msg = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_cache_evite_le_second_appel(tmp_path):
    fake = FakeGroq("Réponse [S1]")
    llm = GroqLLM(model="m", cache_dir=tmp_path, client=fake)
    assert llm("sys", "q") == "Réponse [S1]"
    assert llm("sys", "q") == "Réponse [S1]"
    assert fake.n == 1 and llm.calls == 1


def test_prompt_different_nouvel_appel(tmp_path):
    fake = FakeGroq("x")
    llm = GroqLLM(model="m", cache_dir=tmp_path, client=fake)
    llm("sys", "q1")
    llm("sys", "q2")
    assert fake.n == 2
