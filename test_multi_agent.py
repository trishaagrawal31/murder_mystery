"""Tests run against a scripted model, so they need no API key or network."""
from types import SimpleNamespace

import pytest

import multi_agent
from multi_agent import BlackwoodMystery, sounds_like_confession

TESTIMONY = "At 9:45 I saw Julian near the study."
PROOF = "Evelyn saw you near the study at 9:45, and there was cyanide in the wine."


class FakeModel:
    def __init__(self, reply="I have nothing to say."):
        self.reply = reply
        self.calls = []

    def generate(self, messages, **kwargs):
        self.calls.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(content=self.reply)


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def game(model):
    return BlackwoodMystery(model)


def gather_proof(game, model):
    game.handle("Inspect Study")
    model.reply = TESTIMONY
    game.handle("Question Lady Evelyn: What did you see?")
    model.reply = "Preposterous."


@pytest.mark.parametrize(
    "command, clue",
    [
        ("[Inspect Study]", "cyanide_wine"),
        ("[Inspect Study] / [Inspect Wine Glass]", "cyanide_wine"),
        ("inspect wine glass", "cyanide_wine"),
        ("Search Billiard Room", "unused_billiard_room"),
        ("Search Medical Cabinet", "missing_vial"),
        ("Search Conservatory", "divorce_contract"),
    ],
)
def test_searching_finds_clues(game, command, clue):
    game.handle(command)
    assert game.state.discovered_clues == {clue}
    assert multi_agent.CLUES[clue] in game.handle("notes")


@pytest.mark.parametrize(
    "command, suspect, prompt",
    [
        ("[Question Dr. Aris]", "Dr. Aris", None),
        ("Question Julian: Where were you?", "Julian", "Where were you?"),
        ("Question Julian where were you?", "Julian", "where were you?"),
        ("ask Evelyn about Julian", "Lady Evelyn", "What can you tell me about Julian"),
        ("Dr. Aris, did Evelyn call you?", "Dr. Aris", "did Evelyn call you?"),
        ("Hello Julian", "Julian", None),
        ("Where was the doctor?", "Dr. Aris", "Where was the doctor?"),
    ],
)
def test_routing(game, model, command, suspect, prompt):
    assert game.handle(command).startswith(f"[AI: {suspect}]")
    sent = model.calls[-1][-1]["content"]
    assert sent == (prompt or "The detective asks for your account of the evening.")


def test_follow_up_mentioning_another_suspect_stays_with_active_one(game, model):
    game.handle("Question Lady Evelyn")
    model.reply = TESTIMONY
    assert game.handle("Did you see Julian near the study?").startswith("[AI: Lady Evelyn]")
    assert "evelyn_saw_julian" in game.state.discovered_clues
    assert game.handle("Julian, where were you?").startswith("[AI: Julian]")


def test_suspects_remember_only_their_own_conversation(game, model):
    game.handle("Question Julian: First?")
    game.handle("Question Dr. Aris: Other?")
    game.handle("Question Julian: Second?")
    assert [m["content"] for m in model.calls[-1][1:]] == [
        "First?", "I have nothing to say.", "Second?",
    ]


@pytest.mark.parametrize(
    "command", [f"Confront Julian: {PROOF}", f"Accuse Julian: {PROOF}", f"Julian, {PROOF}"]
)
def test_proof_solves_the_case(game, model, command):
    gather_proof(game, model)
    assert "CASE SOLVED" in game.handle(command)
    assert game.state.outcome == "solved"


def test_unearned_proof_does_not_solve_the_case(game):
    game.handle(f"Confront Julian: {PROOF}")
    assert game.state.outcome is None


def test_three_failed_accusations_lose(game):
    for remaining in (2, 1):
        reply = game.handle("Accuse Dr. Aris: your vial is missing")
        assert f"Accusations left: {remaining}" in reply
    assert "CASE FAILED" in game.handle("Accuse Lady Evelyn: the divorce")
    assert game.state.outcome == "failed"


def test_accusation_without_evidence_is_free(game):
    assert "state your evidence" in game.handle("Accuse Julian")
    assert game.state.failed_accusations == 0


def test_api_failure_costs_nothing_and_hides_key(game, model, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sekrit")
    model.reply = RuntimeError("bad key sekrit cyanide")
    reply = game.handle("Accuse Dr. Aris: your vial is missing")
    assert "[redacted]" in reply and "sekrit" not in reply
    assert game.state.failed_accusations == 0
    assert not game.state.discovered_clues


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I killed him.", True),
        ("I slipped cyanide into the glass.", True),
        ("Yes, I'm the killer.", True),
        ("I did not kill him.", False),
        ("You think I killed him? Absurd.", False),
        ("You think I would lie? Fine. I killed him.", True),
    ],
)
def test_confession_detection(text, expected):
    assert sounds_like_confession(text) is expected


def test_premature_confession_is_replaced(game, model):
    model.reply = "I poisoned Arthur."
    assert "I did not kill Arthur" in game.handle("Question Julian")


def test_main_stops_when_solved(monkeypatch, capsys):
    commands = iter(["Inspect Study", "Question Evelyn", f"Confront Julian: {PROOF}"])
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(multi_agent, "load_dotenv", lambda: None)
    monkeypatch.setattr(multi_agent, "LiteLLMModel", lambda **kwargs: FakeModel(TESTIMONY))
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    multi_agent.main()
    assert capsys.readouterr().out.rstrip().endswith("Well done, Detective.")
