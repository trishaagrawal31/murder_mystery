# Murder at Blackwood Manor

A murder mystery you play in the terminal. Lord Arthur Blackwood is dead in his
study, a storm has sealed the manor, and you are the lead detective. The three
suspects are AI agents (Google Gemini, through `smolagents` and LiteLLM), each with
their own personality, secrets and memory. The clues, evidence rules and endings are
fixed in code, so the AI cannot change the solution.

## Setup

You need Python 3.10 or newer and a
[Gemini API key](https://aistudio.google.com/apikey).

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your key in .env
python multi_agent.py
```

Set `GEMINI_MODEL` in `.env` to use a different Gemini model.

## How to play

| Action | Example |
| --- | --- |
| Search for clues | `Inspect Study`, `Search Conservatory` |
| Question a suspect | `Question Julian: Where were you at 9:45?` |
| Ask a follow-up | `Did you hear anything?` |
| Switch suspect | `Dr. Aris, is anything missing?` |
| Review your clues | `Notes` |
| Make an accusation | `Accuse <suspect>: <your evidence>` |
| Leave | `Quit` |

To win, put both physical evidence and a witness's testimony to the killer. You must
have found both during your investigation. Three failed accusations and the killer
escapes. Progress is not saved when you quit.

## Tests

The tests use a scripted model, so they need no API key.

```bash
pip install -r requirements-dev.txt
python -m pytest
```
