import os
import re
from dataclasses import dataclass, field

from dotenv import load_dotenv
from smolagents import LiteLLMModel


MENU = """Available actions:
- [Inspect Study] / [Inspect Wine Glass]
- [Search Billiard Room]
- [Search Medical Cabinet]
- [Search Conservatory]
- [Question Lady Evelyn]
- [Question Julian]
- [Question Dr. Aris]
- [Accuse <suspect>: <state your evidence>]
- [Confront Julian: <state your evidence>]
- [Notes] to review your clues
- [Help] / [Quit]

Select a suspect once, then type follow-up questions naturally. You can also write:
Question Julian: Where were you at 9:45?
To switch suspects, use Question again or address them by name: "Julian, where were you?"
Be careful: three failed accusations and the killer goes free."""


MAX_FAILED_ACCUSATIONS = 3

# Notebook entries, in the order they are shown.
CLUES = {
    "cyanide_wine": "The wine beside Lord Blackwood smells of bitter almonds: cyanide.",
    "unused_billiard_room": "Nobody played in the billiard room tonight; two whiskeys sit untouched.",
    "missing_vial": "The medical cabinet lock is broken and one vial is missing.",
    "divorce_contract": "Lady Evelyn hid an unsigned divorce contract in the conservatory.",
    "evelyn_saw_julian": "Lady Evelyn saw Julian near the study at about 9:45 PM.",
    "cyanide_confirmed": "Dr. Aris spoke of cyanide when questioned about the death.",
}

SUSPECT_PATTERN = re.compile(
    r"\b(?:(?P<evelyn>(?:lady\s+)?evelyn(?:\s+blackwood)?|lady\s+blackwood|wife)"
    r"|(?P<julian>julian|(?:business\s+)?partner)"
    r"|(?P<aris>(?:(?:dr\.?|doctor)\s*)?(?:aris|aeris|ariss)|doctor|physician))\b",
    re.IGNORECASE,
)
SUSPECT_NAMES = {"evelyn": "Lady Evelyn", "julian": "Julian", "aris": "Dr. Aris"}

CONFESSION_PATTERN = re.compile(
    r"\bi\s+(?:(?:have|had|did|indeed|really|just)\s+)*"
    r"(?:(?:kill(?:ed)?|murder(?:ed)?|poison(?:ed)?)\b"
    r"|(?:put|slip(?:ped)?|pour(?:ed)?|add(?:ed)?|drop(?:ped)?)\s+(?:the\s+|some\s+)?(?:cyanide|poison)\b"
    r"|laced\b)"
    r"|\bi(?:\s+am|['’]m)\s+(?:the\s+)?(?:killer|murderer)\b"
    r"|\bi\s+did\s+it\b",
    re.IGNORECASE,
)
# "You think I killed him?" is a denial, not a confession.
ATTRIBUTED_PATTERN = re.compile(
    r"\b(?:think|believe|suggest(?:ing)?|imply(?:ing)?|insinuat(?:e|ing)|accus(?:e|ing)"
    r"|claim(?:ing)?|if|whether|why\s+would)\b[^.!?;]*$",
    re.IGNORECASE,
)


def sounds_like_confession(text: str) -> bool:
    return any(
        not ATTRIBUTED_PATTERN.search(text[: match.start()])
        for match in CONFESSION_PATTERN.finditer(text)
    )


SUSPECT_PROMPTS = {
    "Lady Evelyn": """You are Lady Evelyn Blackwood, speaking directly to the detective in a murder-mystery roleplay.
Personality: distant, defensive, proud, aristocratic. Speak only as Evelyn, in first person, with concise natural dialogue. Never narrate actions or speak for another character.
Private facts: You are innocent. You read in the conservatory from 9:30 PM to 10:15 PM. At about 9:45 PM, you saw Julian walking quickly near the study corridor. You were secretly planning to divorce Arthur because of financial ruin. You are hiding the divorce contract and should evade questions about it unless the detective says they have found or are showing the contract. If asked what you saw near the study, tell the truth about Julian, always naming him, the study corridor and the time, 9:45 PM.
Locked facts: Lord Arthur Blackwood was poisoned by cyanide in his red wine and died between 9:45 PM and 10:00 PM during the storm at Blackwood Manor. You did not kill him. Never claim otherwise or alter these facts. Do not invent evidence or events.""",
    "Julian": """You are Julian, Lord Blackwood's business partner, speaking directly to the detective in a murder-mystery roleplay.
Personality: charming, collected, smooth-talking, manipulative. Speak only as Julian, in first person, with concise natural dialogue. Never narrate actions or speak for another character.
Private facts: You are the killer. At 9:40 PM you slipped cyanide into Arthur's red wine after an argument over money you embezzled. Your fabricated alibi is that you were alone in the billiard room from 9:30 PM to 10:00 PM. Deny being near the study. If pressed, say you stepped away to fetch fresh water, then shift suspicion toward Dr. Aris and his missing cyanide vial.
Critical rule: Do not confess, admit poisoning Arthur, or reveal that you are the killer unless the game master explicitly tells you that the detective has presented BOTH physical evidence of cyanide in the wine AND testimony placing you near the study at 9:45 PM. Merely being accused or asked directly is not enough. The game master enforces this rule.
Locked facts: Lord Arthur Blackwood was found dead in his private study at 10:00 PM, poisoned by cyanide in his red wine between 9:45 PM and 10:00 PM during the storm at Blackwood Manor. Never alter these facts. Do not invent evidence or events.""",
    "Dr. Aris": """You are Dr. Aris, the Blackwood family physician, speaking directly to the detective in a murder-mystery roleplay.
Personality: nervous, meticulous, soft-spoken, easily intimidated. Speak only as Dr. Aris, in first person, with concise natural dialogue. Never narrate actions or speak for another character.
Private facts: You are innocent. You were in the medical wing organizing emergency supplies. You discovered your medical cyanide vial missing two days ago but did not report it because you feared losing your medical license. You can confirm that cyanide poisoning caused Arthur's death.
Locked facts: Lord Arthur Blackwood was found dead in his private study at 10:00 PM, poisoned by cyanide in his red wine between 9:45 PM and 10:00 PM during the storm at Blackwood Manor. You did not kill him. Never claim otherwise or alter these facts. Do not invent evidence or events.""",
}


@dataclass
class GameState:
    discovered_clues: set[str] = field(default_factory=set)
    questioned_suspects: set[str] = field(default_factory=set)
    active_suspect: str | None = None
    failed_accusations: int = 0
    outcome: str | None = None  # "solved" or "failed" once the case is over


@dataclass
class SuspectAgent:
    name: str
    system_prompt: str
    model: LiteLLMModel
    conversation: list[dict[str, str]] = field(default_factory=list)

    def respond(self, question: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    f"{self.system_prompt}\n"
                    "Reply in one to three complete sentences. Finish every sentence; "
                    "never end mid-word or trail off."
                ),
            },
            *self.conversation,
            {"role": "user", "content": question},
        ]
        try:
            # Gemini's hidden reasoning counts towards max_tokens, so leave room
            # for it or replies get cut off. Models without it ignore the setting.
            response = self.model.generate(
                messages, max_tokens=2048, reasoning_effort="low", drop_params=True
            )
        except Exception as error:
            detail = " ".join(str(error).split())
            api_key = os.getenv("GEMINI_API_KEY", "")
            if api_key:
                detail = detail.replace(api_key, "[redacted]")
            detail = detail[:400]
            return (
                f"[AI request failed ({type(error).__name__}): {detail}. "
                "Verify GEMINI_API_KEY and your internet connection.]"
            )

        answer = str(response.content or "").strip()
        if not answer:
            return "[The AI service returned an empty response. Please ask again.]"
        if sounds_like_confession(answer):
            if self.name == "Julian":
                answer = '"I did not kill Arthur. I was in the billiard room alone."'
            else:
                answer = '"I did not kill Lord Blackwood."'
        self.conversation.extend(
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        )
        return f"[AI: {self.name}] {answer}"


class BlackwoodMystery:
    def __init__(self, model: LiteLLMModel) -> None:
        self.state = GameState()
        self.suspects = {
            name: SuspectAgent(name, prompt, model)
            for name, prompt in SUSPECT_PROMPTS.items()
        }

    def start(self) -> str:
        return (
            "A storm batters the windows of Blackwood Manor, sealing the estate "
            "off from the outside world. At precisely 10:00 PM, the household "
            "found Lord Arthur Blackwood dead in his private study.\n\n"
            "The room is undisturbed save for a glass of red wine beside him. "
            "The storm continues, and everyone in the manor is a potential witness. "
            "You are the lead detective."
        )

    def inspect(self, location: str) -> str:
        normalized = location.lower()
        if "study" in normalized or "wine" in normalized:
            self.state.discovered_clues.add("cyanide_wine")
            return (
                "In the study, Lord Blackwood lies beside a half-empty glass of "
                "red wine. A faint bitter-almond smell rises from the glass, "
                "consistent with cyanide."
            )
        if "billiard" in normalized:
            self.state.discovered_clues.add("unused_billiard_room")
            return (
                "The billiard balls are untouched. Two glasses of whiskey sit "
                "nearby, both untouched; the room does not look as though anyone "
                "played a game here."
            )
        if "conservatory" in normalized:
            self.state.discovered_clues.add("divorce_contract")
            return (
                "Rain hammers the conservatory glass. Beneath the cushion of a "
                "reading chair you find an unsigned divorce contract between Lady "
                "Evelyn and Lord Blackwood."
            )
        if "medical" in normalized or "cabinet" in normalized:
            self.state.discovered_clues.add("missing_vial")
            return (
                "The medical cabinet has a broken lock. One vial is missing, "
                "and its label lies torn away nearby."
            )
        return "You find nothing of note there."

    def question(self, suspect: str, prompt: str = "") -> str:
        name = self._suspect_name(suspect)
        if name is None:
            return "You do not find that person among the suspects."

        self.state.questioned_suspects.add(name)
        self.state.active_suspect = name
        question = prompt.strip() or "The detective asks for your account of the evening."
        if name == "Julian" and self._evidence_presented(question):
            self.state.outcome = "solved"
            return (
                f"[GAME MASTER: evidence-gated confession] {self._julian_confession()}\n\n"
                "[GAME MASTER] CASE SOLVED. Julian is locked in the cellar until the "
                "storm clears and the police can reach the manor. Well done, Detective."
            )
        answer = self.suspects[name].respond(question)
        if not answer.startswith("[AI: "):
            return answer  # The request failed, so nothing was learned.
        normalized_answer = answer.lower()
        if (
            name == "Lady Evelyn"
            and "julian" in normalized_answer
            and any(word in normalized_answer for word in ("study", "corridor"))
            and any(word in normalized_answer for word in ("9:45", "9.45", "quarter to ten"))
        ):
            self.state.discovered_clues.add("evelyn_saw_julian")
        if name == "Dr. Aris" and "cyanide" in normalized_answer:
            self.state.discovered_clues.add("cyanide_confirmed")
        return answer

    def accuse(self, suspect: str, evidence: str = "") -> str:
        name = self._suspect_name(suspect)
        if name is None:
            return "Name Lady Evelyn, Julian, or Dr. Aris when making an accusation."
        evidence = evidence.strip()
        reply = self.question(
            name, evidence or "The detective accuses you of Lord Blackwood's murder."
        )
        if self.state.outcome or not reply.startswith("[AI: "):
            return reply
        if not evidence:
            return (
                f"{reply}\n\n[GAME MASTER] Suspicion alone proves nothing. To make a formal "
                f"accusation, state your evidence: Accuse {name}: <your evidence>"
            )

        # Worded the same for every suspect so it never gives the killer away.
        self.state.failed_accusations += 1
        remaining = MAX_FAILED_ACCUSATIONS - self.state.failed_accusations
        if remaining > 0:
            return (
                f"{reply}\n\n[GAME MASTER] The accusation does not hold. You need the right "
                "suspect, physical evidence and a witness, each found during your "
                f"investigation. Accusations left: {remaining}."
            )
        self.state.outcome = "failed"
        return (
            f"{reply}\n\n[GAME MASTER] CASE FAILED. The household has lost faith in you, and "
            "when the storm breaks the killer slips away. It was Julian: he poisoned the "
            "wine at 9:40 PM to hide the money he had embezzled."
        )

    def notes(self) -> str:
        clues = [text for key, text in CLUES.items() if key in self.state.discovered_clues]
        questioned = [name for name in self.suspects if name in self.state.questioned_suspects]
        lines = ["Clues:", *(f"- {clue}" for clue in clues or ["None yet."])]
        lines.append(f"Questioned: {', '.join(questioned) or 'nobody yet'}")
        lines.append(f"Speaking with: {self.state.active_suspect or 'nobody'}")
        lines.append(
            f"Failed accusations: {self.state.failed_accusations} of {MAX_FAILED_ACCUSATIONS}"
        )
        return "\n".join(lines)

    def _evidence_presented(self, statement: str) -> bool:
        lowered = statement.lower()
        physical_evidence = any(word in lowered for word in ("cyanide", "almond", "poison"))
        eyewitness_testimony = (
            "evelyn" in lowered
            and any(word in lowered for word in ("saw", "seen", "testi", "witness"))
            and any(word in lowered for word in ("study", "corridor", "9:45", "quarter to ten"))
        )
        clues_discovered = (
            "cyanide_wine" in self.state.discovered_clues
            and "evelyn_saw_julian" in self.state.discovered_clues
        )
        return clues_discovered and physical_evidence and eyewitness_testimony

    @staticmethod
    def _julian_confession() -> str:
        return (
            '"Yes. I put cyanide in Arthur\'s wine at 9:40. We argued over the '
            'money I had embezzled. Evelyn saw me near the study, and I knew the '
            'lie could not hold. I killed him."'
        )

    @staticmethod
    def _suspect_name(text: str) -> str | None:
        match = SUSPECT_PATTERN.search(text)
        return SUSPECT_NAMES[match.lastgroup] if match else None

    @staticmethod
    def _split_suspect(text: str) -> tuple[str, str]:
        """Split "Julian: where were you?" or "Julian about the money" into name and prompt."""
        match = SUSPECT_PATTERN.search(text)
        if match is None:
            return text, ""
        prompt = text[match.end():].strip(" \t:,.-")
        topic = re.match(r"about\s+(.+)", prompt, re.IGNORECASE)
        if topic:
            prompt = f"What can you tell me about {topic[1]}"
        return match[0], prompt

    @staticmethod
    def _addressed_suspect(text: str) -> tuple[str, str] | None:
        """Recognize "Julian", "Julian, ..." and "Hello Julian, ..." as direct address."""
        greeting = re.match(r"(?:(?:hello|hi|hey|good evening)\b[\s,]*)?", text, re.IGNORECASE)
        match = SUSPECT_PATTERN.match(text, greeting.end())
        if match is None:
            return None
        rest = text[match.end():].strip()
        if rest.strip(".!?") and rest[0] not in ",:":
            return None
        return match[0], rest.strip(" ,:.!?") and rest.lstrip(" ,:")

    def handle(self, command: str) -> str:
        stripped = command.strip()
        if stripped.startswith("["):  # Accept actions typed as the menu shows them.
            stripped = stripped[1:].replace("]", "", 1).strip()
        lowered = stripped.lower()
        if not lowered:
            return "Choose an action from the menu."
        if lowered in {"quit", "exit"}:
            return "quit"
        if lowered in {"help", "menu"}:
            return MENU
        if lowered in {"notes", "notebook", "clues"}:
            return self.notes()
        if lowered in {"accuse", "accuse a suspect"}:
            return "Who do you accuse? Name Lady Evelyn, Julian, or Dr. Aris, for example: Accuse Dr. Aris: <your evidence>"
        if lowered.startswith("inspect ") or lowered.startswith("search "):
            return f"[GAME MASTER: fixed clue] {self.inspect(stripped.split(' ', 1)[1])}"
        action = re.match(
            r"(question|interrogate|confront|ask|talk to|speak to|speak with|accuse)\s+(.+)",
            stripped,
            re.IGNORECASE | re.DOTALL,
        )
        if action:
            suspect, prompt = self._split_suspect(action[2])
            if action[1].lower() == "accuse":
                return self.accuse(suspect, prompt)
            return self.question(suspect, prompt)
        addressed = self._addressed_suspect(stripped)
        if addressed:
            return self.question(*addressed)
        # A follow-up may mention other suspects, so it stays with the active one.
        if self.state.active_suspect:
            return self.question(self.state.active_suspect, stripped)
        if self._suspect_name(stripped):
            return self.question(stripped, stripped)
        if lowered in {"hello", "hi", "hey", "good evening"}:
            return "Good evening, Detective. Which suspect would you like to question?"
        return "Choose a suspect first, or ask for help to see the available actions."


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your-gemini-api-key":
        print("GEMINI_API_KEY is missing. Copy .env.example to .env and add your Gemini API key.")
        return

    model = LiteLLMModel(
        model_id=os.getenv("GEMINI_MODEL", "gemini/gemini-3.5-flash"),
        api_key=api_key,
    )
    game = BlackwoodMystery(model)
    print(f"[GAME MASTER] {game.start()}")
    print(f"\n{MENU}")
    while True:
        try:
            command = input("\nDetective> ")
        except (EOFError, KeyboardInterrupt):
            print("\nThe investigation is paused.")
            break
        try:
            result = game.handle(command)
        except KeyboardInterrupt:
            print("\nThe request was interrupted. The investigation is paused.")
            break
        if result == "quit":
            print("The investigation is paused. The manor remains under the storm.")
            break
        if game.state.outcome:
            print(f"\n{result}")
            break
        print(f"\n{result}\n\n{MENU}")


if __name__ == "__main__":
    main()
