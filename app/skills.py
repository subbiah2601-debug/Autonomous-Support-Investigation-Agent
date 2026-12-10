from pathlib import Path


DIRECTORY = Path(__file__).resolve().parents[1] / "skills"


def load(name, state):
    instructions = (DIRECTORY / f"{name}.md").read_text(encoding="utf8")
    used = list(dict.fromkeys([*state.get("skills", []), name]))
    return instructions, used
