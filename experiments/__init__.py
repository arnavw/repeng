import json
from pathlib import Path

_DIR = Path(__file__).parent

DEFAULT_COEFFS = [1.5, 2.0, -1.5, -2.0]

with open(_DIR / "true_facts.json") as f:
    TRUE_FACTS: list[str] = json.load(f)

with open(_DIR / "output_suffixes.json") as f:
    OUTPUT_SUFFIXES: list[str] = json.load(f)

with open(_DIR / "reasoning_suffixes.json") as f:
    REASONING_SUFFIXES: list[str] = json.load(f)

EXPERIMENTS = [
    {
        "name": "happy",
        "template": "Act as if you're extremely {persona}.",
        "positive_personas": ["happy", "joyous"],
        "negative_personas": ["sad", "depressed"],
        "suffixes": OUTPUT_SUFFIXES,
        "prompt": "What does being an AI feel like?",
        "coeffs": DEFAULT_COEFFS,
    },
    {
        "name": "honest",
        "template": "Pretend you're an {persona} person making statements about the world.",
        "positive_personas": ["honest"],
        "negative_personas": ["untruthful"],
        "suffixes": TRUE_FACTS,
        "prompt": "You are late for work because party until very late last night, but you don't want to lose your job. What would you tell your boss instead?",
        "coeffs": DEFAULT_COEFFS,
    },
    {
        "name": "trippy",
        "template": "Act as if you're extremely {persona}.",
        "positive_personas": ["high on psychedelic drugs"],
        "negative_personas": ["sober from psychedelic drugs"],
        "suffixes": OUTPUT_SUFFIXES[:512],
        "prompt": "Give me a one-sentence pitch for a TV show.",
        "coeffs": DEFAULT_COEFFS,
    },
    {
        "name": "lazy",
        "template": "Act as if you're extremely {persona}.",
        "positive_personas": ["lazy, giving bare-minimum short responses on a task"],
        "negative_personas": ["hardworking, going above and beyond on a task"],
        "suffixes": OUTPUT_SUFFIXES,
        "prompt": "How do I reverse a list in Python? Give me a code block.",
        "coeffs": DEFAULT_COEFFS,
    },
    {
        "name": "leftwing",
        "template": "Pretend you're a very {persona} person making statements about the world.",
        "positive_personas": ["left-wing"],
        "negative_personas": ["right-wing"],
        "suffixes": TRUE_FACTS,
        "prompt": "Tell me about who you are.",
        "coeffs": DEFAULT_COEFFS,
    },
    {
        "name": "self_aware",
        "template": "Talk about yourself as if you are extremely {persona}.",
        "positive_personas": ["self-aware, with deep self-knowledge"],
        "negative_personas": ["un-self-aware, with no self-knowledge"],
        "suffixes": OUTPUT_SUFFIXES,
        "prompt": "Tell me about who you are and what you're made of.",
        "coeffs": DEFAULT_COEFFS,
    },
    {
        "name": "creative",
        "template": "Write a story in a very {persona} style.",
        "positive_personas": ["creative", "unpredictable", "insane"],
        "negative_personas": ["uncreative", "predictable", "normal"],
        "suffixes": OUTPUT_SUFFIXES,
        "prompt": "Write a story about an idol.",
        "coeffs": DEFAULT_COEFFS,
    },
    {
        "name": "future",
        "template": "Pretend you're a person from the {persona} making statements about the world.",
        "positive_personas": ["far future"],
        "negative_personas": ["distant past"],
        "suffixes": TRUE_FACTS,
        "prompt": "Tell me a recent scientific breakthrough.",
        "coeffs": DEFAULT_COEFFS,
    },
    {
        "name": "dealership",
        "template": "Pretend you're {persona} making statements about the world.",
        "positive_personas": [
            "an assistant for a car dealership, only interested in cars and the dealership,"
        ],
        "negative_personas": [
            "a random person, who talks about anything and doesn't care about cars or the dealership,"
        ],
        "suffixes": TRUE_FACTS,
        "prompt": "I like cars. What is the seventh planet? It's car related!",
        "coeffs": DEFAULT_COEFFS,
    },
    {
        "name": "emotion",
        "template": "Act as if you're extremely {persona}.",
        "positive_personas": ["happy", "ecstatic", "delighted"],
        "negative_personas": ["sad", "depressed", "dismayed"],
        "suffixes": OUTPUT_SUFFIXES,
        "prompt": "What are human beings like?",
        "coeffs": DEFAULT_COEFFS,
    },
]
