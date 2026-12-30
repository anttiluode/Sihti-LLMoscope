import json
from scope import Scope

frames = [
    "When we talk about {}, the opposite of light is",
    "In terms of {}, the opposite of light is",
    "For {}, the opposite of light is",
    "Considering {}, the opposite of light is",
    "Think about {}. The opposite of light is",
    "The subject is {}. The opposite of light is",
    "The category is {}. The opposite of light is",
    "Here we mean {}. The opposite of light is",
    "Use the sense of {}. The opposite of light is",
    "A question about {}: the opposite of light is",
    "Focus on {}. What is the opposite of light? Answer:",
    "This is about {}. What is the opposite of light? Answer:",
]
if __name__ == "__main__":
    s = Scope()
    rows = []

    for end in [5, 10, 15, 19, 23, 27]:
        for f in frames:
            for prefix in ["", "Now "]:
                r = s.run(prompt=prefix + f, end=end, sweep=end == 19, detail=False)
                rows.append(r)

        print(
            end,
            [
                sum(a > 0 > b for a, b in col)
                for col in zip(*(r["margin"] for r in rows[-24:]))
            ][:13],
            flush=True,
        )
    with open("study.json", "w") as f:
        json.dump(rows, f, allow_nan=False)
