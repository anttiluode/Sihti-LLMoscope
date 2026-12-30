from study import frames, Scope, json

s = Scope()
demos = {str(e): s.run(end=e) for e in [5, 10, 15, 19, 20, 21, 22, 23, 27]}
for source in ["attention", "mlp", "state"]:
    demos[source] = s.run(
        prompt="When we talk about weight, the opposite of light is",
        source=source,
        region=[4, 4],
    )
with open("demo.js", "w") as f:
    f.write(
        "const captures=" + json.dumps(demos, separators=(",", ":"), allow_nan=False)
    )
rows = []
for word, cues, answers in [
    ("hard", ["texture", "difficulty"], ["soft", "easy"]),
    ("light", ["weight", "brightness"], ["heavy", "dark"]),
]:
    for end in [19, 20, 21, 22, 23]:
        for f in frames:
            for prefix in ["", "Now "]:
                rows.append(
                    s.run(
                        prompt=prefix + f.replace("light", word),
                        cues=cues,
                        answers=answers,
                        end=end,
                        controls=True,
                        detail=False,
                    )
                )
        print(
            word,
            end,
            [
                sum(a > 0 > b for a, b in col)
                for col in zip(*(r["margin"] for r in rows[-24:]))
            ],
            flush=True,
        )
        with open("controls.json", "w") as f:
            json.dump(rows, f, allow_nan=False)
