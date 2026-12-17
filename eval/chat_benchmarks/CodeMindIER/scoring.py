"""The GPT/CodeQwen response parsing and comparison used by CodeMind IER.

Ported from scripts/parse_result.py at 0bd420121e146472987e7da2e5f04185f0ed0cf2.
Copyright (c) 2024 Intelligent CAT Lab. See LICENSE.upstream.
"""


def normalize_answer(text):
    text = text.replace("\n", "").replace(" ", "").replace('"', "'")
    if text.startswith(("'", "`")):
        text = text[1:]
    if text.endswith(("'", "`")):
        text = text[:-1]
    return text


def score_ier(output, expected):
    prediction = output.split("<<<Output>>>")[-1].split("[END-OF-RESPONSE]")[0]
    return {"correct": normalize_answer(prediction) == normalize_answer(expected),
            "prediction": prediction}

