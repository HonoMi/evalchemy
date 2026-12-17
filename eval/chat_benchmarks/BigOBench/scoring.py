"""Official complexity equality plus class-then-problem macro aggregation."""
from collections import defaultdict
from statistics import mean
import re

from .official_complexity import equality_complexities, get_complexity_order, get_number_variables


def score_complexity(output, expected):
    # Match the pinned upstream extraction, including its handling of parentheses.
    text = output.replace("{", "").replace("}", "")
    if "<think>" in text and "</think>" in text:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    candidates = re.findall(r"o\(.*?\)", text.lower())
    prediction = candidates[-1].replace(" ", "").strip() if candidates else ""
    return {"correct": bool(prediction) and equality_complexities(prediction, expected), "prediction": prediction}


def aggregate_complexities(examples):
    """Return scores on the upstream 0--100 scale; retain all problem classes."""
    dimensions = defaultdict(lambda: defaultdict(dict))
    for example in examples:
        classes = dimensions[example["dimension"]][example["problem_id"]]
        label = example["answer"]
        for existing in classes:
            if equality_complexities(existing, label):
                label = existing
                break
        classes.setdefault(label, []).extend(example["correct"])
    metrics = {}
    for dimension, problems in dimensions.items():
        scores, best_scores, all_scores = [], [], []
        for classes in problems.values():
            scores.append(mean(mean(values) for values in classes.values()))
            best = min(classes, key=lambda label: (get_complexity_order(label), get_number_variables(label)))
            best_scores.append(mean(classes[best]))
            # Upstream aligns sampled responses across classes before all@1.
            all_scores.append(mean(all(values[index] for values in classes.values())
                                   for index in range(min(map(len, classes.values())))))
        prefix = f"complexity_prediction/{dimension}"
        metrics.update({f"{prefix}/pass_at_1": 100 * mean(scores),
                        f"{prefix}/best_at_1": 100 * mean(best_scores),
                        f"{prefix}/all_at_1": 100 * mean(all_scores),
                        f"{prefix}/num_problems": len(problems)})
    return metrics

