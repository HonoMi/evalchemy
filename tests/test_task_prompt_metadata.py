from eval.task import extract_eval_prompt_metadata


def test_extract_eval_prompt_metadata_records_final_block_for_fewshot_prompt():
    prompt = """The following are multiple choice questions.

Question:
Demo question
Options:
A. demo
B. sample
Answer: The answer is \\boxed{(A)}.

Question:
Current question
Options:
A. current
B. other
Answer: Let's think step by step."""

    metadata = extract_eval_prompt_metadata(prompt)

    assert metadata["eval_prompt_block_count"] == 2
    assert metadata["eval_fewshot_count"] == 1
    assert metadata["eval_target_prompt"].startswith("Question:\nCurrent question")
    assert "Demo question" not in metadata["eval_target_prompt"]


def test_extract_eval_prompt_metadata_does_not_duplicate_single_block_prompt():
    prompt = "Question:\nOnly question\nAnswer:"

    metadata = extract_eval_prompt_metadata(prompt)

    assert metadata == {
        "eval_prompt_block_count": 1,
        "eval_fewshot_count": 0,
    }
