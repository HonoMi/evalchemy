import logging
from pathlib import Path
from typing import List, Optional

from eval.chat_benchmarks.df_mcq_common import DFMCQBenchmark


_REPO_ROOT = Path(__file__).resolve().parents[4]
_SOURCE_DATA_FILE = _REPO_ROOT / "data" / "outputs.task_generation" / "00.generate_mcq.py" / "2026-05-05.test-100" / "btch_sz=16" / "blck_sz=2048" / "dtst_nm=bouei_domain_bunsyo_2026-04-27" / "llm_nm=openai.gpt-5.4" / "mx_qstns=100" / "n_qstns_pr_blck=1" / "ovrlp_rt=0.1" / "prmpt_nm=2026-05-05_Morishita_MCQ" / "sd=0" / "mcq.json"


class DF_MCQ_test_100Benchmark(DFMCQBenchmark):
    """
    Local MCQ benchmark backed by a copied test-100 mcq.json dataset.
    """

    def __init__(
        self,
        data_file: Optional[str] = None,
        debug: bool = False,
        seed: List[int] = [0, 1234, 1234, 1234],
        max_tokens: int = 4096,
        logger: Optional[logging.Logger] = None,
        system_instruction: Optional[str] = None,
    ):
        super().__init__(
            task_name="DF_MCQ_test_100",
            data_file=data_file or str(Path(__file__).resolve().parent / "data" / "mcq.json"),
            source_data_file=str(_SOURCE_DATA_FILE),
            debug=debug,
            seed=seed,
            max_tokens=max_tokens,
            logger=logger,
            system_instruction=system_instruction,
        )
