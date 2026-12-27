import pytest
from evals.run_evals import run_eval_suite


@pytest.mark.asyncio
async def test_offline_eval_suite_passes_all_cases():
    summary = await run_eval_suite(mode="offline")
    assert summary["total_cases"] == 6
    assert summary["passed_cases"] == 6
    assert summary["pass_rate"] == 1.0
    assert summary["tool_selection_accuracy"] == 1.0
