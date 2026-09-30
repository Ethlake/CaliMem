"""Compatibility shims for optional VLMEvalKit result-transfer helpers.

This vendored VLMEvalKit snapshot imports these helpers unconditionally from
``run.py``, but the helper module is absent in the local tree. The curation
bench smoke and standard validation paths do not need official submission-file
conversion, so keep import-time behavior intact and fail explicitly only if a
conversion-only dataset path is requested.
"""

from __future__ import annotations


def MMMU_result_transfer(result_file: str) -> str:
    raise NotImplementedError(
        "MMMU_TEST result transfer is unavailable in this vendored VLMEvalKit "
        f"snapshot. Cannot convert result file: {result_file}"
    )


def MMTBench_result_transfer(result_file: str, **_: object) -> str:
    raise NotImplementedError(
        "MMT-Bench submission transfer is unavailable in this vendored "
        f"VLMEvalKit snapshot. Cannot convert result file: {result_file}"
    )
