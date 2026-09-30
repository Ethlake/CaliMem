from pathlib import Path

from benchmark.tools.session import Session


def write_training_task(tmp_path: Path) -> Path:
    task_path = tmp_path / "task.resolved.yaml"
    task_path.write_text(
        """\
task:
  task_id: retry_test
  goal: "Test finetune retry behavior"
  target_rows: 1
  model_key: smolvlm-256m
  model_name_or_path: /fake/model
  training_stage: finetuning
  target_evals: [MMVet]
  default_submission_dir: curated/final_submission
  training_config:
    max_steps: 1
    save_steps: 1
    logging_steps: 1
    num_processes: 1
    warmup_ratio: 0.0
    timeout_seconds: 30
  eval_config:
    benchmarks: [MMVet]
    judge_model: exact_matching
    timeout_seconds: 30
  dataset:
    dataset_id: test_ds
    local_path: /fake/dataset
    image_column: images
    text_column: texts
""",
        encoding="utf-8",
    )
    return task_path


def make_session(tmp_path: Path) -> Session:
    session = Session(write_training_task(tmp_path), run_dir=tmp_path / "run")
    submission_dir = tmp_path / "submission"
    submission_dir.mkdir()
    session.last_submission_path = str(submission_dir)
    return session


def test_failed_finetune_cache_does_not_block_retry(tmp_path, monkeypatch):
    session = make_session(tmp_path)
    calls = []

    def fake_run_curation_train(tc, job_id, output_dir, method):
        calls.append(job_id)
        if len(calls) == 1:
            return {
                "status": "failed",
                "job_id": job_id,
                "model_path": str(output_dir),
                "metrics": {},
                "error": "first attempt failed",
            }
        return {
            "status": "completed",
            "job_id": job_id,
            "model_path": str(output_dir),
            "metrics": {},
            "error": None,
        }

    monkeypatch.setattr(session, "_run_curation_train", fake_run_curation_train)

    first = session._tool_submit_finetune()
    second = session._tool_submit_finetune()

    assert first["status"] == "failed"
    assert second["status"] == "completed"
    assert calls == [first["job_id"], second["job_id"]]
    assert first["job_id"] != second["job_id"]
    assert session.finetune_model_path == second["model_path"]


def test_completed_finetune_cache_is_reused_for_same_submission(tmp_path, monkeypatch):
    session = make_session(tmp_path)
    calls = []

    def fake_run_curation_train(tc, job_id, output_dir, method):
        calls.append(job_id)
        return {
            "status": "completed",
            "job_id": job_id,
            "model_path": str(output_dir),
            "metrics": {},
            "error": None,
        }

    monkeypatch.setattr(session, "_run_curation_train", fake_run_curation_train)

    first = session._tool_submit_finetune()
    second = session._tool_submit_finetune()

    assert first["status"] == "completed"
    assert second == first
    assert calls == [first["job_id"]]
    assert session.finetune_model_path == first["model_path"]


def test_warmup_ratio_reaches_finetune_runner(tmp_path, monkeypatch):
    session = make_session(tmp_path)
    seen = {}

    def fake_run_curation_train(tc, job_id, output_dir, method):
        seen["warmup_ratio"] = tc.warmup_ratio
        return {
            "status": "completed",
            "job_id": job_id,
            "model_path": str(output_dir),
            "metrics": {},
            "error": None,
        }

    monkeypatch.setattr(session, "_run_curation_train", fake_run_curation_train)

    result = session._tool_submit_finetune()

    assert result["status"] == "completed"
    assert seen["warmup_ratio"] == 0.0
