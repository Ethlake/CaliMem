from __future__ import annotations

import pytest

from benchmark.core.domain import DOMAIN_REGISTRY, VlmDomain, get_domain
from benchmark.core.model_registry import MODEL_REGISTRY
from benchmark.core.task import discover_tasks, load_task_spec


def test_vlm_domain_registered_and_resolvable() -> None:
    domain = get_domain("vlm")
    assert isinstance(domain, VlmDomain)
    assert domain.name == "vlm"
    assert domain.required_columns == frozenset({"images", "texts"})
    assert "vlm" in DOMAIN_REGISTRY


def test_get_domain_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown domain"):
        get_domain("nope")


def test_registered_models_have_known_domains() -> None:
    # Every model's domain must be a registered domain; vlm-domain models carry
    # VLMEvalKit identity, text-domain models do not.
    for key, cfg in MODEL_REGISTRY.items():
        assert cfg.domain in DOMAIN_REGISTRY, f"{key} has unknown domain {cfg.domain!r}"
        if cfg.domain == "vlm":
            assert cfg.vlmeval_model_name, f"{key} (vlm) missing vlmeval_model_name"


def test_text_domain_registered() -> None:
    assert "text" in DOMAIN_REGISTRY
    assert get_domain("text").required_columns == frozenset({"messages"})


def test_task_yamls_resolve_to_known_domain() -> None:
    # Every task YAML that loads must resolve to a registered domain (default vlm)
    # and pass the load_task_spec domain==model.domain check. Tasks that fail for
    # *unrelated* pre-existing reasons (e.g. an unregistered model_key) must not
    # fail because of the domain check.
    for task_id, path in discover_tasks().items():
        try:
            spec = load_task_spec(path)
        except ValueError as exc:
            assert "domain" not in str(exc), f"{task_id} failed the domain check: {exc}"
            continue
        assert spec.domain in DOMAIN_REGISTRY, f"{task_id} -> unknown domain {spec.domain!r}"
