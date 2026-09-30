import os
import shlex
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
HELPER = REPO_ROOT / "scripts" / "slurm" / "apptainer_identity.sh"


def write_fixture(tmp_path: Path, *, passwd: str, group: str) -> tuple[Path, Path]:
    passwd_path = tmp_path / "passwd.fixture"
    group_path = tmp_path / "group.fixture"
    passwd_path.write_text(passwd, encoding="utf-8")
    group_path.write_text(group, encoding="utf-8")
    return passwd_path, group_path


def run_identity_prepare(
    tmp_path: Path,
    passwd_source: Path,
    group_source: Path,
    *,
    nss_name: str = "nss",
) -> tuple[subprocess.CompletedProcess[str], Path]:
    nss_dir = tmp_path / nss_name
    cmd = (
        "set -euo pipefail; "
        f"source {shlex.quote(str(HELPER))}; "
        "slurm_apptainer_identity_prepare "
        f"{shlex.quote(str(tmp_path / ('suite-' + nss_name)))} "
        f"{shlex.quote(str(tmp_path / ('home-' + nss_name)))} "
        f"{shlex.quote(str(nss_dir))}"
    )
    env = os.environ.copy()
    env["BENCH_APPTAINER_PASSWD_SOURCE"] = str(passwd_source)
    env["BENCH_APPTAINER_GROUP_SOURCE"] = str(group_source)
    result = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, nss_dir


def agent_passwd_line() -> str:
    return f"agent:x:{os.getuid()}:{os.getgid()}:agent:/home/agent:/bin/bash"


def agent_group_line() -> str:
    return f"agent:x:{os.getgid()}:"


def test_identity_prepare_preserves_system_users_and_appends_agent(tmp_path):
    passwd_source, group_source = write_fixture(
        tmp_path,
        passwd=(
            "root:x:0:0:root:/root:/bin/bash\n"
            "slurm:x:123:123:SLURM User:/var/lib/slurm:/sbin/nologin\n"
            "munge:x:991:991:MUNGE User:/var/lib/munge:/sbin/nologin\n"
        ),
        group=(
            "root:x:0:\n"
            "slurm:x:123:\n"
            "munge:x:991:\n"
        ),
    )

    result, nss_dir = run_identity_prepare(tmp_path, passwd_source, group_source)

    assert result.returncode == 0, result.stderr
    passwd_lines = (nss_dir / "passwd").read_text(encoding="utf-8").splitlines()
    group_lines = (nss_dir / "group").read_text(encoding="utf-8").splitlines()
    assert "slurm:x:123:123:SLURM User:/var/lib/slurm:/sbin/nologin" in passwd_lines
    assert "munge:x:991:991:MUNGE User:/var/lib/munge:/sbin/nologin" in passwd_lines
    assert agent_passwd_line() in passwd_lines
    assert group_lines.count(agent_group_line()) == 1
    assert "slurm:x:123:" in group_lines
    assert "munge:x:991:" in group_lines


def test_identity_prepare_reuses_generated_files_without_duplicate_agent(tmp_path):
    passwd_source, group_source = write_fixture(
        tmp_path,
        passwd=(
            "root:x:0:0:root:/root:/bin/bash\n"
            "slurm:x:123:123:SLURM User:/var/lib/slurm:/sbin/nologin\n"
        ),
        group="root:x:0:\nslurm:x:123:\n",
    )
    first_result, first_nss = run_identity_prepare(
        tmp_path, passwd_source, group_source, nss_name="first"
    )
    assert first_result.returncode == 0, first_result.stderr

    second_result, second_nss = run_identity_prepare(
        tmp_path,
        first_nss / "passwd",
        first_nss / "group",
        nss_name="second",
    )

    assert second_result.returncode == 0, second_result.stderr
    passwd_lines = (second_nss / "passwd").read_text(encoding="utf-8").splitlines()
    group_lines = (second_nss / "group").read_text(encoding="utf-8").splitlines()
    assert passwd_lines.count(agent_passwd_line()) == 1
    assert group_lines.count(agent_group_line()) == 1
    assert "slurm:x:123:123:SLURM User:/var/lib/slurm:/sbin/nologin" in passwd_lines
    assert "slurm:x:123:" in group_lines


def test_identity_prepare_rejects_conflicting_agent_passwd(tmp_path):
    passwd_source, group_source = write_fixture(
        tmp_path,
        passwd=(
            "root:x:0:0:root:/root:/bin/bash\n"
            f"agent:x:{os.getuid() + 1}:{os.getgid()}:agent:/home/agent:/bin/bash\n"
        ),
        group="root:x:0:\n",
    )

    result, _ = run_identity_prepare(tmp_path, passwd_source, group_source)

    assert result.returncode != 0
    assert "conflicting agent passwd entry" in result.stderr


def test_identity_prepare_rejects_conflicting_agent_group(tmp_path):
    passwd_source, group_source = write_fixture(
        tmp_path,
        passwd=f"root:x:0:0:root:/root:/bin/bash\n{agent_passwd_line()}\n",
        group=f"root:x:0:\nagent:x:{os.getgid() + 1}:\n",
    )

    result, _ = run_identity_prepare(tmp_path, passwd_source, group_source)

    assert result.returncode != 0
    assert "conflicting agent group entry" in result.stderr


def test_clear_inherited_bind_env_unsets_apptainer_and_singularity_binds():
    cmd = (
        "set -euo pipefail; "
        f"source {shlex.quote(str(HELPER))}; "
        "export APPTAINER_BIND=/workspace; "
        "export APPTAINER_BINDPATH=/workspace; "
        "export SINGULARITY_BIND=/workspace; "
        "export SINGULARITY_BINDPATH=/workspace; "
        "slurm_apptainer_clear_inherited_bind_env; "
        "for name in APPTAINER_BIND APPTAINER_BINDPATH SINGULARITY_BIND SINGULARITY_BINDPATH; do "
        "  if [[ -n ${!name:-} ]]; then echo \"$name=${!name}\"; fi; "
        "done"
    )

    result = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_check_absolute_shebang_accepts_existing_interpreter(tmp_path):
    interpreter = tmp_path / "python"
    script = tmp_path / "curation-train"
    interpreter.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    script.write_text(f"#!{interpreter}\nprint('ok')\n", encoding="utf-8")
    interpreter.chmod(0o755)
    script.chmod(0o755)
    cmd = (
        "set -euo pipefail; "
        f"source {shlex.quote(str(HELPER))}; "
        f"slurm_apptainer_check_absolute_shebang {shlex.quote(str(script))}"
    )

    result = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_check_absolute_shebang_rejects_missing_absolute_interpreter(tmp_path):
    script = tmp_path / "curation-train"
    missing_interpreter = tmp_path / "missing-python"
    script.write_text(f"#!{missing_interpreter}\nprint('stale')\n", encoding="utf-8")
    script.chmod(0o755)
    cmd = (
        "set -euo pipefail; "
        f"source {shlex.quote(str(HELPER))}; "
        f"slurm_apptainer_check_absolute_shebang {shlex.quote(str(script))}"
    )

    result = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "stale shebang" in result.stderr


def test_validate_train_venv_checks_console_script_shebangs(tmp_path):
    train_venv = tmp_path / "curation-train"
    bin_dir = train_venv / "bin"
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python"
    python.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    for name in ["curation-train", "accelerate"]:
        script = bin_dir / name
        script.write_text(f"#!{python}\n", encoding="utf-8")
        script.chmod(0o755)
    cmd = (
        "set -euo pipefail; "
        f"source {shlex.quote(str(HELPER))}; "
        f"slurm_apptainer_validate_train_venv {shlex.quote(str(train_venv))}"
    )

    result = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
