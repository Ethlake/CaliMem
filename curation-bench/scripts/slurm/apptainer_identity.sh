#!/usr/bin/env bash

# Shared Apptainer identity helpers for Slurm launch scripts.
#
# The launch scripts use --cleanenv, and cluster users may be LDAP/SSSD-only
# identities that are absent from the static /etc/passwd file visible inside
# the container. Generate suite-local passwd/group files from the current static
# namespace, then add the contained agent identity. This preserves scheduler
# accounts such as slurm/munge while making the caller uid/gid resolvable.

slurm_apptainer_clear_inherited_bind_env() {
    unset APPTAINER_BIND
    unset APPTAINER_BINDPATH
    unset SINGULARITY_BIND
    unset SINGULARITY_BINDPATH
}

slurm_apptainer_check_absolute_shebang() {
    if [[ $# -ne 1 ]]; then
        echo "usage: slurm_apptainer_check_absolute_shebang <script>" >&2
        return 2
    fi

    local script=$1
    local first_line
    local interpreter

    if [[ ! -x "$script" ]]; then
        echo "expected executable script: $script" >&2
        return 1
    fi

    IFS= read -r first_line < "$script" || true
    case "$first_line" in
        '#!'/*)
            interpreter=${first_line#\#!}
            interpreter=${interpreter%%[[:space:]]*}
            if [[ ! -x "$interpreter" ]]; then
                echo "stale shebang in $script: interpreter is not executable: $interpreter" >&2
                return 1
            fi
            ;;
    esac
}

slurm_apptainer_validate_train_venv() {
    if [[ $# -ne 1 ]]; then
        echo "usage: slurm_apptainer_validate_train_venv <train_venv>" >&2
        return 2
    fi

    local train_venv=$1
    local python_bin=$train_venv/bin/python

    if [[ ! -x "$python_bin" ]]; then
        echo "missing training venv python: $python_bin" >&2
        echo "Run scripts/slurm/sync_vendor_venvs.sh on a login or visual node." >&2
        return 1
    fi
    if ! "$python_bin" -c 'import curation_train' >/dev/null 2>&1; then
        echo "training venv cannot import curation_train: $train_venv" >&2
        echo "Run scripts/slurm/sync_vendor_venvs.sh on a login or visual node." >&2
        return 1
    fi
    if ! "$python_bin" -c 'import accelerate' >/dev/null 2>&1; then
        echo "training venv cannot import accelerate: $train_venv" >&2
        echo "Run scripts/slurm/sync_vendor_venvs.sh on a login or visual node." >&2
        return 1
    fi
    if ! slurm_apptainer_check_absolute_shebang "$train_venv/bin/curation-train"; then
        echo "Run scripts/slurm/sync_vendor_venvs.sh on a login or visual node." >&2
        return 1
    fi
    if ! slurm_apptainer_check_absolute_shebang "$train_venv/bin/accelerate"; then
        echo "Run scripts/slurm/sync_vendor_venvs.sh on a login or visual node." >&2
        return 1
    fi
}

slurm_apptainer_identity_prepare() {
    if [[ $# -ne 3 ]]; then
        echo "usage: slurm_apptainer_identity_prepare <suite_dir> <home_host_dir> <nss_dir>" >&2
        return 2
    fi

    local suite_dir=$1
    local home_host_dir=$2
    local nss_dir=$3
    local uid
    local gid
    local passwd_source
    local group_source

    uid=$(id -u)
    gid=$(id -g)
    if [[ -z "$uid" || -z "$gid" ]]; then
        echo "failed to resolve current uid/gid" >&2
        return 1
    fi
    passwd_source=${BENCH_APPTAINER_PASSWD_SOURCE:-/etc/passwd}
    group_source=${BENCH_APPTAINER_GROUP_SOURCE:-/etc/group}

    BENCH_APPTAINER_SUITE_DIR=$suite_dir
    BENCH_APPTAINER_HOME_HOST=$home_host_dir
    BENCH_APPTAINER_NSS_DIR=$nss_dir
    BENCH_APPTAINER_PASSWD_FILE=$nss_dir/passwd
    BENCH_APPTAINER_GROUP_FILE=$nss_dir/group
    BENCH_APPTAINER_HOME_BIND=$home_host_dir:/home/agent
    BENCH_APPTAINER_PASSWD_BIND=$BENCH_APPTAINER_PASSWD_FILE:/etc/passwd:ro
    BENCH_APPTAINER_GROUP_BIND=$BENCH_APPTAINER_GROUP_FILE:/etc/group:ro

    export BENCH_APPTAINER_SUITE_DIR
    export BENCH_APPTAINER_HOME_HOST
    export BENCH_APPTAINER_NSS_DIR
    export BENCH_APPTAINER_PASSWD_FILE
    export BENCH_APPTAINER_GROUP_FILE
    export BENCH_APPTAINER_HOME_BIND
    export BENCH_APPTAINER_PASSWD_BIND
    export BENCH_APPTAINER_GROUP_BIND

    export APPTAINERENV_USER=agent
    export APPTAINERENV_LOGNAME=agent
    export APPTAINERENV_USERNAME=agent
    export APPTAINERENV_LNAME=agent

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        return 0
    fi
    if [[ ! -r "$passwd_source" ]]; then
        echo "passwd source is not readable: $passwd_source" >&2
        return 1
    fi
    if [[ ! -r "$group_source" ]]; then
        echo "group source is not readable: $group_source" >&2
        return 1
    fi

    mkdir -p "$home_host_dir" "$nss_dir"

    local passwd_tmp
    local group_tmp
    local passwd_state
    local group_state
    passwd_tmp=$(mktemp "$nss_dir/passwd.XXXXXX")
    group_tmp=$(mktemp "$nss_dir/group.XXXXXX")

    cat "$passwd_source" > "$passwd_tmp"
    cat "$group_source" > "$group_tmp"

    passwd_state=$(
        awk -F: -v uid="$uid" -v gid="$gid" '
            $1 == "agent" {
                count += 1
                if ($3 == uid && $4 == gid && $6 == "/home/agent" && $7 == "/bin/bash") {
                    matching += 1
                }
            }
            END {
                if (count == 0) {
                    print "missing"
                } else if (count == 1 && matching == 1) {
                    print "matching"
                } else {
                    print "conflict"
                }
            }
        ' "$passwd_tmp"
    )
    case "$passwd_state" in
        missing)
            if [[ -s "$passwd_tmp" && -n "$(tail -c 1 "$passwd_tmp")" ]]; then
                printf '\n' >> "$passwd_tmp"
            fi
            printf 'agent:x:%s:%s:agent:/home/agent:/bin/bash\n' "$uid" "$gid" >> "$passwd_tmp"
            ;;
        matching)
            ;;
        *)
            echo "conflicting agent passwd entry in $passwd_source" >&2
            rm -f "$passwd_tmp" "$group_tmp"
            return 1
            ;;
    esac

    group_state=$(
        awk -F: -v gid="$gid" '
            $1 == "agent" {
                count += 1
                if ($3 == gid) {
                    matching += 1
                }
            }
            END {
                if (count == 0) {
                    print "missing"
                } else if (count == 1 && matching == 1) {
                    print "matching"
                } else {
                    print "conflict"
                }
            }
        ' "$group_tmp"
    )
    case "$group_state" in
        missing)
            if [[ -s "$group_tmp" && -n "$(tail -c 1 "$group_tmp")" ]]; then
                printf '\n' >> "$group_tmp"
            fi
            printf 'agent:x:%s:\n' "$gid" >> "$group_tmp"
            ;;
        matching)
            ;;
        *)
            echo "conflicting agent group entry in $group_source" >&2
            rm -f "$passwd_tmp" "$group_tmp"
            return 1
            ;;
    esac

    chmod 0644 "$passwd_tmp" "$group_tmp"
    mv "$passwd_tmp" "$BENCH_APPTAINER_PASSWD_FILE"
    mv "$group_tmp" "$BENCH_APPTAINER_GROUP_FILE"
}

slurm_apptainer_cache_prepare() {
    if [[ $# -ne 2 ]]; then
        echo "usage: slurm_apptainer_cache_prepare <torchinductor_cache_dir> <triton_cache_dir>" >&2
        return 2
    fi

    BENCH_APPTAINER_TORCHINDUCTOR_CACHE_DIR=$1
    BENCH_APPTAINER_TRITON_CACHE_DIR=$2
    export BENCH_APPTAINER_TORCHINDUCTOR_CACHE_DIR
    export BENCH_APPTAINER_TRITON_CACHE_DIR
    export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$BENCH_APPTAINER_TORCHINDUCTOR_CACHE_DIR
    export APPTAINERENV_TRITON_CACHE_DIR=$BENCH_APPTAINER_TRITON_CACHE_DIR

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        return 0
    fi

    mkdir -p "$BENCH_APPTAINER_TORCHINDUCTOR_CACHE_DIR" "$BENCH_APPTAINER_TRITON_CACHE_DIR"
}

slurm_apptainer_identity_print_exports() {
    local name
    for name in \
        APPTAINERENV_USER \
        APPTAINERENV_LOGNAME \
        APPTAINERENV_USERNAME \
        APPTAINERENV_LNAME \
        APPTAINERENV_TORCHINDUCTOR_CACHE_DIR \
        APPTAINERENV_TRITON_CACHE_DIR
    do
        if [[ -n "${!name:-}" ]]; then
            printf 'export %s=%q\n' "$name" "${!name}"
        fi
    done
}

slurm_apptainer_identity_print_exec_args() {
    local indent=${1:-}
    printf '%s--home %q \\\n' "$indent" "$BENCH_APPTAINER_HOME_BIND"
    printf '%s--bind %q \\\n' "$indent" "$BENCH_APPTAINER_PASSWD_BIND"
    printf '%s--bind %q \\\n' "$indent" "$BENCH_APPTAINER_GROUP_BIND"
}
