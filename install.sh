#!/usr/bin/env bash
# Lisa Harness installer for Linux/macOS
#
# Installs the `lisa` CLI as a uv tool, creates ~/.lisa/.env for the selected
# model providers, seeds a starter session context (~/.lisa/config/
# session_context.md), and bootstraps the model manifest via `lisa models
# discover` + `lisa models apply`. After this script, `lisa` works from any
# directory — no checkout, no `uv run`.
#
# Usage examples:
#   curl -fsSL https://raw.githubusercontent.com/Lisa-Harness/lisa-cli/main/install.sh | bash
#   curl -fsSL ... | bash -s -- --provider ollama,openai
#   curl -fsSL ... | bash -s -- --provider anthropic --no-verify
#   curl -fsSL ... | bash -s -- --clean          # purge then reinstall
#   curl -fsSL ... | bash -s -- --clean --reset  # purge state too
#
# The installer auto-detects execution mode:
#   - Piped (curl ... | bash): defaults to --source pypi
#   - File (./install.sh): defaults to --source local with --lisa-repo ../lisa --cli-repo .
#
# Published releases are the piped default; git and local sources remain available:
#   curl -fsSL ... | bash -s --                          # PyPI source (default for piped)
#   curl -fsSL ... | bash -s -- --source git             # GitHub checkouts
#   ./install.sh                                         # local source (default for file)
#   ./install.sh --source local --lisa-repo /home/me/Code/lisa

set -euo pipefail

# --- Detect execution mode (piped vs file) -----------------------------------
# When piped (curl ... | bash): $0 is "bash"/"-bash", or BASH_SOURCE differs.
# When file (./install.sh): $0 is the script path and BASH_SOURCE[0] == $0.
if [[ "${BASH_SOURCE[0]:-}" != "${0}" ]] || [[ "$0" == "bash" ]] || [[ "$0" == "-bash" ]]; then
    EXECUTED_FROM_PIPE=true
else
    EXECUTED_FROM_PIPE=false
fi

# --- Parameter parsing -------------------------------------------------------

# Install source: "pypi", "git", or "local". Default: pypi when piped, local
# when run as file.
# Local mode defaults: lisa-repo=../lisa, cli-repo=.
if $EXECUTED_FROM_PIPE; then
    SOURCE="${LISA_SOURCE:-pypi}"
else
    SOURCE="${LISA_SOURCE:-local}"
fi
LISA_REPO="${LISA_GIT_REPO:-}"
CLI_REPO="${LISA_CLI_REPO:-}"
INSTALLER_DIR=""
if [[ -f "${BASH_SOURCE[0]:-}" ]]; then
    INSTALLER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

# Set local defaults when running as file (not piped) and no explicit values given
if ! $EXECUTED_FROM_PIPE && [[ "$SOURCE" == "local" ]]; then
    [[ -n "$LISA_REPO" ]] || LISA_REPO="../lisa"
    [[ -n "$CLI_REPO" ]] || CLI_REPO="."
fi

# Default provider: ollama. Accepts comma-separated list.
IFS=',' read -ra PROVIDERS <<< "${LISA_PROVIDER:-ollama}"

SKIP_DIAGNOSTICS=false

# --clean: remove what the install owns outside uv's receipts (packs venv,
# pack lock) and let uv remove the CLI tool itself. --reset: drop the seeded
# model manifest and session context so the install re-seeds them.
DO_CLEAN=false
DO_RESET=false
CLI_MODE=keep
CLI_VALUE=""
FRAMEWORK_MODE=keep
FRAMEWORK_VALUE=""
VERSION_HELPER=""
VERSION_HELPER_TEMP=""

set_cli_selection() {
    [[ "$CLI_MODE" == keep ]] || { printf 'Choose only one CLI version option\n' >&2; exit 2; }
    CLI_MODE="$1"
    CLI_VALUE="$2"
}

set_framework_selection() {
    [[ "$FRAMEWORK_MODE" == keep ]] || { printf 'Choose only one framework version option\n' >&2; exit 2; }
    FRAMEWORK_MODE="$1"
    FRAMEWORK_VALUE="$2"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --source)         SOURCE="$2";         shift 2 ;;
        --lisa-repo)      LISA_REPO="$2";      shift 2 ;;
        --cli-repo)       CLI_REPO="$2";       shift 2 ;;
        --provider)       IFS=',' read -ra PROVIDERS <<< "$2"; shift 2 ;;
        --no-verify)      SKIP_DIAGNOSTICS=true; shift ;;
        --clean)          DO_CLEAN=true;         shift ;;
        --reset)          DO_RESET=true;         shift ;;
        --version|--pin|--channel|--ref)
            [[ $# -ge 2 && -n "$2" ]] || { printf '%s requires a value\n' "$1" >&2; exit 2; }
            set_cli_selection "${1#--}" "$2"; shift 2 ;;
        --latest)         set_cli_selection latest ""; shift ;;
        --framework-version|--framework-pin|--framework-channel|--framework-ref)
            [[ $# -ge 2 && -n "$2" ]] || { printf '%s requires a value\n' "$1" >&2; exit 2; }
            set_framework_selection "${1#--framework-}" "$2"; shift 2 ;;
        --framework-latest) set_framework_selection latest ""; shift ;;
        --help|-h)
            cat <<HELP
Usage: install.sh [OPTIONS]

Install the Lisa CLI as a uv tool and configure model providers. After this
script, \`lisa\` works from anywhere — no repo checkout, no \`uv run\`.

The installer auto-detects execution mode:
  - Piped (curl ... | bash): defaults to --source pypi
  - File (./install.sh): defaults to --source local with --lisa-repo ../lisa --cli-repo .

Options:
  --source MODE           Install source: "pypi", "git", or "local".
                          Default: pypi (piped), local (file).
                          Also settable via \$LISA_SOURCE.
  --lisa-repo DIR         Local checkout of the framework repo (lisa) for
                          --source local. Default (file mode): ../lisa.
                          Also settable via \$LISA_GIT_REPO.
  --cli-repo DIR          Local checkout of the CLI repo (defaults to
                          DIR/../lisa-cli relative to --lisa-repo).
                          Default (file mode): .
  --provider LIST         Comma-separated provider(s): ollama,openai,azure_openai,
                          anthropic,google,openrouter,aws (default: \$LISA_PROVIDER or ollama)
  --version VERSION       Temporarily install a CLI release; the next update tracks latest.
  --pin VERSION           Stay on an exact CLI release until changed.
  --channel MAJOR.MINOR   Track patch releases in a CLI minor series.
  --ref REF               Track a CLI Git tag, branch, or commit.
  --latest                Track published CLI and framework releases.
  --framework-version V   Temporarily install this framework release.
  --framework-pin V       Pin all framework packages to this release.
  --framework-channel V   Track a framework minor series.
  --framework-ref REF     Track a framework Git tag, branch, or commit.
  --framework-latest      Track published framework releases.
  --no-verify             Do not run lisa verify after install
  --clean                 Remove the packs venv and state/installed-packs.json,
                          uninstall the existing lisa tool, then reinstall.
                          Deletes packs you installed into the runtime.
  --reset                 Delete the seeded model manifest (config/models.yaml,
                          state/models.proposed.yaml) and
                          config/session_context.md so this run re-creates
                          them. Combine with --clean for a full teardown.
  --help, -h              Show this help

Examples:
  curl -fsSL ... | bash -s --                          # published releases
  curl -fsSL ... | bash -s -- --version 0.3.0          # temporary rollback
  curl -fsSL ... | bash -s -- --channel 0.3            # follow a minor series
  curl -fsSL ... | bash -s -- --latest                 # clear selections
  curl -fsSL ... | bash -s -- --source git             # GitHub checkouts
  ./install.sh                                         # local source (default for file)
  ./install.sh --source local --lisa-repo ~/Code/lisa
  ./install.sh --provider ollama,openai
  ./install.sh --provider anthropic --no-verify
  ./install.sh --clean                           # purge pack state, reinstall
  ./install.sh --clean --reset                   # also re-seed models + session
HELP
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done
case "$SOURCE" in
    pypi|git|local) ;;
    *) printf 'Invalid install source: %s\n' "$SOURCE" >&2; exit 2 ;;
esac
if [[ "$CLI_MODE" == latest && "$FRAMEWORK_MODE" == keep ]]; then
    FRAMEWORK_MODE=latest
fi

# --- Constants ---------------------------------------------------------------

# Package source repos (git mode).
CLI_REPO_URL="https://github.com/Lisa-Harness/lisa-cli.git"
LISA_REPO_URL="https://github.com/Lisa-Harness/lisa.git"

# Data dir: tool-mode lisa loads .env from here (load order: CWD → ~/.lisa).
LISA_HOME="${LISA_DATA_DIR:-$HOME/.lisa}"
ENV_TEMPLATE_URL="https://raw.githubusercontent.com/Lisa-Harness/lisa-cli/main/.env.example"
ENV_TEMPLATE_TEMP=""
SESSION_TEMPLATE_URL="https://raw.githubusercontent.com/Lisa-Harness/lisa-cli/main/config/session_context.md"
SESSION_TEMPLATE_TEMP=""

# Provider metadata: labels used by the install guidance.
# The CLI host reads LISA_* with fallbacks to bare OPENAI_API_KEY /
# ANTHROPIC_API_KEY / AZURE_OPENAI_* / GOOGLE_API_KEY / OLLAMA_HOST / AWS_*.
# Lookup functions instead of declare -A hashes: macOS still ships GNU bash
# 3.2 (associative arrays need bash 4+), and `curl | bash` on macOS resolves
# to /bin/bash.
_known_provider() {
    case "$1" in
        ollama|openai|azure_openai|anthropic|google|openrouter|aws) return 0 ;;
        *) return 1 ;;
    esac
}

_provider_label() {
    case "$1" in
        ollama)        printf "Ollama" ;;
        openai)        printf "OpenAI" ;;
        azure_openai)  printf "Azure OpenAI" ;;
        anthropic)     printf "Anthropic" ;;
        google)        printf "Google Gemini" ;;
        openrouter)    printf "OpenRouter" ;;
        aws)           printf "AWS Bedrock" ;;
    esac
}

# --- Utility functions -------------------------------------------------------

step() {
    local s=$1 total=$2 msg=$3
    printf "  [%d/%d] %s\n" "$s" "$total" "$msg"
}

error_exit() {
    printf "  ERROR: %s\n" "$1" >&2
    exit 1
}

for _prov_check in "${PROVIDERS[@]}"; do
    _known_provider "$_prov_check" || error_exit "Unknown provider: $_prov_check (supported: ollama, openai, azure_openai, anthropic, google, openrouter, aws)"
done

have_cmd() {
    command -v "$1" >/dev/null 2>&1
}

install_uv() {
    if have_cmd uv; then
        return 0
    fi
    printf "  Installing uv...\n"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # shellcheck disable=SC1091
    [[ -f "$HOME/.local/bin/env" ]] && . "$HOME/.local/bin/env" 2>/dev/null || true
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
}

prepare_version_helper() {
    local candidate="$INSTALLER_DIR/hosts/cli/src/hosts/cli/update.py"
    if [[ -n "$INSTALLER_DIR" && -f "$candidate" ]]; then
        VERSION_HELPER="$candidate"
        return
    fi
    VERSION_HELPER_TEMP="$(mktemp "${TMPDIR:-/tmp}/lisa-version.XXXXXXXX")"
    if ! curl -fsSL "https://raw.githubusercontent.com/Lisa-Harness/lisa-cli/main/hosts/cli/src/hosts/cli/update.py" -o "$VERSION_HELPER_TEMP"; then
        rm -f -- "$VERSION_HELPER_TEMP"
        error_exit "Could not download the version selection helper"
    fi
    VERSION_HELPER="$VERSION_HELPER_TEMP"
}

cleanup_version_helper() {
    if [[ -n "$VERSION_HELPER_TEMP" ]]; then
        rm -f -- "$VERSION_HELPER_TEMP"
    fi
}

run_version_helper() {
    local action="$1"
    local -a args=(
        "$action" --source "$SOURCE" --cli-mode "$CLI_MODE"
        --framework-mode "$FRAMEWORK_MODE"
    )
    [[ -z "$CLI_VALUE" ]] || args+=(--cli-value "$CLI_VALUE")
    [[ -z "$FRAMEWORK_VALUE" ]] || args+=(--framework-value "$FRAMEWORK_VALUE")
    [[ -z "$CLI_REPO" ]] || args+=(--cli-repo "$CLI_REPO")
    [[ -z "$LISA_REPO" ]] || args+=(--lisa-repo "$LISA_REPO")
    uv run --isolated --no-project --no-config --python 3.12 python "$VERSION_HELPER" "${args[@]}"
}

install_lisa() {
    # Use the CI-tested Python 3.12: newer system interpreters may lack
    # native dependency wheels (notably google-re2). uv downloads it if needed.
    if [[ "${CLI_MODE:-keep}" != keep || "${FRAMEWORK_MODE:-keep}" != keep ]]; then
        run_version_helper install || error_exit "Version-selected installation failed"
        export PATH="$HOME/.local/bin:$PATH"
        return
    fi
    local -a git_withs=(
        --with "lisa-harness-runtime @ git+${LISA_REPO_URL}#subdirectory=runtime"
        --with "lisa-harness-kernel @ git+${LISA_REPO_URL}#subdirectory=kernel"
        --with "lisa-harness-sdk @ git+${LISA_REPO_URL}#subdirectory=sdk"
        --with "lisa-harness-mcp-servers @ git+${LISA_REPO_URL}#subdirectory=mcp_server"
        --with "lisa-pack-core @ git+${LISA_REPO_URL}#subdirectory=sdk/packs/core"
        --with "lisa-pack-memory @ git+${LISA_REPO_URL}#subdirectory=sdk/packs/memory"
        --with "lisa-pack-introspect @ git+${LISA_REPO_URL}#subdirectory=sdk/packs/introspect"
        --with "lisa-pack-recovery @ git+${LISA_REPO_URL}#subdirectory=sdk/packs/recovery"
    )
    local cli_requirement

    if [[ "$SOURCE" == "pypi" ]]; then
        cli_requirement="lisa-cli[prompt]"
        WITHS=()
    elif [[ "$SOURCE" == "local" ]]; then
        [[ -n "$LISA_REPO" ]] || error_exit "--source local requires --lisa-repo (or \$LISA_GIT_REPO)"
        [[ -d "$LISA_REPO" ]] || error_exit "framework repo not found: $LISA_REPO"
        if [[ -z "$CLI_REPO" ]]; then
            CLI_REPO="$(dirname "$LISA_REPO")/lisa-cli"
        fi
        [[ -d "$CLI_REPO" ]] || error_exit "CLI repo not found: $CLI_REPO (pass --cli-repo)"

        local -a local_withs=(
            --with "lisa-harness-runtime @ $LISA_REPO/runtime"
            --with "lisa-harness-kernel @ $LISA_REPO/kernel"
            --with "lisa-harness-sdk @ $LISA_REPO/sdk"
            --with "lisa-harness-mcp-servers @ $LISA_REPO/mcp_server"
            --with "lisa-pack-core @ $LISA_REPO/sdk/packs/core"
            --with "lisa-pack-memory @ $LISA_REPO/sdk/packs/memory"
            --with "lisa-pack-introspect @ $LISA_REPO/sdk/packs/introspect"
            --with "lisa-pack-recovery @ $LISA_REPO/sdk/packs/recovery"
        )
        cli_requirement="lisa-cli[prompt] @ $CLI_REPO/hosts/cli"
        WITHS=("${local_withs[@]}")
    else
        cli_requirement="lisa-cli[prompt] @ git+${CLI_REPO_URL}#subdirectory=hosts/cli"
        WITHS=("${git_withs[@]}")
    fi

    if ! uv tool install --python 3.12 --no-sources "${cli_requirement}" "${WITHS[@]}" 2>/dev/null; then
        uv tool install --python 3.12 --no-cache --no-sources --force --reinstall "${cli_requirement}" "${WITHS[@]}"
    fi

    # Make bare `lisa` resolvable for the rest of this script (uv installs
    # executables into ~/.local/bin, which may not be on PATH yet).
    export PATH="$HOME/.local/bin:$PATH"
}

packs_venv_path() {
    # Mirrors runtime.paths.packs_venv_for: an explicit LISA_PACKS_VENV wins,
    # then <data dir>/venv — except for a profile dir (<root>/<name>),
    # which resolves to the base data dir's venv because packs are shared.
    # A relocated profiles root (LISA_PROFILES_DIR) still shares the base
    # data dir's venv, so the check is against that root.
    local base="${LISA_HOME%/}"
    if [[ -n "${LISA_PACKS_VENV:-}" ]]; then
        printf '%s\n' "${LISA_PACKS_VENV/#\~/$HOME}"
        return 0
    fi
    local profiles_root="${LISA_PROFILES_DIR:-}"
    if [[ -n "$profiles_root" ]]; then
        profiles_root="${profiles_root/#\~/$HOME}"
        if [[ "$(dirname "$base")" == "${profiles_root%/}" ]]; then
            base="${LISA_DATA_DIR:-$HOME/.lisa}"
        fi
    elif [[ "$(basename "$(dirname "$base")")" == "profiles" ]]; then
        base="$(dirname "$(dirname "$base")")"
    fi
    printf '%s\n' "$base/venv"
}

remove_path() {
    # Report and delete one path; a no-op when it is already gone.
    local target="$1"
    if [[ -e "$target" || -L "$target" ]]; then
        rm -rf -- "$target"
        printf "  Removed %s\n" "$target"
        return 0
    fi
    return 1
}

clean_install_state() {
    # Remove everything the install owns outside uv's receipts. uv has no
    # "delete this venv" command for the packs venv — the runtime creates it
    # with `uv pip install`, so it is not a uv tool — hence the direct delete.
    # The CLI tool venv is uv's business: `uv tool uninstall` removes it.
    local lock="$LISA_HOME/state/installed-packs.json"
    local venv
    venv="$(packs_venv_path)"

    printf "  Removing packs venv: %s\n" "$venv"
    remove_path "$venv" || printf "  No packs venv at %s\n" "$venv"
    # Advisory lock the runtime keeps beside the packs venv.
    remove_path "$(dirname "$venv")/.packs-venv.lock" || true

    # The json lock plus the sidecar `.lock` the runtime writes beside it.
    printf "  Removing pack lock: %s\n" "$lock"
    remove_path "$lock" || printf "  No pack lock at %s\n" "$lock"
    remove_path "$lock.lock" || true

    printf "  Uninstalling lisa tool (uv)...\n"
    local uv_status=0
    if have_cmd uv; then
        uv tool uninstall lisa-cli >/dev/null 2>&1 || uv_status=$?
    else
        uv_status=127
    fi
    case "$uv_status" in
        0)   printf "  Removed the lisa tool install\n" ;;
        2)   printf "  No lisa tool install to remove\n" ;;
        127) printf "  uv is unavailable; skipping the lisa tool uninstall\n" ;;
        *)   printf "  WARN: uv tool uninstall failed (exit %s); the old tool venv remains\n" "$uv_status" ;;
    esac
}

reset_seeded_state() {
    # Drop what the installer seeds so this run writes it again: the model
    # manifest (active + proposal) and the starter session context.
    local -a targets=(
        "$LISA_HOME/config/models.yaml"
        "$LISA_HOME/state/models.proposed.yaml"
        "$LISA_HOME/config/session_context.md"
    )
    local target removed=false
    for target in "${targets[@]}"; do
        remove_path "$target" && removed=true
    done
    if ! $removed; then
        printf "  Nothing to reset in %s\n" "$LISA_HOME"
    fi
}

acquire_env_template() {
    local candidate=""
    if [[ -n "$INSTALLER_DIR" && -f "$INSTALLER_DIR/.env.example" ]]; then
        candidate="$INSTALLER_DIR/.env.example"
    fi

    if [[ -n "$candidate" ]]; then
        ENV_TEMPLATE_TEMP="$candidate"
        return 0
    fi

    ENV_TEMPLATE_TEMP="$(mktemp "${TMPDIR:-/tmp}/lisa-env.XXXXXXXX")"
    if ! curl -fsSL "$ENV_TEMPLATE_URL" -o "$ENV_TEMPLATE_TEMP"; then
        rm -f -- "$ENV_TEMPLATE_TEMP"
        ENV_TEMPLATE_TEMP=""
        return 1
    fi
    [[ -s "$ENV_TEMPLATE_TEMP" ]] || {
        rm -f -- "$ENV_TEMPLATE_TEMP"
        ENV_TEMPLATE_TEMP=""
        return 1
    }
    return 0
}

cleanup_env_template() {
    if [[ -n "$ENV_TEMPLATE_TEMP" && "$ENV_TEMPLATE_TEMP" == "${TMPDIR:-/tmp}"/lisa-env.* ]]; then
        rm -f -- "$ENV_TEMPLATE_TEMP"
    fi
    ENV_TEMPLATE_TEMP=""
}

cleanup_install_temps() {
    cleanup_env_template
    cleanup_version_helper
    if [[ -n "$SESSION_TEMPLATE_TEMP" && "$SESSION_TEMPLATE_TEMP" == "${TMPDIR:-/tmp}"/lisa-session.* ]]; then
        rm -f -- "$SESSION_TEMPLATE_TEMP"
    fi
    SESSION_TEMPLATE_TEMP=""
}

acquire_session_template() {
    local candidate=""
    if [[ -n "$INSTALLER_DIR" && -f "$INSTALLER_DIR/config/session_context.md" ]]; then
        candidate="$INSTALLER_DIR/config/session_context.md"
    fi
    if [[ -n "$candidate" ]]; then
        SESSION_TEMPLATE_TEMP="$candidate"
        return 0
    fi
    SESSION_TEMPLATE_TEMP="$(mktemp "${TMPDIR:-/tmp}/lisa-session.XXXXXXXX")"
    if ! curl -fsSL "$SESSION_TEMPLATE_URL" -o "$SESSION_TEMPLATE_TEMP"; then
        rm -f -- "$SESSION_TEMPLATE_TEMP"
        SESSION_TEMPLATE_TEMP=""
        return 1
    fi
    [[ -s "$SESSION_TEMPLATE_TEMP" ]] || {
        rm -f -- "$SESSION_TEMPLATE_TEMP"
        SESSION_TEMPLATE_TEMP=""
        return 1
    }
    return 0
}

env_template_value() {
    local key="$1"
    local value=""

    if [[ "$key" == LISA_* ]]; then
        if [[ -n "${!key:-}" ]]; then
            value="${!key}"
        else
            local bare_key="${key#LISA_}"
            if [[ -n "${!bare_key:-}" ]]; then
                value="${!bare_key}"
            fi
        fi
    elif [[ -n "${!key:-}" ]]; then
        value="${!key}"
    fi
    [[ -n "$value" ]] || return 1
    [[ "$value" != *$'\n'* && "$value" != *$'\r'* ]] || return 1
    printf '%s' "$value"
    return 0
}

env_template_key_from_line() {
    local line="$1"
    if [[ "$line" =~ ^[[:space:]]*(#)[[:space:]]*([A-Z][A-Z0-9_]*)= ]]; then
        printf '%s' "${BASH_REMATCH[2]}"
    elif [[ "$line" =~ ^[[:space:]]*([A-Z][A-Z0-9_]*)= ]]; then
        printf '%s' "${BASH_REMATCH[1]}"
    fi
}

existing_env_has_key() {
    local env_file="$1"
    local wanted="$2"
    local line key
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" =~ ^[[:space:]]*([A-Z][A-Z0-9_]*)= ]]; then
            key="${BASH_REMATCH[1]}"
        elif [[ "$line" =~ ^[[:space:]]*\#[[:space:]]*([A-Z][A-Z0-9_]*)= ]]; then
            key="${BASH_REMATCH[1]}"
        else
            continue
        fi
        [[ "$key" == "$wanted" ]] && return 0
    done < "$env_file"
    return 1
}

create_env_template_file() {
    local env_file="$1"
    local template="$ENV_TEMPLATE_TEMP"
    local tmp_file="$env_file.tmp.$$"
    local line key value

    : > "$tmp_file"
    chmod 600 "$tmp_file"
    while IFS= read -r line || [[ -n "$line" ]]; do
        key="$(env_template_key_from_line "$line")"
        if [[ -n "$key" ]] && value="$(env_template_value "$key")"; then
            printf '%s=%s\n' "$key" "$value" >> "$tmp_file"
        else
            printf '%s\n' "$line" >> "$tmp_file"
        fi
    done < "$template"
    mv -f -- "$tmp_file" "$env_file"
    chmod 600 "$env_file"
    printf "  Created %s from $template\n" "$env_file"
}

merge_env_template() {
    local env_file="$1"
    local template="$ENV_TEMPLATE_TEMP"
    local tmp_file="$env_file.tmp.$$"
    local line key value
    local -a additions=()

    while IFS= read -r line || [[ -n "$line" ]]; do
        key="$(env_template_key_from_line "$line")"
        [[ -n "$key" ]] || continue
        existing_env_has_key "$env_file" "$key" && continue

        if value="$(env_template_value "$key")"; then
            additions+=("$key=$value")
        elif [[ "$line" =~ ^[[:space:]]*[A-Z][A-Z0-9_]*= ]]; then
            additions+=("$line")
        elif [[ "$line" =~ ^[[:space:]]*#[[:space:]]*[A-Z][A-Z0-9_]*= ]]; then
            additions+=("$line")
        fi
    done < "$template"

    [[ ${#additions[@]} -gt 0 ]] || {
        rm -f -- "$tmp_file"
        printf "  %s already contains all template keys — preserved\n" "$env_file"
        return 0
    }

    cp -p "$env_file" "$tmp_file"
    printf '\n# Added by Lisa Harness installer\n' >> "$tmp_file"
    for line in "${additions[@]}"; do
        printf '%s\n' "$line" >> "$tmp_file"
    done
    mv -f -- "$tmp_file" "$env_file"
    chmod 600 "$env_file"
    printf "  Merged %d missing template key(s) into %s — existing values preserved\n" \
        "${#additions[@]}" "$env_file"
}

generate_env_file() {
    local env_file="$LISA_HOME/.env"
    mkdir -p "$LISA_HOME"

    if acquire_env_template; then
        if [[ -f "$env_file" ]]; then
            merge_env_template "$env_file"
        else
            create_env_template_file "$env_file"
        fi
    elif [[ -f "$env_file" ]]; then
        printf "  WARN: Could not obtain %s; existing %s preserved\n" "$ENV_TEMPLATE_URL" "$env_file"
    else
        error_exit "Could not obtain $ENV_TEMPLATE_URL for $env_file"
    fi
}

generate_session_context() {
    # Copy the canonical starter session. Existing user-authored context is
    # preserved; a missing or empty template is a hard installation failure.
    local ctx="$LISA_HOME/config/session_context.md"
    if [[ -f "$ctx" ]]; then
        printf "  %s already exists — preserved\n" "$ctx"
        return 0
    fi
    mkdir -p "$LISA_HOME/config"
    acquire_session_template || error_exit "Could not obtain $SESSION_TEMPLATE_URL for $ctx"
    cp -- "$SESSION_TEMPLATE_TEMP" "$ctx"
    printf "  Created %s (starter: memory, web search, personas, markdown)\n" "$ctx"
}


bootstrap_models() {
    # First-run model bootstrap: discover providers, promote the proposal,
    # and require a nonempty active manifest. An existing active manifest is
    # preserved and checked by the final verification pass. Discovery/apply
    # failures are fatal: a partial installation must not report success.
    local active="$LISA_HOME/config/models.yaml"
    local proposal="$LISA_HOME/state/models.proposed.yaml"
    local count

    if [[ -f "$active" ]]; then
        count=$(grep -c 'model_id:' "$active" 2>/dev/null || true)
        printf "  Existing %s (%s model(s)) — skipping model bootstrap\n" "$active" "${count:-0}"
        return 0
    fi

    printf "  Discovering models from configured provider(s)...\n"
    lisa models discover --force || error_exit "Model discovery failed. Configure provider credentials/endpoints, then rerun: lisa models discover --force && lisa models apply"

    if [[ ! -f "$proposal" ]]; then
        error_exit "No models were discovered. Configure provider credentials/endpoints, then run: lisa models discover --force && lisa models apply"
    fi

    printf "  Promoting discovered models to active manifest...\n"
    lisa models apply || error_exit "Model apply failed; fix the proposal and run: lisa models apply"
    [[ -f "$active" ]] || error_exit "Model apply completed without creating $active"
    count=$(grep -c 'model_id:' "$active" 2>/dev/null || true)
    [[ "${count:-0}" -gt 0 ]] || error_exit "Active model manifest $active contains no models"
    printf "  OK: %s ready (%s model(s))\n" "$active" "${count:-0}"
}

post_install_guidance() {
    printf "\n"
    printf "  ------------------------\n"
    printf "  Lisa installed!\n"
    printf "\n"

    local has_secrets=false
    local prov
    for prov in ${PROVIDERS[@]}; do
        [[ "$prov" != "ollama" ]] && { has_secrets=true; break; }
    done

    if $has_secrets; then
        printf "  To finish configuring your providers:\n"
        printf "    1. Edit %s\n" "$LISA_HOME/.env"
        for prov in ${PROVIDERS[@]}; do
            [[ "$prov" == "ollama" ]] && continue
            local label
            label="$(_provider_label "$prov")"
            printf "       %s: uncomment and set its API-key variables from the template\n" "$label"
        done
        printf "    2. Run: lisa models discover --force && lisa models apply\n"
        printf "       (to refresh your model manifest)\n"
        printf "\n"
    fi

    printf "  Quick start (from any directory):\n"
    printf "    lisa prompt \"Let's get started!\"\n"
    printf "\n"
    printf "  The starter session auto-installs a few packs from GitHub\n"
    printf "  (markdown, personas) on first use.\n"
    printf "\n"

    local is_ollama=false
    for prov in ${PROVIDERS[@]}; do
        [[ "$prov" == "ollama" ]] && { is_ollama=true; break; }
    done
    if $is_ollama; then
        printf "  Ollama selected — make sure it's installed and models pulled, e.g.:\n"
        printf "\n"
        printf "    ollama show\n"
        printf "    ollama pull ornith:latest\n"
        printf "    ollama signin # sign in to use Ollama cloud models\n"
        printf "    ollama pull glm-5.3-flash:cloud\n"
        printf "    ollama pull glm-5.3:cloud\n"
        printf "\n"
        printf "  Then refresh the manifest:\n"
        printf "    lisa models discover --force && lisa models apply\n"
        printf "\n"
    fi

    printf "  Verify your setup:\n"
    printf "    lisa verify\n"
    printf "\n"
}

# --- Main --------------------------------------------------------------------

main() {
    printf "\n"
    printf "  Lisa Harness Installer\n"
    printf "  ------------------------\n"
    printf "\n"
    trap cleanup_install_temps EXIT

    if { [[ "$CLI_MODE" == ref || "$FRAMEWORK_MODE" == ref ]] ||
         [[ "$SOURCE" == git && ( "$CLI_MODE" == keep || "$FRAMEWORK_MODE" == keep ) ]]; } &&
        ! have_cmd git; then
        error_exit "git is required for the ${SOURCE} install source but was not found on PATH"
    fi

    local total=6 s=0
    if $DO_CLEAN; then total=$((total + 1)); fi
    if $DO_RESET; then total=$((total + 1)); fi

    s=$((s + 1))
    step "$s" "$total" "Checking uv..."
    install_uv
    local uv_version
    uv_version=$(uv --version 2>/dev/null | cut -d' ' -f2 || echo "installed")
    printf "  OK: uv %s\n" "$uv_version"

    if [[ "$CLI_MODE" != keep || "$FRAMEWORK_MODE" != keep ]]; then
        prepare_version_helper
        trap cleanup_install_temps EXIT
        run_version_helper validate || error_exit "Invalid version selection"
    fi

    # Runs after uv exists: the tool uninstall step shells out to it.
    if $DO_CLEAN; then
        s=$((s + 1))
        step "$s" "$total" "Cleaning prior install state..."
        clean_install_state
    fi
    if $DO_RESET; then
        s=$((s + 1))
        step "$s" "$total" "Resetting seeded state..."
        reset_seeded_state
    fi

    s=$((s + 1))
    step "$s" "$total" "Installing lisa CLI (uv tool, source: $SOURCE)..."
    install_lisa
    local lisa_version
    if ! lisa_version=$(lisa --version 2>&1); then
        error_exit "The installed lisa executable failed to launch: $lisa_version"
    fi
    # lisa --version prints one line per installed component; a bare single
    # lisa line comes from an older CLI release and is relabeled lisa-cli.
    local line line_count
    line_count=$(printf '%s\n' "$lisa_version" | grep -c .) || true
    while IFS= read -r line; do
        [[ -n "$line" ]] || continue
        if [[ "$line" == "lisa v"* && "$line_count" -eq 1 ]]; then
            printf "  OK: lisa-cli v%s\n" "${line#lisa v}"
        else
            printf "  OK: %s\n" "$line"
        fi
    done <<< "$lisa_version"

    s=$((s + 1))
    step "$s" "$total" "Configuring providers in $LISA_HOME..."
    generate_env_file

    s=$((s + 1))
    step "$s" "$total" "Seeding starter session context..."
    generate_session_context

    s=$((s + 1))
    step "$s" "$total" "Bootstrapping model manifest (discover + apply)..."
    bootstrap_models

    s=$((s + 1))
    if ! $SKIP_DIAGNOSTICS; then
        step "$s" "$total" "Running diagnostics..."
        printf "\n"
        lisa verify || error_exit "lisa verify failed; resolve the reported configuration errors and rerun"
        printf "\n"
    else
        step "$s" "$total" "Done."
    fi

    post_install_guidance
}

main "$@"
