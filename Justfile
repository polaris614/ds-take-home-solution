set shell := ["bash", "-euo", "pipefail", "-c"]

default: setup

# Install the dependencies on your machine (add your own with `uv add`).
setup:
    uv sync --locked

# Start the viewer at http://localhost:${APP_PORT:-8000}, and wait until it's up.
up:
    docker compose up -d --wait
    @echo "Viewer: http://localhost:${APP_PORT:-8000}"

# Stop the viewer.
down:
    docker compose down -v

# Check the viewer's code (app/) with Ruff and Pyrefly.
lint:
    uv run ruff check
    uv run ruff format --check
    uv run pyrefly check

# Write one version of the summaries to summaries/<version>.jsonl (needs GEMINI_API_KEY; replays saved responses).
generate version *args:
    uv run python -m summariser.generate {{version}} {{args}}

# Print the fact sheet the rules build for a company.
facts +ids:
    uv run python -m summariser.facts {{ids}}

# Score versions: automatic checks, LLM judge, reader test, hand labels, then eval/REPORT.md.
evaluate +versions="v1-baseline v2-facts-first":
    uv run python -m summariser.checks {{versions}}
    uv run python -m summariser.judge judge {{versions}}
    uv run python -m summariser.judge reader {{versions}}
    uv run python -m summariser.judge labels {{versions}}
    uv run python -m summariser.report {{versions}}
