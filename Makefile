.PHONY: install demo serve mcp eval test lint check

install:
	uv sync --extra dev

demo:
	uv run presales-agent demo

serve:
	uv run presales-agent serve

mcp:
	uv run presales-mcp

eval:
	uv run presales-agent eval

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

check: lint test eval
