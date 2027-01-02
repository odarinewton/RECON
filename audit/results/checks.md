numpy 2.6.0
## ruff check . --exclude audit
exit 0
All checks passed!
## ruff format --check . --exclude audit
exit 0
108 files already formatted
## mypy src
exit 0
Success: no issues found in 40 source files
## pytest -q --cov=recon --cov-report=term
