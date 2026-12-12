.PHONY: venv curate eval export test lint

curate:
	.venv/bin/python -m data_pipeline.curate

eval:
	.venv/bin/python -m eval.harness

export:
	.venv/bin/python -m eval.export_artifacts

test:
	.venv/bin/pytest -v

lint:
	.venv/bin/ruff check verifier data_pipeline training eval tests
