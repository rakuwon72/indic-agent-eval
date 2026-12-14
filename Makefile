.PHONY: install verify verify-hard run run-hard run-hard-compare run-thinking score report clean

install:
	pip install -r requirements.txt

# Proves the pipeline works end to end without an API key or any credits.
verify:
	python -m eval.cli run --models mock --out results/mock_runs.jsonl \
		--report results/MOCK_RESULTS.md --json-out results/mock_scores.json --workers 8

verify-hard:
	python -m eval.cli run --models mock --tasks data/tasks_hard.yaml \
		--out results/mock_hard.jsonl --report results/MOCK_HARD.md \
		--json-out results/mock_hard_scores.json --workers 8

# Hard tier, one model, breadth first. 72 runs.
run-hard:
	python -m eval.cli run --models sarvam/sarvam-105b --tasks data/tasks_hard.yaml \
		--out results/hard_runs.jsonl --report results/HARD_RESULTS.md \
		--json-out results/hard_scores.json --rpm 30 --workers 2

# Second model, for comparison once you know which tasks bite.
run-hard-compare:
	python -m eval.cli run --models sarvam/gemma4 --tasks data/tasks_hard.yaml \
		--out results/hard_gemma.jsonl --report results/HARD_GEMMA.md \
		--json-out results/hard_gemma_scores.json --rpm 30 --workers 2

# The real thing. Needs SARVAM_API_KEY in .env
run:
	python -m eval.cli run --models sarvam/sarvam-105b,sarvam/glm5.3,sarvam/gemma4 --workers 4

run-thinking:
	python -m eval.cli run --models sarvam/sarvam-105b --thinking \
		--out results/runs_thinking.jsonl --report results/RESULTS_THINKING.md \
		--json-out results/scores_thinking.json --workers 4

score:
	python -m eval.cli score

# Per-task failure report across both models. No API calls.
report:
	python -m eval.cli compare \
		--runs results/hard_runs.jsonl results/hard_gemma.jsonl \
		--tasks data/tasks_hard.yaml --out results/FAILURE_REPORT.md \
		--title "Hard tier: per-task failure report"

clean:
	rm -f results/*.jsonl results/*.json results/RESULTS*.md results/MOCK_RESULTS.md
