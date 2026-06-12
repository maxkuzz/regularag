build:
	python scripts/build_documents.py
	python scripts/build_chunks.py
	python scripts/build_indexes.py

test:
	python -m unittest discover -s tests -v

eval:
	python scripts/run_eval.py --systems S0 S1 S2 --results-path data/eval/results_level1_full.jsonl --summary-path data/eval/summary_level1_full.json

ablation:
	python scripts/run_ablation.py --results-path data/eval/ablation_results_full.jsonl --summary-path data/eval/ablation_summary_full.json

figures:
	python scripts/make_report_figures.py

chunk-eval:
	python scripts/run_chunking_experiment.py

retrieval-eval:
	python scripts/run_retrieval_eval.py

red-team:
	python scripts/run_red_team.py --live-retrieval

review:
	python scripts/summarize_manual_review.py

demo:
	python scripts/run_demo.py

all: build test eval ablation red-team figures
