"""Collect local Ollama traces and produce a table from measured scores."""
import json
import os
import platform
import shutil
import statistics
from datetime import datetime
from pathlib import Path

from react_agent import MODEL, run_agent_loop, score_table

DATA = ("iris", "wine")
MODELS = ("decision_tree", "logistic_regression", "random_forest")
BENCHMARK = (
    "Compare decision_tree, logistic_regression and random_forest on iris and wine. "
    "Run train_sklearn_model for each pair with test_size=0.2. Use the five validation "
    "folds on the training set. Make a Markdown table of the six CV means, standard "
    "deviations and test accuracies. Identify the best mean on each dataset, mention "
    "any tie, compare the variation and explain one trade-off. Do not tune on test scores."
)

# These are completion checks. Only the model proposes and orders tool calls.
TASKS = {
    "01_single": (
        "Summarize iris. Give sample, feature and class counts and any missing values.",
        [("load_dataset_summary", {"dataset_name": "iris"})]),
    "02_baseline": (
        "On iris compare a random forest with the default PyTorch MLP. "
        "Use the same 20% test split and compare test accuracies.",
        [("train_sklearn_model", {"dataset_name": "iris", "model_type": "random_forest",
                                  "test_size": 0.2}),
         ("train_pytorch_mlp", {"dataset_name": "iris"})]),
    "03_features": (
        "On iris use two PCA components and also select two original features "
        "with forward sequential selection. Compare accuracy and interpretability.",
        [("reduce_features", {"dataset_name": "iris", "method": m, "n_features": 2})
         for m in ("pca", "sequential")]),
    "04_tuning": (
        "Tune both an SVC and a decision tree on wine. Compare the selected parameters "
        "and five-fold scores. Explain why the test scores can differ.",
        [("tune_model", {"dataset_name": "wine", "model_type": m})
         for m in ("svc", "decision_tree")]),
    "05_recovery": (
        "Test recovery on iris. First call train_deep_model with input_dim=99 on purpose. "
        "If the tool rejects it, use the observation to fix the width and retry. "
        "Compare the corrected result with train_pytorch_mlp. Use defaults otherwise.",
        [("train_deep_model", {"dataset_name": "iris"}),
         ("train_pytorch_mlp", {"dataset_name": "iris"})]),
    "06_benchmark": (
        BENCHMARK,
        [("train_sklearn_model", {"dataset_name": d, "model_type": m, "test_size": 0.2})
         for d in DATA for m in MODELS]),
}


def compare_scores(rows):
    """Check the CV ranking, including ties, separately from the test scores."""
    lines = []
    for dataset in DATA:
        group = [r for r in rows if r["dataset"] == dataset]
        best = max(r["cv_mean_accuracy"] for r in group)
        winners = sorted(r["model"].replace("_", " ") for r in group
                         if abs(r["cv_mean_accuracy"] - best) < 1e-8)
        lowest_sd = min(group, key=lambda r: r["cv_std"])
        stable = lowest_sd["model"].replace("_", " ")
        lines.append(f"On {dataset.title()}, the best CV mean was {best:.2%} "
                     f"for {' and '.join(winners)}. The smallest SD was "
                     f"{100*lowest_sd['cv_std']:.2f} percentage points for {stable}.")
    lines.append("I used the validation mean to compare the models. A smaller SD means "
                 "the accuracy changed less across folds. When the scores are close, "
                 "logistic regression is easier to explain than a forest.")
    return "\n\n".join(lines)


def run():
    root = Path(os.getenv("CSE445_RUNS", "runs"))
    folder = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    host = platform.platform()
    for filename in ("environment.txt", "offline_tests.txt"):
        if (root / filename).is_file():
            shutil.copyfile(root / filename, folder / filename)
    print("Saving results to", folder.resolve(), flush=True)
    experiment = {"host": host, "model": MODEL, "tasks": {}, "calls": []}
    for label, (prompt, needed) in TASKS.items():
        messages = []
        with (folder / (label + ".txt")).open("w", encoding="utf-8") as file:
            def log(line):
                messages.append(line)
                print(line, file=file, flush=True)
                print(line, flush=True)

            log(f"{label} | {host} | {MODEL}")
            challenge = None
            if label == "05_recovery":
                challenge = ("train_deep_model", {"dataset_name": "iris", "input_dim": 99})
            results, times, answer = run_agent_loop(prompt, required=needed, log=log,
                                                    first_error_test=challenge)
            if len(results) != len(needed):
                raise RuntimeError("Missing tool results for " + label)
            if label == "06_benchmark":
                rows = [r for _, _, r in results]
                table = score_table(rows)
                log("\nTable calculated directly from the six observations\n" + table)
                (folder / "summary.md").write_text(table + "\n", encoding="utf-8")
                comparison = compare_scores(rows)
                print(comparison)
                (folder / "comparison.md").write_text(comparison + "\n", encoding="utf-8")
        experiment["tasks"][label] = {
            "answer": answer, "results": results,
            "tool_errors": sum(m.startswith('Observation: {"error"') for m in messages),
        }
        experiment["calls"].extend(dict(t, task=label) for t in times)
        (folder / "measurements.json").write_text(json.dumps(experiment, indent=2), encoding="utf-8")

    # A long benchmark reply may take longer than a short tool call.
    # Report the observed workload and keep the first call separate.
    seconds = [t["seconds"] for t in experiment["calls"]]
    latency = (f"Model = {MODEL}\nPlatform = {host}\n"
               f"First model request = {seconds[0]:.3f} s\n"
               f"Remaining requests = {len(seconds)-1}\n"
               f"Mean = {statistics.mean(seconds[1:]):.3f} s\n"
               f"Median = {statistics.median(seconds[1:]):.3f} s\n"
               f"Range = {min(seconds[1:]):.3f} to {max(seconds[1:]):.3f} s\n")
    (folder / "latency.txt").write_text(latency, encoding="utf-8")
    print(latency)
    print("Results saved in", folder.resolve())
    return folder


if __name__ == "__main__":
    run()
