"""A small ReAct controller. The LLM selects actions. Only Python runs the tools."""
import inspect
import json
import re
import time

import requests

from ml_tools import AVAILABLE_TOOLS

URL = "http://127.0.0.1:11434/api/generate"
MODEL = "llama3.2:3b"
TOOLS = "\n".join(name + str(inspect.signature(fn)) for name, fn in AVAILABLE_TOOLS.items())
RULES = """You are a local machine learning assistant. Choose one action per turn.
Use the exact tool name and only its named arguments. Use JSON numbers for numbers.
Thought is a short public purpose for this action, at most one sentence.
Action Input must be a JSON object. Do not invent observations or scores.
After an error, fix the arguments and retry the same tool. Do not repeat a success.
Only finish when all requested results have been observed. Use the actual scores.
Datasets: iris, wine, breast_cancer. Models: decision_tree, logistic_regression,
random_forest, svc. Tuning: svc or decision_tree. Reduction: pca or sequential.
Tools and defaults:
""" + TOOLS


def reply_schema(choices, pending=None, challenge=None):
    """Use Ollama structured output so a small model can follow the labels."""
    fields = {
        "Thought": {"type": "string"},
        "Action": {"type": "string", "enum": choices},
        "Action Input": {"type": "object", "properties": {
            **{k: {"type": "string"} for k in ("dataset_name", "model_type", "method", "scheduler")},
            **{k: {"type": "integer"} for k in ("epochs", "hidden_dim", "n_features", "input_dim")},
            **{k: {"type": "number"} for k in ("test_size", "lr", "dropout")},
        }, "additionalProperties": False},
    }
    if choices == ["finish"]:
        fields = {"Thought": fields["Thought"], "Final Answer": {"type": "string"}}
    elif "finish" in choices:
        fields["Final Answer"] = {"type": "string"}
    if "Action Input" in fields:
        # Only offer keywords belonging to the currently available tools.
        allowed = {k for name in choices if name in AVAILABLE_TOOLS
                   for k in inspect.signature(AVAILABLE_TOOLS[name]).parameters}
        props = fields["Action Input"]["properties"]
        inputs = {k: v for k, v in props.items() if k in allowed}
        fields["Action Input"]["properties"] = inputs
        if "finish" not in choices:
            required = ["dataset_name"]
            # Narrow the legal options to the requested experiment. The model
            # still chooses which unfinished combination to evaluate next.
            if pending:
                tasks = [args for tool, args in pending if tool in choices]
                for key in ("dataset_name", "model_type", "method", "test_size", "n_features"):
                    values = sorted({a[key] for a in tasks if key in a})
                    if values and key in inputs:
                        inputs[key]["enum"] = values
                    if values and key in ("model_type", "method") and all(key in a for a in tasks):
                        required.append(key)
            if challenge:
                # Only the deliberate bad input is specified. The fix must come
                # from the model's next call after the tool actually fails.
                for key, value in challenge.items():
                    inputs[key]["enum"] = [value]
                    if key not in required:
                        required.append(key)
                fields["Action Input"]["properties"] = {k: inputs[k] for k in challenge}
            fields["Action Input"]["required"] = required
            if choices == ["train_sklearn_model"] and pending and not challenge:
                # Permit only unfinished pairs, even when the same model has
                # already been tested on one dataset but not on the other.
                remaining = {}
                for args in tasks:
                    if "model_type" in args:
                        remaining.setdefault(args["dataset_name"], []).append(args["model_type"])
                if len(remaining) > 1:
                    fields["Action Input"] = {"anyOf": [
                        {"type": "object", "additionalProperties": False,
                         "required": ["dataset_name", "model_type"],
                         "properties": {
                             "dataset_name": {"type": "string", "enum": [dataset]},
                             "model_type": {"type": "string", "enum": models},
                             "test_size": inputs["test_size"]}}
                        for dataset, models in remaining.items()
                    ]}
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def query_local_llm(prompt, choices, pending=None, challenge=None):
    """Time only the local model request. Tool fitting is outside this interval."""
    payload = {"model": MODEL, "system": RULES, "prompt": prompt, "stream": False,
               "format": reply_schema(choices, pending, challenge), "keep_alive": "15m",
               "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 700, "seed": 42}}
    with requests.Session() as session:
        session.trust_env = False  # Do not route a local prompt through a proxy.
        start = time.perf_counter()
        response = session.post(URL, json=payload, timeout=(5, 600), allow_redirects=False)
        elapsed = time.perf_counter() - start
    response.raise_for_status()
    body = response.json()
    timing = {"seconds": elapsed, "load_seconds": body.get("load_duration", 0) / 1e9,
              "generated_tokens": body.get("eval_count", 0)}
    return body["response"], timing


def parse_reply(raw):
    """Accept both Ollama JSON and the labelled text format in the assignment."""
    if raw.lstrip().startswith("{"):
        obj = json.loads(raw)
    else:
        match = re.fullmatch(
            r"\s*Thought:\s*(.+?)\s*\n(?:Final Answer:\s*(.+)|Action:\s*(\w+)\s*\n"
            r"Action Input:\s*(\{.*\}))\s*", raw, re.S)
        if not match:
            raise ValueError("Use Thought, Action and Action Input or Thought and Final Answer.")
        purpose, answer, name, args = match.groups()
        obj = {"Thought": purpose, "Final Answer": answer} if answer else {
            "Thought": purpose, "Action": name, "Action Input": json.loads(args)}
    if not isinstance(obj.get("Thought"), str) or not obj["Thought"].strip():
        raise ValueError("Give a one-line action purpose.")
    action = obj.get("Action", "finish")
    if action == "finish":
        if not isinstance(obj.get("Final Answer"), str) or not obj["Final Answer"].strip():
            raise ValueError("A final answer must contain a result.")
    elif not isinstance(action, str) or not isinstance(obj.get("Action Input"), dict):
        raise ValueError("Give one action name and a JSON object of arguments.")
    return obj


def correction(error, args):
    """Return an observation that helps the model recover from common ML errors."""
    msg = str(error)
    lower = msg.lower()
    if isinstance(error, FloatingPointError) or "nan" in lower or "nonfinite" in lower:
        lr = args.get("lr", 0.01)
        lr = lr if type(lr) in (float, int) and 0 < lr <= 1 else 0.01
        hint = f"Loss is not finite. Restart training with lr={lr / 10:g}."
    elif "shape" in lower or "mat1" in lower or "dimension" in lower:
        hint = "Remove input_dim so the network gets its input width from the dataset."
    else:
        hint = "Correct the invalid value or omit the optional parameter to use its default."
    return {"error": msg, "retry": hint}


def score_table(rows):
    """Make the Markdown table from the tool results so the scores stay exact."""
    lines = ["| Data | Model | CV mean | SD (pp) | Test |",
             "|---|---|---:|---:|---:|"]
    for r in sorted(rows, key=lambda row: (row["dataset"], row["model"])):
        name = r["model"].replace("_", " ").capitalize()
        lines.append(f"| {r['dataset'].title()} | {name} | "
                     f"{r['cv_mean_accuracy']:.2%} | {100*r['cv_std']:.2f} | "
                     f"{r['test_accuracy']:.2%} |")
    return "\n".join(lines)


def final_request(results):
    """Give the small model the measured scores in the units it must report."""
    lines = ["All requested experiments succeeded. Give a concise final answer using only "
             "the observations. Keep test and cross-validation scores separate."]
    rows = [obs for _, _, obs in results]
    if len(rows) == 6 and all("fold_scores" in row for row in rows):
        lines += ["Use these exact figures. SD is in percentage points. Rank by CV mean. "
                  "Mention ties, fold variation and a model trade-off.", score_table(rows)]
    else:
        for obs in rows:
            if "test_accuracy" in obs:
                label = obs.get("model", obs.get("method", "classifier"))
                scores = f"{label} test = {obs['test_accuracy']:.2%}"
                if "cv_mean_accuracy" in obs:
                    scores += f", CV = {obs['cv_mean_accuracy']:.2%}, SD = {100*obs['cv_std']:.2f} pp"
                lines.append(scores)
    return "\n".join(lines)


def run_agent_loop(user_query, required=None, max_iterations=18, ask=query_local_llm,
                   log=print, first_error_test=None):
    """The optional checklist stops early final answers and duplicate benchmark rows.

    Each item is (tool name, required arguments). The model decides the order
    and fills in the inputs. The controller verifies each result before counting it.
    """
    pending = list(required or [])
    history, results, times = [], [], []
    retry = None
    log("User request: " + user_query)
    for step in range(1, max_iterations + 1):
        choices = list(AVAILABLE_TOOLS) + ["finish"]
        instruction = ("Choose a tool with an empty Final Answer, or choose finish with "
                       "empty Action Input and a Final Answer if you have all results.")
        if required is not None:
            choices = sorted({name for name, _ in pending}) or ["finish"]
            if pending:
                instruction = "Choose one unfinished call. Required arguments: " + json.dumps(pending)
            else:
                instruction = final_request(results)
        if retry:
            choices = [retry[0]]
            instruction = ("Retry the failed tool. Explain the correction in one short sentence. "
                           "Use the observation and change the bad input from " + json.dumps(retry))
        challenge = None
        if first_error_test:
            first_name, challenge = first_error_test
            choices = [first_name]
            instruction = ("Begin the requested error test. Send only these arguments first: "
                           + json.dumps(challenge))
        prompt = "\n".join([user_query, *history, instruction])
        if ask is query_local_llm:
            raw, timing = ask(prompt, choices, pending, challenge)
        else:
            raw, timing = ask(prompt, choices)
        times.append(timing)
        log(f"\nStep {step} | LLM {timing['seconds']:.3f} s")
        try:
            item = parse_reply(raw)
            name = item.get("Action", "finish")
            args = item.get("Action Input", {})
            json.dumps(args, allow_nan=False)
            log("Thought: " + item["Thought"])
            if name not in choices:
                raise ValueError("Choose one of " + str(choices))
            if challenge and any(args.get(k) != v for k, v in challenge.items()):
                raise ValueError("Use the requested test input first.")
            if name == "finish":
                log("Final Answer: " + item["Final Answer"])
                return results, times, item["Final Answer"]
            call = f"Action: {name}\nAction Input: {json.dumps(args)}"
            log(call)
            history.append(call)
            if retry and (name, args) == retry:
                raise ValueError("The previous call failed. Change the faulty argument.")
            if required is not None:
                effective = dict(args)
                if name == "train_sklearn_model":
                    effective.setdefault("test_size", 0.2)
                elif name == "reduce_features":
                    effective.setdefault("n_features", 2)
                match = next((g for g in pending if g[0] == name and
                              all(effective.get(k) == v for k, v in g[1].items())), None)
                if match is None:
                    raise ValueError("This input is not an unfinished call. Use the checklist.")
        except (TypeError, ValueError) as error:
            obs = {"format_error": str(error)}
        else:
            try:
                obs = AVAILABLE_TOOLS[name](**args)
                json.dumps(obs, allow_nan=False)
            except Exception as error:
                obs = correction(error, args)
                if first_error_test and "shape mismatch" in str(error).lower():
                    first_error_test = None
                retry = (name, args)
            else:
                retry = None
                results.append((name, args, obs))
                if required is not None:
                    pending.remove(match)
        line = "Observation: " + json.dumps(obs, allow_nan=False)
        log(line)
        history.append(line)
    raise RuntimeError(f"Stopped after {max_iterations} model calls. Unfinished tasks: {pending}")


if __name__ == "__main__":
    run_agent_loop(input("Ask about a dataset or model: "))
