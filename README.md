# CSE 445 Assignment 3, Problem 2

I used Llama 3.2 in Ollama to choose and run Python tools. For example, I asked it to compare a decision tree, logistic regression and a random forest on Iris and Wine.

## How to run

I used Ubuntu 24.04 in WSL2, Python 3.12 and CPU PyTorch. Install [Ollama](https://docs.ollama.com/linux) in Ubuntu and start it. If it is already running, skip this step.

Open the project folder in Ubuntu and run

```bash
sudo apt install python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
bash run_wsl.sh
```

## Files

- `ml_tools.py` loads the data, trains the models, tunes parameters and selects features.
- `react_agent.py` checks each tool call and sends the result or error back to the model.
- `benchmark_runner.py` runs six tasks and saves the logs, response times and scores.
- `test_controller.py` checks how the agent handles errors without calling Ollama.

Open the latest folder in `runs` to see the results. I used five folds on the training data and kept 20% for testing. I made `summary.md` from the tool results because the model sometimes mixed up the test and validation scores. The file `comparison.md` checks the ranking and shows any tie.

To try your own question, run `python react_agent.py`. For example, ask how many samples and features the Iris dataset has.

I used the example code in the CSE 445 assignment, pages 3 to 8, and the [scikit-learn guide to cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).
