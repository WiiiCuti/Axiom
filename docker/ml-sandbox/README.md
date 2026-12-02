# ML Experiment Sandbox

Build from the repository root:

```bash
docker build -t axiom-ml-sandbox:latest docker/ml-sandbox
```

`classification_split` requests select `cpu_ml` and `fit_predict_split`. The service
resolves the runner from the saved request and records the image digest.
Single-function (`classification_single`) jobs retain their standard-library image
and interface.

Candidate interface:

```python
def fit(train_x, train_y, seed):
    # Fit preprocessing and the estimator on training data.
    return model

def predict(model, eval_x):
    return predictions
```

The runner fits once per seed. Main prediction and each protocol probe receive
copies of the fitted model and input with freshly loaded prediction functions.
The fitted model must support `copy.deepcopy`.

Split-runner baselines execute under the same image, CPU/RAM limits, seeds, and
timeouts as candidates, with baseline sources and executions persisted separately.

The Python entrypoints live in `src/experiments/sandbox/`. The runner sends their
source to Docker rather than importing them on the host. `WRAPPER` and `PROMPT`
remain aliases for single-function callers.

Real Docker tests are opt-in and require a dedicated PostgreSQL test database:

```bash
AXIOM_TEST_DOCKER=1 python3 -m pytest tests/test_services/test_experiments.py -q
```

Packages are installed at image build time; experiment jobs run without network access.
