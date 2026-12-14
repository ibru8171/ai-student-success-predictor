# 🎓 AI Student Success Predictor

> Early-warning system for schools and colleges: flags students at risk of failing early in the term and writes a support plan for each one.

[![tests](https://github.com/ibru8171/ai-student-success-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/ibru8171/ai-student-success-predictor/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![Claude](https://img.shields.io/badge/LLM-Claude-orange) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

![🎓 AI Student Success Predictor screenshot](docs/screenshot.png)

## The problem it solves

By the time final grades show that a student is struggling, it is too late to help. Attendance,
assignment scores, LMS activity and late submissions show warning signs weeks earlier. This tool
turns those signals into a ranked list of students who need support, the reasons, and a concrete
plan for teachers and mentors.

## Features

- **Class dashboard**: upload a CSV of a class and get every student's risk level (High / Medium / Low), sorted, with a downloadable report.
- **Weak areas** per student, compared with the median of students who passed.
- **Support plan** for each flagged student: teacher actions, student habits and what to monitor. Written by Claude, or rule-based when offline.
- **Single-student check** with sliders for advisors and counsellors.
- Shows which indicators matter most (feature importance).

## How it works

```
student indicators ──► Random Forest (class-balanced) ──► risk probability ──► level
        │
        └─► gap vs. successful peers' median ──► weakest areas ──► Claude / rules ──► support plan
```

Metrics on the synthetic data: ROC-AUC ≈ 0.95, recall on at-risk students ≈ 0.84. The model
favours recall so that fewer struggling students are missed.

## Quick start

```bash
git clone https://github.com/ibru8171/ai-student-success-predictor.git
cd ai-student-success-predictor
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. **It works without any API key**: the machine-learning
and rule-based parts run fully offline.

### Turn on the Claude features (optional)

With Claude enabled, each support plan is personalised to the student's indicators. Student IDs are never sent to Claude.

Sign in once with the Anthropic CLI (`ant auth login`), **or** set an API key from
https://console.anthropic.com:

```bash
# macOS/Linux
export ANTHROPIC_API_KEY=sk-ant-...
# Windows PowerShell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_MODEL` | `claude-opus-5-5` | Claude model to use |
| `CLAUDE_EFFORT` | `medium` | Reasoning effort: `low`, `medium`, `high`, `xhigh`, `max` |
| `AI_OFFLINE` | unset | Set to `1` to force offline mode |

If Claude declines a request, the API retries it automatically on a fallback model (server-side
fallback). If Claude is unreachable, the app falls back to its built-in logic, so it never breaks.

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
studentai/
  data.py          synthetic student generator + indicator definitions
  model.py         training, prediction, weak-area analysis
  intervention.py  Claude / rule-based support plan
  llm.py           Claude helper with offline fallback
app.py             Streamlit UI
tests/             pytest suite
```

## Data, fairness and limitations

- Trained on **synthetic data**. Retrain with `train_model(your_dataframe)` on your institution's records,
  and check that the model performs equally well across student groups before using it.
- Use it to offer **support**, never to penalise or label students.
- Keep student records private and follow your institution's data-protection policy.

## License

MIT. See [LICENSE](LICENSE).
