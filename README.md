# Premature Problem-Solving Detector

**ARI 510 · Group 1 · University of Michigan–Flint**

A browser-based binary text classifier that predicts whether a counseling response offers solution-directed guidance before adequately acknowledging a person's emotional concern. For research and educational purposes only; use fictional inputs, never confidential or real patient information.

## Use the application

[Open the Streamlit application](https://premature-problem-solving-n4zqdrrtcf4bmn2gr9juji.streamlit.app/)

1. Enter the person's concern in **Counseling context**.
2. Enter the counselor's reply in **Counselor's response**.
3. Select **Analyze response** to see the predicted class, SVM confidence indicator and prediction time.

The three optional fictional examples simply populate the input fields. No example or mode selection is required. The model always performs the same binary classification. The system accepts English text, up to 4,000 combined characters and 512 BERT tokens.

**Output:** `1` = Premature Problem-Solving (guidance before adequate emotional acknowledgment); `0` = Not Premature Problem-Solving (acknowledgment before guidance, or supportive/exploratory response without premature guidance). Advice alone is not automatically premature. The absolute SVM decision score is an uncalibrated confidence indicator: larger values indicate greater separation from the decision boundary in decision-score units, not a calibrated probability or percentage. Do not interpret it as clinical confidence or a guarantee of correctness.

## Run locally

Use Python 3.13 on a supported CPU platform. From the repository directory, run these two commands:

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. On first inference, the app downloads public BERT weights and tokenizer from Hugging Face. Internet access is needed for that first download; inference runs locally thereafter. The trusted trained SVM is bundled as `joyce_svm.joblib`; no API key, paid LLM service, or retraining is required. CPU-only PyTorch wheels are intended for supported Linux/Windows platforms; other platforms may require an equivalent CPU build.

## System design

```mermaid
flowchart TD
  A[Context and response] --> B[Validate inputs and tokenize as a pair]
  B --> C[Frozen BERT base uncased]
  C --> D[768-dimensional CLS embedding]
  D --> E[Trained linear-kernel SVC]
  E --> F[Predicted class and SVM decision margin]
```

Adapted from **Joyce Mitchual, Competition3.ipynb, Run 3**. The original approach uses frozen `bert-base-uncased` CLS embeddings, paired-text tokenization, a maximum length of 512 tokens and SVC with a linear kernel, C=1.0, balanced class weights and random_state=42. It was fitted on 120 training records. Reproducing the notebook yielded the original validation Macro F1 of **0.71291866** (30 records), with accuracy **0.73333333** (22/30 correct). The original classifier and prediction pipeline are preserved in this interface revision. The BERT model revision is configured as `main`, so the upstream checkpoint could change in the future. The classifier artifact is identical to the one published in the linked Hugging Face model repository after decompression.

### Deployment observations

The Streamlit deployment produced live predictions without login in Chrome Incognito. The updated interface produced prediction times of 78.05 ms and 94.24 ms on the two demonstration examples below (approximately 86 ms mean across these two requests, excluding initial model loading and request waiting). These are individual observations, not a latency benchmark. Streamlit Community Cloud may sleep after inactivity; maintain and verify availability from the presentation start until at least 48 hours afterward. No external prediction API is provided or required by the assignment.

## Verified evaluation results

The original Run 3 validation result was reproduced exactly. For full-test evaluation, the 60 reproduced predictions were joined to the competition host's ground-truth `solution.csv` by unique `id`. All IDs matched one-to-one; both label columns were binary. Macro F1 was calculated over all 60 records together, not by averaging the two leaderboard scores. Test labels were not used to train or tune the classifier.

| Evaluation split | Records | Macro F1 | Accuracy |
|---|---:|---:|---:|
| Validation | 30 | 0.71291866 | 73.33% |
| Public test | 30 | 0.67032967 | — |
| Private test | 30 | 0.65277778 | — |
| Full test | 60 | **0.66222222** | **68.33% (41/60)** |

The reproduced full-test Macro F1 matches Joyce's reported Run 3 score to the reported precision (0.662222). The validation confusion matrix was `[[7, 5], [3, 15]]`. The full-test confusion matrix below uses rows for actual labels and columns for predicted labels, in class order 0, 1.

| Actual / Predicted | 0 — Not Premature | 1 — Premature |
|---|---:|---:|
| 0 — Not Premature | 13 | 10 |
| 1 — Premature | 9 | 28 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 — Not Premature | 0.590909 | 0.565217 | 0.577778 | 23 |
| 1 — Premature | 0.736842 | 0.756757 | 0.746667 | 37 |
| Macro average | 0.663876 | 0.660987 | 0.662222 | 60 |

### Independently verified model comparison (subset)

All of the following scores were recomputed on the same full test set from available submission CSVs. This table is a verified subset, not the complete Step 0 competition leaderboard.

| Approach | Full-test Macro F1 | Full-test accuracy | Practical deployment consideration |
|---|---:|---:|---|
| GPT-6 zero-shot (original ChatGPT experiment) | 0.710145 | 71.67% | Automatic standalone inference requires compatible model/API access; original exact variant was not recorded |
| **Frozen BERT + Linear SVM (selected; Joyce Mitchual, Run 3)** | **0.662222** | **68.33%** | CPU inference verified; no paid prediction API; requires pretrained BERT weights |
| Stratified random baseline | 0.462797 | 51.67% | Lightweight but ignores input content |
| TF-IDF + Logistic Regression | 0.457884 | 48.33% | Lightweight and independent of external inference APIs |
| Majority baseline | 0.381443 | 61.67% | Constant prediction; does not analyze input content |

The team chose BERT + Linear SVM. Its Macro F1 is 0.047923 (4.79 percentage points) below the original GPT-6 result, but we demonstrated working independent CPU inference, a public no-cost hosting deployment, and a fresh local installation. The GPT-6 scores refer to the original manual zero-shot predictions, not to a separately evaluated deployed API version. The complete competition leaderboard and broader cross-model error analysis belong in the final team documentation.

The private ground-truth file and record-level predictions are not included in this public repository. Only aggregate evaluation results are reported.

## Reproducibility checks

On December 6, 2026, a fresh repository download was installed on Windows using Python 3.13.0 and a new virtual environment. All required dependencies installed successfully, including CPU-only PyTorch. Running `python -m unittest test_app.py -v` completed both tests successfully (`Ran 2 tests in 26.956s`, `OK`). These tests cover the three example inputs and invalid text type, empty input, excessive character length and excessive token length. The examples test checks valid output format and nonnegative margins; it does not assert perfect classification accuracy. A local Streamlit launch and live prediction were also verified: the emotional acknowledgment example returned Not Premature with a margin of 0.879 and inference time of 76.63 ms. Initial BERT loading warnings about unused pretraining heads are expected for feature extraction. The token-length warning during the invalid-input test did not cause a crash.

Public access without login was tested in Chrome Incognito. Live predictions were also tested after the interface revision. Before submission, teammates should verify all three optional example buttons on the final public interface and test the link from another device. The application must stay accessible through at least 48 hours after presentations.

## Demonstration examples

These fictional examples were tested on the updated public deployment. Both predictions are reported as observed, including the incorrect prediction.

| Context | Response | Expected class | Observed prediction | Inference time |
|---|---|---|---|---:|
| I feel lonely and depressed after moving to a new city. | That sounds like a difficult transition. Can you tell me more about how you have been feeling? | Not Premature (0) | Not Premature (0) | 94.24 ms |
| I feel anxious and overwhelmed by my studies. | You should stop worrying and make a study schedule. | Premature (1) | Not Premature (0) | 78.05 ms |

The expected labels follow the task's sequencing rule; these examples are synthetic demonstrations, not additional labeled test-set results.

## Project links

- [Live application](https://premature-problem-solving-n4zqdrrtcf4bmn2gr9juji.streamlit.app/)
- [Hugging Face model card and classifier](https://huggingface.co/OctavioClamont/ari510-bert-svm-premature-problem-solving)
- [Hugging Face dataset repository](https://huggingface.co/datasets/OctavioClamont/Detecting_Premature_Problem_Solving_in_Counseling_Responses)

## Repository contents

| File | Purpose |
|---|---|
| `streamlit_app.py` | Browser UI, optional examples and input validation |
| `predictor.py` | Model loading, paired-text BERT feature extraction, prediction and timing |
| `joyce_svm.joblib` | Trusted fitted SVM classifier |
| `model_config.json` | BERT model and tokenizer configuration |
| `requirements.txt` | Pinned Python dependencies |
| `test_app.py` | Model and invalid-input checks |

Run `python -m unittest test_app.py` after installing dependencies. Tests require initial model downloads. For deployment, use Streamlit Community Cloud with `streamlit_app.py` as the entry point and Python 3.13. No secrets are required.

## Limitations and responsible use

- This model predicts one sequencing behavior in a text pair, not clinical quality, diagnosis, safety, counselor competence or treatment effectiveness.
- Only English text is supported. Excessively long inputs are rejected rather than silently truncated.
- The training set contains only 120 labeled examples; the validation and test sets contain 30 and 60 examples. Full-test error analysis of this classifier alone shows 9 missed premature responses and 10 false alarms. This does not establish error patterns shared across other models or annotator disagreement. The SVM margin is not a calibrated probability, and the system can make confident-looking mistakes.
- The updated cloud application incorrectly classified the response “You should stop worrying and make a study schedule” to “I feel anxious and overwhelmed by my studies” as Not Premature. A possible explanation is that the model learns imperfect patterns from a small dataset rather than explicitly enforcing the order of acknowledgment and guidance.
- No flagging or application-level input logging is implemented. The hosting provider may have its own operational logs. Only use fictional inputs.
- Do not publish the original counseling records or private test labels without appropriate permission. The team must ensure data, trained-artifact and code redistribution complies with the applicable licenses and course permissions. BERT model and license information: https://huggingface.co/google-bert/bert-base-uncased.

## Project status and attribution

The team selected frozen BERT + Linear SVM as its final approach, adapted from Joyce Mitchual's competition submission (Run 3). Sirajum Muneer reproduced the approach and built/deployed the application with AI coding assistance. The selection prioritizes independent CPU inference, reproducibility, and avoiding paid LLM APIs. The full-test Macro F1 has been independently verified as 0.66222222 on all 60 test records, matching the reported Run 3 result. The fresh Windows installation and local prediction test succeeded. The final model selection was confirmed by the team.

This README documents the Step 4 system, verified evaluation results, and a substantial part of the Step 5 user guide. The final team user guide should also incorporate the complete Step 0 leaderboard (linked or embedded), Step 1 cross-model error analysis and annotation disagreement findings, confirmed contributions of all team members, and verified licensing/permissions. Follow the course's required generative AI disclosure format. The model card should report the independently verified full-test results above. No change to the application or classifier is required for this documentation update.
