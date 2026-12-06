# Premature Problem-Solving Detector — provisional Streamlit prototype

ARI 510 Group 1. Classifies whether solution-directed guidance precedes adequate emotional acknowledgment (1) or not (0). Educational use only; fictional inputs only.

## Run locally

Use Python 3.13 on a supported CPU platform. From this directory:

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. On the first prediction, BERT weights download from Hugging Face. The trained classifier is included; no paid API or retraining is required. Load only the trusted bundled model. The CPU-only PyTorch dependency is intended for supported Linux/Windows platforms; other platforms may require their equivalent CPU build.

## Deploy on Streamlit Community Cloud

With team permission, upload this folder's contents to a GitHub repository. On https://share.streamlit.io/ create an app from the repository, choose branch `main`, entrypoint `streamlit_app.py`, and Python 3.13 in Advanced settings. Deploy, test the examples and invalid inputs, and record measured hosted prediction times. The hosted URL is not yet available. Streamlit UI only; no external prediction API is provided. Keep the deployed service available throughout presentations and the required 48-hour period afterward. Resource limits and sleeping behavior may affect availability; check from a signed-out browser and use another hosting option if necessary.

## Implementation and attribution

Adapted from Joyce Mitchual's Competition3.ipynb, Run 3: paired context/response tokenization, frozen bert-base-uncased CLS embeddings (768 dimensions), SVC with linear kernel, C=1.0, balanced class weights, random_state=42. Trained on the 120 training records; reproduced Macro F1 of 0.71291866 on 30 validation records. No retraining for this packaging. The 60-record full-test score is not independently verified because ground truth is unavailable. Final model selection is not yet confirmed.

The app rejects blank, non-text and excessive inputs; inputs longer than 512 BERT tokens are rejected rather than truncated. Three synthetic examples are included. The displayed SVM margin is an uncalibrated decision-strength indicator, not a probability. The model may misclassify even obvious direct advice; it is not suitable for clinical decisions. The Streamlit interface does not implement flagging or application-level input logging. Do not upload the private raw dataset or test labels to the public repo. Verify data/model/code redistribution permissions before publishing the classifier. BERT license and original model information: https://huggingface.co/google-bert/bert-base-uncased. AI assistance was used to adapt the application code; disclose according to course instructions.

This is not the final Step 5 guide: team contributions, comparison/error analysis, verified links, full-test results, license review and deployed timing require final team confirmation.

## Tests

`python -m unittest test_app.py` runs model and validation checks after dependencies are installed. Cloud execution and full-test score have not yet been verified. The Streamlit conversion retains the original model weights, tokenizer configuration, classification and SVM margin computation.
