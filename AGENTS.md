# Local validation

Run `scripts/check.sh` locally. When changing the ONNX example, use a Python
environment with `requirements-ort.txt` installed and run
`PYTHON=.venv/bin/python scripts/check.sh --ort`. Only stage relevant files.
Commit and push validated changes. Keep GitHub Actions manual-only with
`workflow_dispatch` and launch a run only on explicit request.
