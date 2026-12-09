# DeepForge Compute operations

This is a public, generic software infrastructure project. Its standard hosted runner has passed a secret-free startup test. Use this repository for its own public code tests and synthetic examples; do not use it to conceal private workloads, defeat service quotas, or publish proprietary research. Private research remains in private repositories and approved compute environments.

## Workflows

- runner-health.yml: independent Python/runner probe.
- cpu-ci.yml: compile, unit test, synthetic AdamW training on CPU; PRs get no provider credentials.
- provider-readiness.yml: manual main-only read-only auth or one synthetic Colab T4 test. It does not execute arbitrary user-supplied code or fetch private repositories.

## Credentials

For the optional provider check, review the code and restrict write access. Use short-lived access tokens in Actions secrets, not repository files. Existing private repository secrets do not transfer automatically. Public workflow logs and summaries are visible; only fixed diagnostic categories and synthetic measurements are emitted. Never add private research data, repository-wide PATs, refresh credentials, private notebooks or confidential results to this public repository. Keep long-lived OAuth refresh credentials only on a trusted private system; the local provider script supports COLAB_OAUTH_CLIENT_ID, COLAB_OAUTH_CLIENT_SECRET and COLAB_REFRESH_TOKEN there.

- COLAB_ACCESS_TOKEN: authorize https://www.googleapis.com/auth/colaboratory via Google OAuth Playground for the execution test. Read-only scope suffices for read-only tests. Rotate if expired. No refresh token required in this public repository.
- KAGGLE_API_TOKEN: raw KGAT_ token, only if you explicitly choose to enable the optional check. Prefer keeping broad account credentials in a private environment. Revoke exposed tokens.
- COLAB_QUOTA_PROJECT: optional variable for an authorized quota project. Leave unset unless required.

Secrets: https://github.com/AliRezaKhatibi/DeepForge-Compute/settings/secrets/actions

Run the manual provider workflow on main. Start with colab-auth. Only select colab-gpu if you authorize consuming free-tier capacity. The script checks subscription, T4 eligibility, scope and token lifetime before allocation. It discovers official MCP tools, requests a uniquely named runtime, uses a bounded same-ID retry for documented transient errors and sends fixed synthetic Python only to Google's official endpoint. A successful run must validate CUDA, T4 name, seed 42, 30 training steps, lower finite loss and a run-specific nonce; it also requests deletion of its own runtime. In case of cancellation, timeout or cleanup error, check active sessions manually. Free-tier eligibility does not guarantee capacity. No automated TPU or Kaggle GPU execution is certified here.

## Local or notebook fallback

Install PyTorch for your system from https://pytorch.org/get-started/locally/ and run:
```sh
python scripts/smoke.py --device cpu
python scripts/smoke.py --device cuda
```
The latter fails rather than silently falling back to CPU. Run the local tests with python -m unittest discover -s tests -v. For Google Colab, use the public notebook in notebooks/smoke.ipynb. For trusted local authenticated CLI, Google's official google-colab-cli supports colab run --gpu T4 scripts/smoke.py --device cuda; configure it according to its documentation before use. This path is not yet integration-tested here.

## Evidence and recovery

Read job summaries for public synthetic evidence (no uploaded artifact storage required). Check runner health first if no steps are recorded. HTTP 401 or insufficient token lifetime: replace token. HTTP 403: check scope/permission and provider policy. Quota/capacity failure: respect limits and use another authorized backend. Never mark eligibility or allocation alone as successful training. Kaggle auth does not establish GPU readiness.

References:
- https://docs.github.com/en/actions/concepts/billing-and-usage
- https://developers.google.com/colab/api/reference/mcp
- https://github.com/googlecolab/google-colab-cli
- https://www.kaggle.com/docs/api
