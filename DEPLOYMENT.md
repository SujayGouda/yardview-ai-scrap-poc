# YardView AI — repository & hosting handoff

**Release scope:** real zero-shot mixed-scrap POC. The repository includes application source, 24 generated demo images, depth math fixture, tests and Docker deployment assets. It does not include proprietary site photos, field-level model predictions, checkpoints, access keys, or actual customer uploads. The model weights download from a fixed upstream revision during the container build.

## 1. Create a private GitHub repository

Install the GitHub CLI and sign in to **your personal GitHub account**. Confirm that account is authorized for this work; do not make the repository public without company approval.

From the unzipped project directory:

```bash
gh auth login
gh auth status
git init -b main
git add .
git diff --cached --stat
git commit -m "Initial YardView AI real-inference POC"
gh repo create yardview-ai-scrap-poc --private --source=. --remote=origin --push
gh repo view --web
```

If the repo is already initialized, skip git init and commit if there are no new changes. Verify the GitHub repository shows **Private**, then copy its actual URL into the workbook. Do not invent a repository link. The CI workflow exercises geometry, API routing and hosted-authentication tests without downloading the model. Full model tests are separate.

## 2. Deploy to an approved Linux VM (NVIDIA GPU recommended)

A CPU-only host can execute real inference but was slow (several minutes per tiled photo). For a client demo prefer a GPU with enough memory; verify driver, GPU memory and available capacity first. Do not interrupt any active training jobs or install/modify host drivers without approval.

Prerequisites: Docker Engine, Docker Compose plugin, outbound access to package/model repositories during build. GPU mode also needs a working NVIDIA driver and NVIDIA Container Toolkit. Python uses PyTorch 2.7.1 + CUDA 12.6 in the GPU image; confirm host driver compatibility before building. No cloud service or fee is created by these instructions.

```bash
git clone <actual-private-github-repo-url>
cd yardview-ai-scrap-poc
cp .env.example .env
# Edit .env locally; choose a unique username and a strong password of at least 16 characters.
chmod 600 .env
```

GPU:
```bash
nvidia-smi
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
docker compose -f compose.yaml -f compose.gpu.yaml logs -f yardview
```

CPU alternative:
```bash
docker compose up -d --build
docker compose logs -f yardview
```

The service is bound to the server loopback address on port 8000. The image uses a non-root runtime user, one Gunicorn worker with four threads, an authentication gate, a one-at-a-time analysis slot, no debug mode, and an unauthenticated minimal liveness endpoint. The weights are baked into the image, so no image upload or inference request is sent to the model provider. The first actual inference initializes the model. This is a POC and not hardened for unrestricted public Internet traffic.

## 3. Verify before sharing

```bash
curl --fail http://127.0.0.1:8000/healthz
curl -I http://127.0.0.1:8000/
# curl prompts for the password; don't put it in command history.
curl --fail -u demo http://127.0.0.1:8000/api/status
```

Expected: liveness returns {"status":"ok"}; unauthenticated UI requests return 401; authenticated status returns the real model ID and readiness. Access remotely over an SSH tunnel:

```bash
ssh -L 8000:127.0.0.1:8000 <authorized-user>@<approved-server>
```

Open http://127.0.0.1:8000 in your browser, sign in and run the generated sample with the cargo or tiled strategy. Confirm actual detections, model ID, device, crop passes and elapsed time; then run the synthetic depth fixture. If no region is found, the app returns an empty set rather than inventing outputs.

For a shareable web link, have the approved VM administrator configure company VPN or HTTPS reverse proxy with appropriate access policies, request-size limit (25 MB), long upstream timeout (e.g. 900s for this POC) and rate limiting. Do not expose plaintext Basic auth, raw port 8000 or unauthenticated upload endpoints over the Internet. Agree on retention and handling of client uploads, and never use real client data without authorization. Share credentials using approved secret-sharing, not GitHub, the workbook, or chat.

Record the real HTTPS URL only after an authorized browser successfully loads it and executes model inference. GitHub Pages is not suitable for this backend: https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site

## 4. Stop / restart

```bash
docker compose stop
docker compose up -d
```

For the GPU deployment use the same two `-f` flags for each Compose command. Do not destroy server data or replace an existing deployment without review.

## Release validation

API, geometry, hosted authentication and actual sample inference are distinct checks. The real model was already executed in the prior validation build, but the new container must be built and verified on its target host. No public GitHub or live hosting URL is implied by the release package.
