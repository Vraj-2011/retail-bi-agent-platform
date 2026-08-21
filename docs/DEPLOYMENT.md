# Deployment Guide

This document was written from documented best practices and verified
step by step where possible in this project (the Dockerfile's pipeline
commands, the healthcheck script's failure-mode logic). The actual cloud
deployment itself needs to be run and confirmed on your end -- no Docker
or cloud access was available while building this.

## 1. Build and run locally with Docker

```bash
docker build -t retail-bi-api .
```

This will take longer than a typical Docker build -- it's genuinely
running the full data pipeline (data generation, cleaning, warehouse
load, and LSTM model training) as part of the build, so the resulting
image is fully self-contained with real data and a trained model baked
in. Watch the build output; you'll see the same pipeline logs you've
already seen running these scripts locally.

```bash
docker run -p 8000:8000 -e GOOGLE_API_KEY=your-key-here retail-bi-api
```

Visit http://localhost:8000/docs to confirm it's running (FastAPI's
auto-generated interactive API docs).

## 2. Deploy to Render.com (recommended starting point -- free, fast)

Render has a genuine free tier for web services with native Docker
support and no credit card required to start. Since the Dockerfile is
self-contained (see above), no external data source or volume is needed.

**Steps:**

1. Push this repo to GitHub (if you haven't already).
2. Go to https://render.com, sign in with your GitHub account.
3. Click **New** -> **Web Service**.
4. Connect your GitHub account if prompted, then select this repository.
5. Render should auto-detect the `Dockerfile` and set Language to
   **Docker**. If it doesn't, set this manually.
6. Choose the **Free** instance type.
7. Under **Environment Variables**, add:
   - `GOOGLE_API_KEY` = your Gemini key
   - (optional) `WAREHOUSE_BACKEND` = `snowflake`, plus your three
     `SNOWFLAKE_*` credentials, if you want the deployed version to query
     Snowflake instead of the baked-in DuckDB data
8. Click **Create Web Service**.

**What to expect:** the build will take several minutes longer than a
typical web app, because it's genuinely training an LSTM model as part
of the build, not just installing dependencies. Watch the build logs in
Render's dashboard -- you should see the same pipeline output you've
already seen locally (row counts, data quality report, training loss,
eval metrics) scroll by during the build.

**Important Render-specific details, already handled in the Dockerfile:**
- Render expects your app to listen on the port given by the `PORT`
  environment variable (commonly 10000), not a fixed port -- the
  Dockerfile's `CMD` already reads `$PORT` correctly for this.
- Render's free tier spins your service down after ~15 minutes of
  inactivity and takes ~30-50 seconds to wake back up on the next
  request. Expected and fine for a portfolio demo -- just don't be
  surprised by it, and mention it if you're showing this live in an
  interview so a slow first load doesn't seem like a bug.

Once deployed, your live URLs will be:
- `https://your-service-name.onrender.com/ui/` -- the chat interface
- `https://your-service-name.onrender.com/docs` -- interactive API docs

## 3. Alternative: Deploy to Azure (matches the cloud most target job postings named)

**Recommended path: Azure Container Apps** (has a genuine monthly free
grant, and is Microsoft's current recommended approach over the older
App Service for Containers for new projects).

```bash
# Install the Azure CLI if you haven't: https://learn.microsoft.com/cli/azure/install-azure-cli

az login

# Create a resource group
az group create --name retail-bi-rg --location eastus

# Create an Azure Container Registry (ACR) to hold your image
az acr create --resource-group retail-bi-rg --name retailbiacr --sku Basic
az acr login --name retailbiacr

# Build and push the image to ACR
docker tag retail-bi-api retailbiacr.azurecr.io/retail-bi-api:v1
docker push retailbiacr.azurecr.io/retail-bi-api:v1

# Create a Container App environment and deploy
az containerapp env create --name retail-bi-env --resource-group retail-bi-rg --location eastus

az containerapp create \
  --name retail-bi-api \
  --resource-group retail-bi-rg \
  --environment retail-bi-env \
  --image retailbiacr.azurecr.io/retail-bi-api:v1 \
  --target-port 8000 \
  --ingress external \
  --env-vars GOOGLE_API_KEY=your-key-here
```

Since the image is self-contained (data + model baked in at build time),
no extra volume/storage setup is needed here either.

## 4. GitHub Actions CD (optional, once you've picked a platform)

Once your deployment target is decided and stable, add a second workflow
(`.github/workflows/cd.yml`) that builds and pushes the Docker image and
triggers a deployment on every push to `main`. Worth doing once you've
confirmed the manual deployment path above works, since automating a
deployment process you haven't yet manually done successfully once is a
common source of very confusing CI/CD failures.
