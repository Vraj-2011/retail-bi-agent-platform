# Deployment Guide

This document was NOT executed/verified in a sandbox (no Docker or cloud
access available there) -- it's written from documented best practices and
should be treated as a careful starting point, not a guarantee. Expect to
troubleshoot a bit, and that troubleshooting is itself worth remembering
as part of your project story.

## 1. Build and run locally with Docker

```bash
# Build the image
docker build -t retail-bi-api .

# The container needs the warehouse + trained model, which are generated
# artifacts, not baked into the image. Run the pipeline first, then mount
# the data/models directories in:
docker run -p 8000:8000 \
  -v "$(pwd)/data/processed:/app/data/processed" \
  -v "$(pwd)/models:/app/models" \
  -e GOOGLE_API_KEY=your-key-here \
  retail-bi-api
```

Visit http://localhost:8000/docs to confirm it's running (FastAPI's
auto-generated interactive API docs).

## 2. Deploy to Azure (matches the cloud most target job postings named)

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

Note: this deploys the API code, but the warehouse/model files still need
to get into the container somehow -- either bake them into the image for
a portfolio deployment (simplest, though it makes the image large), or
set up a proper data volume/blob storage mount for a more production-style
setup. For a portfolio project, baking them in is the pragmatic choice;
just say so if asked about it in an interview -- it's a legitimate,
explainable tradeoff, not a hidden shortcut.

## 3. Simpler/faster alternative: Render.com

If Azure setup feels like too much friction to get something live quickly,
Render has a genuine free tier for web services with native Docker support
and no credit card required to start:

1. Push this repo to GitHub.
2. Go to https://render.com, sign in with GitHub.
3. New -> Web Service -> select this repo.
4. Render detects the `Dockerfile` automatically.
5. Add `GOOGLE_API_KEY` as an environment variable in Render's dashboard.
6. Deploy. Render free-tier services spin down after inactivity and take
   ~30s to wake back up on the next request -- fine for a portfolio demo,
   worth knowing if you're showing it live in an interview.

## 4. GitHub Actions CD (optional, once you've picked a platform)

Once your deployment target is decided and stable, add a second workflow
(`.github/workflows/cd.yml`) that builds and pushes the Docker image and
triggers a deployment on every push to `main`. This wasn't built yet --
worth doing once you've confirmed the manual deployment path above works
in the platform you choose, since automating a deployment process you
haven't yet manually done successfully once is a common source of very
confusing CI/CD failures.
