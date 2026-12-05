# Deploying XTALDIST Documentation to GitHub Pages

## Option A: MkDocs Material (Recommended)

MkDocs Material gives you a beautiful, searchable, responsive documentation site with zero JavaScript writing.

### 1. Install MkDocs

```bash
pip install mkdocs-material mkdocs-glightbox
```

### 2. Create `mkdocs.yml` in the repo root

```yaml
site_name: XTALDIST
site_description: Crystal Distance Metric with Elemental Embeddings
repo_url: https://github.com/YOUR_USERNAME/XTALDIST
theme:
  name: material
  features:
    - navigation.tabs
    - navigation.sections
    - navigation.expand
    - content.code.copy
    - search.suggest
  palette:
    - scheme: default
      primary: indigo
      accent: teal

plugins:
  - search
  - glightbox  # clickable image lightboxes

nav:
  - Home: index.md
  - API:
    - Overview: api/overview.md
  - Benchmarks:
    - Overview: benchmarks/README.md
    - Phase 1 – Global Embeddings: benchmarks/GUIDE_PHASE1.md
    - Phase 2 – Hull Embeddings: benchmarks/GUIDE_PHASE2.md
    - Phase 3 – Property Analysis: benchmarks/GUIDE_PHASE3.md
    - Phase 4 – Std Deviation: benchmarks/GUIDE_PHASE4.md
    - Phase 5 – Dynamic Embeddings: benchmarks/GUIDE_PHASE5.md
    - Phase 6 – Static PCA: benchmarks/GUIDE_PHASE6.md
    - Phase 7 – Dynamic PCA: benchmarks/GUIDE_PHASE7.md
    - Phase 8 – Final Validation: benchmarks/GUIDE_PHASE8.md

markdown_extensions:
  - pymdownx.arithmatex:
      generic: true
  - pymdownx.highlight
  - pymdownx.superfences
  - admonition
  - tables
  - toc:
      permalink: true

extra_javascript:
  - https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js
```

### 3. Create the `docs/` folder structure

MkDocs serves from a `docs/` directory. You can either:

**Option A (symlinks):** Symlink your existing files into `docs/`:
```bash
mkdir -p docs/benchmarks
# Copy the main README as the homepage
cp README.md docs/index.md
# Symlink benchmark guides
ln -s ../../benchmarks/elemental_embeddings_benchmarking/README.md docs/benchmarks/README.md
ln -s ../../benchmarks/elemental_embeddings_benchmarking/GUIDE_PHASE1.md docs/benchmarks/GUIDE_PHASE1.md
# ... etc for each phase
ln -s ../../benchmarks/elemental_embeddings_benchmarking/figures docs/benchmarks/figures
```

**Option B (copy at build time):** Add a pre-build script that copies files into `docs/` before `mkdocs build`.

### 4. Test locally

```bash
mkdocs serve
# Opens at http://127.0.0.1:8000
```

### 5. Deploy to GitHub Pages

```bash
mkdocs gh-deploy
```

This builds the site and pushes it to the `gh-pages` branch. GitHub will automatically serve it at:
```
https://YOUR_USERNAME.github.io/XTALDIST/
```

### 6. Enable in GitHub Settings

1. Go to **Settings → Pages**
2. Set Source to: **Deploy from a branch**
3. Select branch: `gh-pages` / `/ (root)`
4. Save

---

## Option B: GitHub Actions (Automatic Deployment)

For automatic deployment on every push to `main`:

Create `.github/workflows/docs.yml`:

```yaml
name: Deploy Docs
on:
  push:
    branches: [main]

permissions:
  contents: read
  pages: write
  id-token: write

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - run: pip install mkdocs-material mkdocs-glightbox
      - run: mkdocs build
      - uses: actions/upload-pages-artifact@v3
        with:
          path: site/
      - uses: actions/deploy-pages@v4
```

Then in **Settings → Pages**, set Source to **GitHub Actions**.

---

## Image References in Markdown

For figures to display correctly on GitHub Pages, use relative paths in your guide markdown files:

```markdown
![Phase 7 PCA Shootout](./figures/phase7_dynamic_pca_shootout.png)
```

Since we excluded `.jpg` from git, reference the `.png` versions in all documentation.

---

## Summary of Steps

1. `pip install mkdocs-material mkdocs-glightbox`
2. Create `mkdocs.yml` in repo root (template above)
3. Set up `docs/` with symlinks or copies to your markdown + figures
4. `mkdocs serve` to preview locally
5. `mkdocs gh-deploy` to publish (or set up GitHub Actions for auto-deploy)
6. Enable GitHub Pages in repo settings
