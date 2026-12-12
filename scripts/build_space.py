"""Assemble a Hugging Face Space (Docker) in deploy/space/.

The Space is its own small git repo containing only the app and the
precomputed artifacts -- no raw data, no pipeline. Normally the GitHub Actions
workflow (.github/workflows/update-predictions.yml) builds and pushes it. To
deploy by hand instead:

    python scripts/build_space.py
    cd deploy/space
    git init -b main
    git add . && git commit -m "Deploy"
    git push --force https://huggingface.co/spaces/<your-username>/nfl-win-probability main
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "space"

README = """---
title: NFL Win Probability
emoji: 🏈
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: NFL game win probabilities, model vs. betting market
---

Interactive app for the NFL win-probability model. Source code, pipeline and
write-up: see the GitHub repository linked from the app's "How it works" tab.
"""

# Hugging Face stores binary files through Git LFS.
GITATTRIBUTES = """*.parquet filter=lfs diff=lfs merge=lfs -text
*.png filter=lfs diff=lfs merge=lfs -text
"""

DOCKERFILE = """FROM python:3.12-slim
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .
ENV PATH=/home/user/.local/bin:$PATH \\
    ARTIFACTS_DIR=/home/user/app/artifacts
EXPOSE 7860
CMD ["shiny", "run", "app.py", "--host", "0.0.0.0", "--port", "7860"]
"""


def main():
    if OUT.exists():
        # keep an existing .git so redeploys are a normal push
        for p in OUT.iterdir():
            if p.name not in (".git", ".gitattributes"):
                # ignore_errors: on Windows, OneDrive can briefly lock an emptied folder;
                # copytree(dirs_exist_ok=True) below refills it either way.
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
    OUT.mkdir(parents=True, exist_ok=True)

    shutil.copy(ROOT / "app" / "app.py", OUT / "app.py")
    shutil.copy(ROOT / "app" / "requirements.txt", OUT / "requirements.txt")
    shutil.copytree(ROOT / "artifacts", OUT / "artifacts", dirs_exist_ok=True)
    (OUT / "README.md").write_text(README, encoding="utf-8")
    (OUT / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (OUT / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")
    print("Space ready in", OUT)


if __name__ == "__main__":
    main()
