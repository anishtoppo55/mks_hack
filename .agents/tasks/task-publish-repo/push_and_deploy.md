# Push to GitHub and deploy on Streamlit Community Cloud

Run every command from the repository root (`/media/anish/win/competition/mks3`).

## 1. Create the GitHub repository

Create an empty repository on GitHub (no README, no .gitignore, no license, so the first push does not conflict).

## 2. Add the remote and push only `main`

```bash
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```

Push only `main`. Do not use `git push --all` or `git push --mirror`: the local branch `r6-origins` holds the rejected
`r6_origins` experiment and is not meant for GitHub. You may delete it locally if you no longer need it:

```bash
git branch -D r6-origins
```

Check the push:

```bash
git ls-remote origin          # lists refs/heads/main only
git status                    # "Your branch is up to date with 'origin/main'"
```

## 3. Deploy on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub (allow access to the repository).
2. Click `New app` (or `Create app`, then deploy from a GitHub repository).
3. Settings:
   - Repository: `<user>/<repo>`
   - Branch: `main`
   - Main file path: `dashboard/app.py`
   - `Advanced settings`: Python version `3.10`. No secrets are needed.
4. Click `Deploy`.

Community Cloud installs `dashboard/requirements.txt` (the file next to the main file) and runs the app from the
repository root, so the app reads the committed files under `data/processed`, `reports` and `outputs`.
After the app is live, put its URL in README.md under `Live demo` (`Live app: <URL>`), commit and push.

## 4. Delete the local .git backup after the push is confirmed

Before the history rewrite, the original repository was backed up inside the workspace (both folders are ignored by
git and are never pushed):

- `.git-backup-pre-filter-repo/`: copy of the original `.git` (about 451 MB, with the old history including `venv/`)
- `.git-backup-pre-filter-repo-worktree/`: copies of the large parquet files that the rewrite removed from history

Once GitHub shows the repository and the Streamlit app works, delete them:

```bash
rm -rf .git-backup-pre-filter-repo .git-backup-pre-filter-repo-worktree
```

The `/.git-backup-*/` line in `.gitignore` can stay; it is harmless once the folders are gone.
