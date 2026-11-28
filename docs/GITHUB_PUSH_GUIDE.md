# Hassaan handover and GitHub push

The single Hassaan notebook for Sara is `notebooks/data_lead__code_file.ipynb`. Its cells and outputs are preserved exactly. Sara should continue her experiments in a new section of this notebook. Ayesha?s work remains under `Paper lead/`.

## Verify the handover

From the repository root, run:

```powershell
python -m pytest tests -q
git status --short
```

The prepared Penn-Fudan images and labels are in `PennFudanYOLO/`. Do not add model checkpoints, archives, the local `hassaan_work/` scratch folder, or unrelated files.

## Push the Hassaan handover branch

In the existing checkout, stage only the handover documentation, notebook structure, and builder changes:

```powershell
git switch hassaan/data-lead
git add -A -- README.md .gitignore docs/GITHUB_PUSH_GUIDE.md scripts/build_notebooks.py notebooks
git status --short
git diff --cached --stat
git commit -m "Keep one Hassaan data lead notebook for Sara"
git push origin hassaan/data-lead
```

Open a pull request from `hassaan/data-lead` to `main` if the team uses pull requests.
