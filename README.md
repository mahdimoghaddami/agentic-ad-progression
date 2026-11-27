# agentic-ad-progression

**Authors:** Mahdi Moghaddami and Brett Piggott

## Repository Structure

```text
agentic-ad-progression/
├── README.md
├── pyproject.toml                      # uv / Python >=3.15
├── uv.lock                             # Locked Python dependencies
├── .python-version
├── .gitignore                          # Excludes data/, ...
├── data/
│   └── fc-matrices/                    # .npz functional connectivity matrices for different atlases 
│       ├── schaefer200_subcort14/      # 214*214 (Schaefer 200 + Harvard-Oxford Subcortical 14)
│       └── destrieux148_subcort14/     # 162*162 (Destrieux 148 + Harvard-Oxford Subcortical 14)     
└── src/
    └── agentic-ad-progression/
        ├── __init__.py
        ├── ...
```