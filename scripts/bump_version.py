import json, re, sys
from pathlib import Path

def main():
    assert len(sys.argv) == 2, "Usage: python3 scripts/bump_version.py X.Y.Z"
    v = sys.argv[1]
    assert re.match(r"^\d+\.\d+\.\d+$", v), f"Invalid semver: {v}"
    for p, pat, rep in [
        ("Cargo.toml", r'version = "\d+\.\d+\.\d+"', f'version = "{v}"'),
        ("bindings/python/pyproject.toml", r'version = "\d+\.\d+\.\d+"', f'version = "{v}"'),
        ("bindings/r/DESCRIPTION", r'Version: \d+\.\d+\.\d+', f'Version: {v}'),
        ("CITATION.cff", r'version: "\d+\.\d+\.\d+"', f'version: "{v}"'),
        ("docs/index.md", r'v\d+\.\d+\.\d+', f'v{v}'),
    ]:
        f = Path(p)
        if f.exists():
            f.write_text(re.sub(pat, rep, f.read_text(encoding="utf-8")), encoding="utf-8")
    zf = Path(".zenodo.json")
    if zf.exists():
        d = json.loads(zf.read_text(encoding="utf-8"))
        d["version"] = v
        zf.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    print(f"Synced version {v} across all project files.")

if __name__ == "__main__":
    main()
