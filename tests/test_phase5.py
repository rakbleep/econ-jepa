"""Phase 5 verification tests for results notebook, export_demo_assets, demo HTML, and README."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.prepare_dhs_shards import build_shards

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_temp_cfg(
    base_name: str,
    dst: Path,
    shard_dir: Path,
    splits_path: Path,
    output_dir: Path,
) -> Path:
    cfg = yaml.safe_load((_REPO_ROOT / "configs" / base_name).read_text(encoding="utf-8"))
    cfg.setdefault("experiment", {})
    cfg["experiment"]["output_dir"] = str(output_dir)
    cfg.setdefault("data", {})
    cfg["data"]["shard_dir"] = str(shard_dir)
    cfg["data"]["splits_path"] = str(splits_path)
    cfg["data"]["norm_stats_path"] = str(shard_dir / "norm_stats.json")
    cfg["data"]["drop_last"] = True
    cfg.setdefault("optim", {})
    cfg["optim"]["epochs"] = 1
    cfg["optim"]["batch_size"] = 8
    if "objective" in cfg and "sigreg_slices" in cfg["objective"]:
        cfg["objective"]["sigreg_slices"] = 64
    dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return dst


def test_results_notebook_valid_json_ast_and_sections() -> None:
    nb_path = _REPO_ROOT / "notebooks" / "results_and_viz.ipynb"
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells", [])
    assert len(cells) >= 8

    all_text = "\n".join("".join(c.get("source", [])) for c in cells)
    for fig_name in (
        "fig1_collapse_diagnostics.png",
        "fig2_label_efficiency.png",
        "fig3_main_benchmark.png",
        "fig4_robustness.png",
        "fig5_dml_forest.png",
        "fig6_pca_overlays.png",
    ):
        assert fig_name in all_text, f"Notebook missing figure: {fig_name}"

    for key_ref in (
        "summary.json",
        "main_benchmark.csv",
        "label_efficiency.csv",
        "robustness.csv",
        "dml_benchmark.csv",
    ):
        assert key_ref in all_text, f"Notebook missing dynamic loader reference: {key_ref}"

    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        code = "".join(cell.get("source", []))
        if code.strip():
            ast.parse(code, filename=f"results_and_viz.ipynb#cell{idx}")


def test_export_demo_assets_dry_run_mock(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    splits_path = tmp_path / "splits" / "country_splits.json"
    build_shards(
        output_dir=shards_dir,
        splits_path=splits_path,
        img_size=96,
        dtype_str="float32",
        seed=42,
        mock=True,
        mock_n_clusters=100,
        mock_n_countries=10,
    )

    run_lejepa = tmp_path / "run_lejepa"
    run_mae = tmp_path / "run_mae"
    cfg_lejepa = _write_temp_cfg(
        "lejepa_dhs_t4.yaml", tmp_path / "lejepa.yaml", shards_dir, splits_path, run_lejepa
    )
    cfg_mae = _write_temp_cfg(
        "mae_dhs_t4.yaml", tmp_path / "mae.yaml", shards_dir, splits_path, run_mae
    )

    for cfg_p, out_p in ((cfg_lejepa, run_lejepa), (cfg_mae, run_mae)):
        p = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "scripts" / "train_ssl.py"),
                "--config",
                str(cfg_p),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--device",
                "cpu",
                "--output-dir",
                str(out_p),
                "--dry-run",
            ],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert p.returncode == 0, p.stderr

    abl_dir = tmp_path / "ablations"
    p_abl = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "run_ablations.py"),
            "--config",
            str(cfg_lejepa),
            "--shard-dir",
            str(shards_dir),
            "--output-dir",
            str(abl_dir),
            "--lejepa-ckpt",
            str(run_lejepa / "last.pt"),
            "--mae-ckpt",
            str(run_mae / "last.pt"),
            "--device",
            "cpu",
            "--batch-size",
            "16",
            "--dry-run",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_abl.returncode == 0, p_abl.stderr

    # Copy README.md into tmp_path to verify --update-readme only updates the marker block.
    readme_src = _REPO_ROOT / "README.md"
    readme_copy = tmp_path / "README.md"
    readme_orig = readme_src.read_text(encoding="utf-8")
    readme_copy.write_text(readme_orig, encoding="utf-8")

    assets_dir = tmp_path / "demo" / "assets"
    p_exp = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "export_demo_assets.py"),
            "--ablation-dir",
            str(abl_dir),
            "--config",
            str(cfg_lejepa),
            "--shard-dir",
            str(shards_dir),
            "--lejepa-ckpt",
            str(run_lejepa / "last.pt"),
            "--mae-ckpt",
            str(run_mae / "last.pt"),
            "--output-dir",
            str(assets_dir),
            "--severities",
            "0.0,0.5",
            "--dry-run",
            "--update-readme",
            str(readme_copy),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert p_exp.returncode == 0, f"STDOUT:\n{p_exp.stdout}\nSTDERR:\n{p_exp.stderr}"

    data_json = assets_dir / "data.json"
    assert data_json.is_file()
    data = json.loads(data_json.read_text(encoding="utf-8"))
    for key in (
        "meta",
        "collapse_finding",
        "main_benchmark",
        "label_efficiency",
        "robustness",
        "dml_benchmark",
        "tiles",
    ):
        assert key in data, f"Missing data.json key: {key}"

    assert len(data["tiles"]) > 0
    for tile in data["tiles"]:
        for img_key in ("rgb_png", "ntl_png", "pca_lejepa_png"):
            p = assets_dir / tile[img_key]
            assert p.is_file() and p.stat().st_size > 0, f"Missing/empty {p}"
        if tile.get("pca_mae_png"):
            pm = assets_dir / tile["pca_mae_png"]
            assert pm.is_file() and pm.stat().st_size > 0
        for frame_key in ("cloud_frames", "haze_frames"):
            frames = tile[frame_key]
            assert len(frames) >= 2
            for rel_png in frames.values():
                fp = assets_dir / rel_png
                assert fp.is_file() and fp.stat().st_size > 0, f"Missing frame {fp}"

    # Verify README marker block updated while surrounding text (e.g. Phase 3 table) is preserved.
    updated = readme_copy.read_text(encoding="utf-8")
    begin = "<!-- BEGIN:RESULTS_SUMMARY -->"
    end = "<!-- END:RESULTS_SUMMARY -->"
    assert begin in updated and end in updated
    before_orig = readme_orig.split(begin)[0]
    after_orig = readme_orig.split(end)[1]
    assert updated.split(begin)[0] == before_orig
    assert updated.split(end)[1] == after_orig
    assert "0.0114" in updated and "1.0093" in updated


def test_demo_index_html_clean_monochrome() -> None:
    html_path = _REPO_ROOT / "demo" / "index.html"
    assert html_path.is_file(), f"Missing {html_path}"
    html = html_path.read_text(encoding="utf-8")

    # Zero external http(s) script, stylesheet link, or @import references.
    ext_tags = re.findall(
        r"""<(?:script|link)[^>]+(?:src|href)\s*=\s*["']https?://[^"']+["']""",
        html,
        flags=re.IGNORECASE,
    )
    assert not ext_tags, f"Found external tags in demo/index.html: {ext_tags}"
    ext_imports = re.findall(r"""@import\s+(?:url\()?["']?https?://""", html, flags=re.IGNORECASE)
    assert not ext_imports, f"Found external @import in demo/index.html: {ext_imports}"

    # Zero Unicode emojis (BMP pictographs/misc symbols & supplementary emoji planes).
    emoji_pattern = re.compile(
        "[\U0001f300-\U0001faff\U0001f1e6-\U0001f1ff\u2600-\u26ff\u2700-\u27bf]"
    )
    found_emojis = emoji_pattern.findall(html)
    assert not found_emojis, f"Found emojis in demo/index.html: {found_emojis}"

    for section in ("Dark Village", "Cloud", "Survey Budget", "What the Model Sees"):
        assert section in html, f"demo/index.html missing section: {section}"
    assert "assets/data.json" in html

    # Syntax-check inline <script> via node --check when node is available.
    node_bin = shutil.which("node")
    if node_bin is not None:
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
        assert scripts, "Expected at least one inline <script> block in demo/index.html"
        combined_js = "\n".join(scripts)
        proc = subprocess.run(
            [node_bin, "--check"],
            input=combined_js,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"JS syntax error:\n{proc.stderr}"


def test_readme_phase5_content_and_slots() -> None:
    readme_path = _REPO_ROOT / "README.md"
    assert readme_path.is_file()
    text = readme_path.read_text(encoding="utf-8")

    for required in (
        "2,756,352",
        "0.0114",
        "0.9588",
        "24.37",
        "12.95",
        "1.0093",
        "-0.0286",
        "1.31",
        "<!-- BEGIN:RESULTS_SUMMARY -->",
        "<!-- END:RESULTS_SUMMARY -->",
    ):
        assert required in text, f"README.md missing required content: {required}"

    # Verify DHS GPS privacy-jitter caveat mentions 2 km / 5 / 10 km.
    low = text.lower()
    assert "jitter" in low
    assert "2 km" in low or "2km" in low
    assert "5 km" in low or "5km" in low
    assert "10 km" in low or "10km" in low
    assert "survey" in low and ("nightlight" in low or "blind spot" in low)
    if pytest.__version__:
        assert "split_hash" in text
