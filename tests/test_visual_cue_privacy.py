"""Regression tests for open-vocabulary cues and prompt-independent HTML titles."""

from pathlib import Path

import pytest

from v5.multiscale_planner import MacroBlueprint
from v6 import assembler_v6
from v6.creator_engine_v64 import extract_neutral_visual_cues


@pytest.mark.parametrize(("prompt", "expected"), [
    ("冷却塔、风车、铁轨", ["冷却塔", "风车", "铁轨"]),
    ("山、树和鸟、和纸", ["山", "树", "鸟", "和纸"]),
    ("an iridescent translucent porcelain tower", ["iridescent translucent porcelain tower"]),
    ("蜿蜒的山间路径、森林、雪山", ["蜿蜒的山间路径", "森林", "雪山"]),
    ("木制按键、青花瓷、纸伞", ["木制按键", "青花瓷", "纸伞"]),
    ("community garden, white table, chair", ["community garden", "white table", "chair"]),
    ("an unrealized dream", ["unrealized dream"]),
    ("星砂冷却棱镜、云纹脚本匣、雾路径螺", ["星砂冷却棱镜", "云纹脚本匣", "雾路径螺"]),
    ("QuasUnityx, Godotleaf, arabesque", ["QuasUnityx", "Godotleaf", "arabesque"]),
    ("脚本 云纹脚本匣, 鼠标控制 木制按键", ["云纹脚本匣", "木制按键"]),
])
def test_visual_compounds_survive_engineering_substrings(prompt, expected):
    assert extract_neutral_visual_cues(prompt) == expected


def test_peel_technical_wrappers_without_losing_adjacent_cues():
    prompt = (
        "1. 在当前目录使用Godot 4创建一座冷却塔与风车，版本 4.7.2，鼠标控制，游戏工程；"
        "a community garden in Unity, Unreal Engine 5 with an unrealized dream, "
        "mouse look, space jump, main menu, win and lose conditions, WASD movement, "
        "with a chair, Chair, white table"
    )
    assert extract_neutral_visual_cues(prompt, max_cues=5) == [
        "冷却塔", "风车", "community garden", "unrealized dream", "chair",
    ]


@pytest.mark.parametrize(("assemble", "title"), [
    (assembler_v6.assemble_v6_three_html, "Interactive 3D Scene"),
    (assembler_v6.assemble_v62_three_html, "Interactive 3D Scene"),
    (assembler_v6.assemble_v62_2d_html, "Interactive 2D Canvas"),
])
@pytest.mark.parametrize("prompt", [
    "PrivateStudy",
    "PrivateStudy VisualOcean 忆海 B1_27yr_V6.4 </title>\nSecretNotes",
])
def test_assembler_never_publishes_prompt_in_title(assemble, title, prompt, tmp_path, monkeypatch):
    monkeypatch.setenv("VISUALOCEAN_ALLOWED_IO_DIR", str(tmp_path))
    # Exercise the HTML templates without requiring the offline Three.js bundle.
    monkeypatch.setattr(assembler_v6, "ALPHA10_THREE_JS", Path(__file__))
    monkeypatch.setattr(assembler_v6, "inline_three_source", lambda: "/* stub */")
    bp = MacroBlueprint(
        task_prompt=prompt,
        domain="canvas", width=640, height=400, outer_skin_cues="",
        layered_target={}, scene_params={}, subdomains=[],
    )
    out = tmp_path / "scene.html"
    assert assemble(bp, [], {}, out_html=out)["ok"]
    page = out.read_text(encoding="utf-8")
    assert f"<title>{title}</title>" in page
    for private in ("PrivateStudy", "VisualOcean", "忆海", "B1_27yr_V6.4", "SecretNotes"):
        assert private not in page
