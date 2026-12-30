import numpy as np

from greengrader.data import assign_splits, load_metadata
from greengrader.grade import indicative_screen
from greengrader.language import TfidfIndex, fact_recall, knowledge_chunks, token_f1
from greengrader.metrics import average_precision, box_iou, classification_report, mask_iou, mean_average_precision
from greengrader.paths import repo_root
from greengrader.stats import cluster_bootstrap_interval, summarize_labels, wilson_interval
from greengrader.synth import isolated_bean, render_scene
from greengrader.vision import rule_scores, segment_beans


def test_wilson_known_bounds():
    interval = wilson_interval(0, 10)
    assert interval["p"] == 0
    assert interval["low"] == 0
    assert 0.2 < interval["high"] < 0.35
    assert wilson_interval(1, 0)["p"] is None


def test_one_photo_cluster_is_not_identifiable():
    labels = ["normal", "black", "normal"]
    found = cluster_bootstrap_interval(labels, ["photo"] * 3, "black")
    assert found["status"] == "not_identifiable"
    summary = summarize_labels(labels)
    assert summary["per_class"]["black"]["wilson"]["p"] == 1 / 3
    assert summary["per_class"]["black"]["cluster_bootstrap"]["low"] is None


def test_two_clusters_move():
    labels = ["black"] * 5 + ["normal"] * 5
    clusters = ["a"] * 5 + ["b"] * 5
    found = cluster_bootstrap_interval(labels, clusters, "black", n_boot=200, seed=1)
    assert found["status"] == "ok"
    assert 0 <= found["low"] <= found["p"] <= found["high"] <= 1


def test_iou_and_ap():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert box_iou((0, 0, 2, 2), (10, 10, 2, 2)) == 0
    left = np.zeros((4, 4), np.uint8)
    right = np.zeros((4, 4), np.uint8)
    left[:2, :2] = 1
    right[:2, :2] = 1
    assert mask_iou(left, right) == 1
    ap = average_precision(np.array([0.5, 1.0]), np.array([1.0, 0.5]))
    assert 0.5 <= ap <= 1
    score = mean_average_precision(
        {"normal": [{"image_id": "a", "box": (0, 0, 10, 10), "score": 0.9}]},
        {"normal": [{"image_id": "a", "box": (0, 0, 10, 10)}]},
    )
    assert score["map"] == 1


def test_washed_and_unwashed_points():
    counts = {"normal": 10, "broken": 0, "black": 0, "insect": 0}
    areas = {"normal": 100.0, "broken": 0.0, "black": 0.0, "insect": 0.0}
    held = indicative_screen(counts, areas, treat_as_graded_sample=False)
    assert held["partial_defect_points"] is None
    washed = indicative_screen(counts, areas, process="washed", treat_as_graded_sample=True)
    assert washed["partial_defect_points"]["primary_defect_points"] == 10
    assert washed["is_official_ecx_grade"] is False
    unwashed = indicative_screen(
        {"normal": 0, "broken": 0, "black": 5, "insect": 0},
        {"normal": 1, "broken": 0, "black": 1, "insect": 0},
        process="unwashed",
        treat_as_graded_sample=True,
    )
    assert unwashed["partial_defect_points"]["primary_defect_points"] == 12


def test_group_split_keeps_faces_together(tmp_path):
    # Build a tiny metadata table so this test does not depend on the optional
    # gitignored UNICAMP download. Two rows per group represent two bean faces.
    metadata = tmp_path / "grains_metadata.tab"
    lines = ["seq\timage\tid\tgroup\tlabel\n"]
    for label in (1, 2, 3, 8, 9):
        for group in range(label * 100, label * 100 + 20):
            for face in (1, 2):
                image = f"grain-label={label}-sample={group}-face={face}-overflow=no.jpg"
                lines.append(f"{len(lines)}\t{image}\t{len(lines)}\t{group}\t{label}\n")
    metadata.write_text("".join(lines))
    rows = load_metadata(metadata)
    split_of = assign_splits(rows)
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], set()).add(split_of[row["group"]])
    assert all(len(names) == 1 for names in groups.values())
    assert {"train", "val", "test"} <= set(split_of.values())


def test_synthetic_scene_segments_and_is_labeled():
    scene = render_scene(3, n_beans=6)
    assert scene["synthetic"] is True
    found = segment_beans(scene["image"])
    assert len(found) >= 4
    single = isolated_bean(11, "black")
    beans = segment_beans(single["image"])
    assert beans
    scores = rule_scores(beans[0]["features"])
    assert max(scores, key=scores.get) == "black"


def test_retrieval_hits_the_moisture_note():
    index = TfidfIndex(knowledge_chunks())
    hits = index.query("moisture screen size official grade", k=2)
    blob = " ".join(item["text"].lower() for item in hits)
    assert "moisture" in blob
    assert fact_recall("This is not an official grade. Moisture was not measured.", ["not an official", "moisture"]) == 1
    assert token_f1("black beans", "black beans") == 1


def test_confusion_accuracy():
    report = classification_report(["normal", "black"], ["normal", "normal"], ("normal", "broken", "black", "insect"))
    assert report["accuracy"] == 0.5
    assert report["per_class"]["black"]["recall"] == 0


def test_notebooks_are_valid_standalone_json():
    import json

    for name in ("train_unicamp_vision.ipynb", "qlora_qwen.ipynb"):
        path = repo_root() / "notebooks" / name
        nb = json.loads(path.read_text())
        assert nb["nbformat"] == 4
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                compile(src, f"{name}:cell-{idx}", "exec")
                assert "from greengrader." not in src

