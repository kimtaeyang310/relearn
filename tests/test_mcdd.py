from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from relearn.data.transforms import Geometry
from relearn.models.mcdd import GridAttention, MCDD, diagonal_scan, hilbert_order


@pytest.mark.parametrize("side", [4, 8, 16, 28, 56, 112])
def test_hilbert_permutation_and_reverse(side):
    order = torch.tensor(hilbert_order(side, side))
    data = torch.arange(side * side)
    torch.testing.assert_close(data[order][order.argsort()], data)
    torch.testing.assert_close(data[order.flip(0)][order.flip(0).argsort()], data)
    if side & (side - 1) == 0:
        row, col = order // side, order % side
        assert ((row.diff().abs() + col.diff().abs()) == 1).all()


def test_selective_scan_matches_recurrence_and_gradient():
    generator = torch.Generator().manual_seed(42)
    gate = (torch.rand(1, 3, 77, generator=generator) * 0.49 + 0.5).requires_grad_()
    update = torch.randn(1, 3, 77, generator=generator).requires_grad_()
    reference = []
    state = torch.zeros_like(update[..., 0])
    for decay, value in zip(gate.unbind(-1), update.unbind(-1)):
        state = decay * state + value
        reference.append(state)
    expected = torch.stack(reference, -1)
    actual = diagonal_scan(gate, update)
    torch.testing.assert_close(actual, expected)
    reference_grads = torch.autograd.grad(expected.square().sum(), (gate, update))
    actual_grads = torch.autograd.grad(actual.square().sum(), (gate, update))
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual_grad, reference_grad, atol=2e-5, rtol=2e-5)


def test_local_graph_no_wrap_around():
    graph = GridAttention(1)
    with torch.no_grad():
        graph.query.weight.zero_()
        graph.query.bias.zero_()
        for layer in (graph.value, graph.output):
            layer.weight.fill_(1)
            layer.bias.zero_()
    image = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
    result = graph(image)
    torch.testing.assert_close(result[0, 0, 0, 0], image[0, 0, :2, :2].mean())
    torch.testing.assert_close(result[0, 0, 1, 1], image[0, 0, :3, :3].mean())


def test_small_cpu_model_update_and_deterministic_evaluation():
    torch.manual_seed(42)
    model = MCDD(width=8)
    image = torch.randn(1, 3, 64, 64)
    optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    output = model(image)
    assert [x.shape for x in output[0]] == [x.shape for x in output[1]]
    losses = model.training_loss(output)
    assert all(torch.isfinite(loss) for loss in losses.values())
    before = model.chab.projections[0].weight.detach().clone()
    losses["loss"].backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert not model.encoder.training
    optimizer.step()
    assert not torch.equal(model.chab.projections[0].weight, before)

    model.eval()
    with torch.no_grad():
        score = model.score_maps(model(image), (64, 64))
        torch.testing.assert_close(score, model.score_maps(model(image), (64, 64)))
        assert score.shape == (1, 64, 64) and torch.isfinite(score).all()


def load_runner():
    path = Path(__file__).resolve().parents[1] / "project/scripts/train_mcdd.py"
    spec = spec_from_file_location("train_mcdd", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_padding_is_excluded_and_product_uses_max():
    module = load_runner()
    canvas = np.full((8, 8), 10, dtype=np.float32)
    canvas[2:6, :] = 0.25
    geometry = Geometry(12, 6, 0, 0, 12, 6, 8 / 12, 4 / 6, 0, 2, 8)
    sample, score = module.restore_inputs(canvas, SimpleNamespace(image_id="a", split="val"), geometry)
    assert score == 0.25 and sample["split"] == "validation"
    assert sample["metadata"]["padding_lrtb"] == (0, 0, 2, 2)
    assert module.product_arrays({"x": {f"C{i}": (1, i / 5) for i in range(1, 6)}}) == ([1], [1.0])


def test_synthetic_validation_uses_mv_metrics_and_cleans_up(monkeypatch, tmp_path):
    from PIL import Image

    mv_root = Path(__file__).resolve().parents[2] / "MV"
    if not (mv_root / "mv_analysis/experiments").is_dir():
        pytest.skip("MV experiment tools are unavailable")
    monkeypatch.syspath_prepend(str(mv_root))
    from mv_analysis.experiments import training_storage

    monkeypatch.setattr(training_storage, "require_training_space", lambda *_: None)
    runner = load_runner()

    class Scores(torch.nn.Module):
        def forward(self, image):
            return image

        def score_maps(self, image, size):
            return image[:, 0]

    class Batches(list):
        dataset = SimpleNamespace(split="val")

    geometry = Geometry(12, 6, 0, 0, 12, 6, 8 / 12, 4 / 6, 0, 2, 8)
    mask = np.zeros((6, 12), dtype=np.uint8)
    mask[2:4, 3:8] = 255
    mask_path = tmp_path / "mask.png"
    Image.fromarray(mask).save(mask_path)
    batches = Batches()
    for label in (0, 1):
        for view in range(1, 6):
            image = torch.full((1, 1, 8, 8), 99.0)
            image[:, :, 2:6] = 0.1 + label * 0.4 + view * 0.01
            record = SimpleNamespace(
                image_id=f"i{label}{view}", product_key=("item", str(label)), item="item", view=f"C{view}",
                image_label=label, product_label=label, mask_path=mask_path if label else None, split="val",
            )
            batches.append(dict(image=image, records=[record], geometry=[geometry]))
    metrics, thresholds = runner.evaluate(Scores(), batches, "cpu", tmp_path, {})
    assert metrics["pixel_images"] == 10
    assert metrics["product"]["auroc"] == metrics["image"]["auroc"] == 1
    assert 0 < thresholds["product_threshold"] < 1
    assert thresholds["threshold_policy"]["source_split"] == "validation"
    assert list(tmp_path.iterdir()) == [mask_path]


def test_evaluation_samples_preserve_team_adapter_contracts(tmp_path):
    from PIL import Image

    from relearn.adapters.registry import build_dataset
    from relearn.data.manifest import Manifest, Record

    path = tmp_path / "image.png"
    Image.new("RGB", (32, 16)).save(path)
    record = Record(2, path, "item0", "product", "C1", "val", 0, 0,
                    annotations=({"class_id": 37, "bbox": [3, 4, 17, 12]},), image_id="fixture")
    manifest = Manifest([record], {
        "class_map": str(Path(__file__).resolve().parents[1] / "project/configs/class_map_47.json"),
        "require_five_views": False,
    })
    mcdd = build_dataset("mcdd", manifest, "val")
    image, source, geometry = mcdd.evaluation_sample(0)
    assert set(mcdd[0]) == {"image", "mask", "mask_valid", "label", "path"}
    torch.testing.assert_close(image, mcdd[0]["image"])
    assert source is record and geometry.pad_y == 112

    # RT-DETR uses the canonical class map's item for its normal target.
    from dataclasses import replace
    from relearn.data.labels import ClassMap

    classes = ClassMap(manifest.config["class_map"])
    item = classes.classes[37]["item"]
    detection = build_dataset("rtdetrv2_s", Manifest([replace(record, item=item)], manifest.config), "val")
    old_image, old_target = detection[0]
    new_image, new_target, geometry, _ = detection.evaluation_sample(0)
    torch.testing.assert_close(old_image, new_image)
    torch.testing.assert_close(old_target, new_target)
    assert geometry.pad_y == 112
