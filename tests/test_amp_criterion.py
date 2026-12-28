"""Regression tests for losses on already-quantized decoder outputs (issue #361)."""

import pytest
import torch

from src.misc.box_ops import elementwise_box_iou, elementwise_generalized_box_iou
from src.nn.criterion import DetCriterion
from src.nn.criterion.utils import prepare_loss_outputs
from src.zoo.dfine import DFINECriterion, HungarianMatcher
from src.zoo.dfine.box_ops import box_iou, generalized_box_iou


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    # Avoid launching a thread pool for each tiny per-head reduction.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=[torch.float16, torch.bfloat16])
def dtype(request):
    return request.param


def matcher(focal=True):
    return HungarianMatcher(dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=focal)


def criterion(weight_format=None):
    return DFINECriterion(
        matcher(),
        dict(loss_focal=1, loss_vfl=1, loss_bbox=5, loss_giou=2, loss_fgl=0.15, loss_ddf=1.5),
        ["focal", "vfl", "boxes", "local"],
        boxes_weight_format=weight_format,
    )


def det_criterion():
    return DetCriterion(
        ["boxes", "focal", "vfl"],
        dict(loss_bbox=5, loss_giou=2, loss_focal=1, loss_vfl=1),
        matcher=matcher(),
    )


def batch(dtype, *, promote=False, agnostic=False, empty=False):
    """Build independent prediction leaves, sharing refs and teachers like DFINETransformer."""
    rng = torch.Generator().manual_seed(361)
    boxes = torch.tensor([[0.26, 0.37, 0.21, 0.24], [0.74, 0.65, 0.23, 0.32]])
    labels = torch.tensor([7, 69])
    targets = [dict(boxes=boxes, labels=labels), dict(boxes=boxes[:0], labels=labels[:0])]
    if empty:
        targets[0] = targets[1].copy()
    leaves = []

    def cast(x):
        x = x.to(dtype)
        return x.float() if promote else x

    def prediction(x):
        value = cast(x.detach()).requires_grad_()
        leaves.append(value)
        return value

    def head(q, classes=80):
        logits = torch.randn(2, q, classes, generator=rng) - 4
        coords = torch.rand(2, q, 4, generator=rng) * 0.3 + 0.15
        if q:
            coords[0, :2] = boxes + torch.tensor([0.013, -0.021, 0.007, 0.017])
            logits[0, torch.arange(2), labels % classes] = 2.25
        return dict(pred_logits=prediction(logits), pred_boxes=prediction(coords))

    def decoder(q):
        final = head(q)
        ref = final["pred_boxes"].detach()
        teacher = torch.zeros(2, q, 4, 33)
        teacher[:, ::2, :, 16] = 6
        teacher = teacher.flatten(2)
        final.update(pred_corners=prediction(teacher), ref_points=ref)
        aux = []
        for scale in (0.05, 0.028):
            layer = head(q)
            corners = teacher + scale * torch.randn(teacher.shape, generator=rng)
            layer.update(
                pred_corners=prediction(corners),
                ref_points=ref,
                teacher_corners=final["pred_corners"],
                teacher_logits=final["pred_logits"],
            )
            aux.append(layer)
        return final, aux

    out, aux = decoder(12)
    dn_queries = 0 if empty else 8
    dn, dn_aux = decoder(dn_queries)
    dn.update(teacher_corners=dn["pred_corners"], teacher_logits=dn["pred_logits"])
    out.update(
        up=cast(torch.tensor([0.5])),
        reg_scale=cast(torch.tensor([4.0])),
        aux_outputs=aux,
        pre_outputs=head(12),
        enc_aux_outputs=[head(12, 1 if agnostic else 80)],
        enc_meta=dict(class_agnostic=agnostic),
        dn_outputs=dn_aux + [dn],
        dn_pre_outputs=head(dn_queries),
        dn_meta=dict(
            dn_num_group=0 if empty else 2,
            dn_positive_idx=None if empty else (torch.tensor([0, 1, 4, 5]), labels[:0]),
            dn_num_split=[dn_queries, 12],
        ),
    )
    return out, targets, leaves


def check_losses(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        assert value.dtype == torch.float32 and torch.isfinite(value).all(), key
        torch.testing.assert_close(value, expected[key], atol=1e-7, rtol=0, msg=key)


@pytest.mark.parametrize("agnostic,weight_format", [(False, None), (True, "iou"), (False, "giou")])
def test_all_heads_and_gradients(dtype, agnostic, weight_format):
    out, targets, leaves = batch(dtype, agnostic=agnostic)
    oracle, _, refs = batch(dtype, promote=True, agnostic=agnostic)
    layers = out["aux_outputs"] + out["dn_outputs"]
    original = [layer.copy() for layer in layers]
    labels = targets[0]["labels"].clone()
    with torch.autocast("cpu", enabled=False):
        actual = criterion(weight_format)(out, targets)
        expected = criterion(weight_format)(oracle, targets)

    local = ["_aux_0", "_aux_1", "_dn_0", "_dn_1", "_dn_2"]
    suffixes = ["", "_pre", "_enc_0", "_dn_pre", *local]
    keys = {"loss_" + k + s for k in ("focal", "vfl", "bbox", "giou") for s in suffixes}
    keys.update("loss_fgl" + s for s in ["", *local])
    keys.update("loss_ddf" + s for s in local)
    assert actual.keys() == keys
    assert actual["loss_ddf_dn_2"] == 0  # Teacher is the last DN layer.
    assert actual["loss_ddf_aux_0"] > 0
    check_losses(actual, expected)
    sum(actual.values()).backward()
    sum(expected.values()).backward()
    for leaf, ref in zip(leaves, refs):
        assert leaf.is_leaf and leaf.dtype == dtype
        assert leaf.grad is not None and leaf.grad.isfinite().all() and leaf.grad.count_nonzero()
        torch.testing.assert_close(leaf.grad, ref.grad.to(dtype), atol=0, rtol=0)
    for layer, before in zip(layers, original):
        assert layer.keys() == before.keys()
        assert all(layer[k] is v for k, v in before.items())
    assert torch.equal(labels, targets[0]["labels"])


def test_empty_batch_and_zero_dn_queries(dtype):
    out, targets, leaves = batch(dtype, empty=True)
    oracle, _, _ = batch(dtype, promote=True, empty=True)
    losses = criterion()(out, targets)
    check_losses(losses, criterion()(oracle, targets))
    assert all(v == 0 for k, v in losses.items() if "_dn_" in k or "bbox" in k or "fgl" in k)
    sum(losses.values()).backward()
    assert all(x.grad is None or x.grad.isfinite().all() for x in leaves)


def test_tuple_heads_preserve_shared_predictions(dtype):
    out, targets, _ = batch(dtype, agnostic=True)
    oracle, _, _ = batch(dtype, promote=True, agnostic=True)
    for key in ("aux_outputs", "enc_aux_outputs"):
        out[key] = tuple(out[key])
    prepared = prepare_loss_outputs(out)
    for key in ("aux_outputs", "enc_aux_outputs"):
        assert isinstance(prepared[key], tuple)
        for layer in prepared[key]:
            assert all(x.dtype == torch.float32 for x in layer.values())
    assert prepared["aux_outputs"][0]["teacher_logits"] is prepared["pred_logits"]
    assert prepared["dn_meta"] is out["dn_meta"]
    losses = criterion()(out, targets)
    check_losses(losses, criterion()(oracle, targets))
    sum(losses.values()).backward()
    for key in ("aux_outputs", "enc_aux_outputs"):
        logits = out[key][0]["pred_logits"]
        assert logits.dtype == dtype and logits.grad.isfinite().all()
        assert "up" not in out[key][0]


@pytest.mark.parametrize(
    "heads",
    [("aux_outputs",), ("aux_outputs", "pre_outputs"), ("aux_outputs", "enc_aux_outputs"), ()],
)
def test_partial_heads(dtype, heads):
    out, targets, _ = batch(dtype)
    oracle, _, _ = batch(dtype, promote=True)
    keys = ("pred_logits", "pred_boxes", "pred_corners", "ref_points", "up", "reg_scale", *heads)
    c = criterion()
    partial = {k: out[k] for k in keys}
    losses = c(partial, targets)
    check_losses(losses, criterion()({k: oracle[k] for k in keys}, targets))
    assert c.get_gradual_steps(partial) == ([0.5, 0.75, 1.0] if "aux_outputs" in heads else [1])
    assert ("loss_vfl_aux_0" in losses) == ("aux_outputs" in heads)
    assert ("loss_vfl_pre" in losses) == ("pre_outputs" in heads)
    assert ("loss_vfl_enc_0" in losses) == ("enc_aux_outputs" in heads)


def test_box_and_class_heads_without_local_scales(dtype):
    out, targets, _ = batch(dtype)
    # Wrappers can put the auxiliary tuple first and omit localization fields.
    head = dict(aux_outputs=(out["enc_aux_outputs"][0],), **out["pre_outputs"])
    losses = criterion()(head, targets)
    keys = {"loss_bbox", "loss_giou", "loss_vfl", "loss_focal"}
    assert losses.keys() == keys | {k + "_aux_0" for k in keys}
    assert all(v.dtype == torch.float32 and v.isfinite() for v in losses.values())


def test_loss_families_vs_unquantized_fp32(dtype):
    def sums(dt):
        out, targets, _ = batch(dt)
        losses = criterion()(out, targets)
        return {
            family: sum(v for k, v in losses.items() if k.startswith("loss_" + family))
            for family in ("ddf", "fgl", "vfl", "focal", "bbox", "giou")
        }

    # Unlike the exact oracle above, rounding model outputs here is unavoidable.
    torch.testing.assert_close(
        sums(dtype), sums(torch.float32), rtol=0.002 if dtype == torch.float16 else 0.015, atol=0
    )


@pytest.mark.parametrize("focal", [True, False])
def test_matcher(dtype, focal):
    out, targets, _ = batch(dtype)
    oracle, _, _ = batch(dtype, promote=True)
    match = matcher(focal)
    indices = match(out, targets)["indices"]
    torch.testing.assert_close(indices, match(oracle, targets)["indices"])
    assert indices[0][0].tolist() == [0, 1]
    assert indices[1][0].numel() == 0


@pytest.mark.parametrize("focal", [True, False])
def test_matcher_resolves_saturated_scores(dtype, focal):
    # Both probabilities round to 1 in half precision. Only the second query
    # should win when the classification costs are computed in float32.
    out = dict(
        pred_logits=torch.tensor([[[9.0, 0.0], [10.0, 0.0]]], dtype=dtype),
        pred_boxes=torch.full((1, 2, 4), 0.5, dtype=dtype),
    )
    targets = [dict(labels=torch.tensor([0]), boxes=torch.full((1, 4), 0.5, dtype=dtype))]
    assert matcher(focal)(out, targets)["indices"][0][0].tolist() == [1]


def test_standalone_losses(dtype):
    out, targets, _ = batch(dtype)
    oracle, _, _ = batch(dtype, promote=True)
    indices = matcher()(oracle, targets)["indices"]
    # Quantize both weights once. Recomputing the complement in fp32 changes the input.
    right = torch.tensor([0.1, 0.3, 0.7, 0.9], dtype=dtype)
    left = 1 - right
    weight = torch.tensor([0.6, 0.4, 0.2, 0.8], dtype=dtype)

    def compute(outputs):
        c = criterion("giou")
        head = dict(outputs["aux_outputs"][0], up=outputs["up"], reg_scale=outputs["reg_scale"])
        losses = c.loss_local(head, targets, indices, 2)
        losses.update(c.loss_labels_vfl(head, targets, indices, 2))
        losses.update(c.loss_labels_focal(head, targets, indices, 2))
        losses.update(c.loss_boxes(head, targets, indices, 2))
        losses.update(c.get_loss_meta_info("boxes", head, targets, indices))
        pred = head["pred_corners"][0, 0].reshape(4, 33)
        losses["weighted_vfl"] = c.loss_labels_vfl(
            head, targets, indices, 2, values=right[:2].to(pred)
        )["loss_vfl"]
        losses["weighted_giou"] = c.loss_boxes(
            head, targets, indices, 2, boxes_weight=left[:2].to(pred)
        )["loss_giou"]
        losses["unimodal"] = c.unimodal_distribution_focal_loss(
            pred,
            torch.tensor([0, 12, 16, 31]),
            right.to(pred),
            left.to(pred),
            weight=weight.to(pred),
            reduction="none",
        )
        return losses

    check_losses(compute(out), compute(oracle))


def test_local_detaches_teacher_and_accepts_scalar_scales(dtype):
    out, targets, _ = batch(dtype)
    head = dict(out["aux_outputs"][0], up=0.5, reg_scale=4.0)
    indices = matcher()(head, targets)["indices"]
    local = criterion().loss_local(head, targets, indices, 2)
    sum(local.values()).backward()
    assert head["pred_corners"].grad.isfinite().all()
    assert head["teacher_logits"].grad is None
    assert head["teacher_corners"].grad is None


def test_det_criterion(dtype):
    out, targets, _ = batch(dtype)
    oracle, _, _ = batch(dtype, promote=True)
    c = det_criterion()
    head, ref = out["pre_outputs"], oracle["pre_outputs"]
    check_losses(c(head, targets), c(ref, targets))
    indices = matcher()(ref, targets)["indices"]
    for loss in ("boxes", "giou", "vfl", "focal"):
        check_losses(
            c.get_loss(loss, head, targets, indices, 2), c.get_loss(loss, ref, targets, indices, 2)
        )


def test_det_criterion_all_empty_targets(dtype):
    out, targets, _ = batch(dtype, empty=True)
    head = out["pre_outputs"]
    ref = {k: v.detach().float().requires_grad_() for k, v in head.items()}
    c = det_criterion()
    losses, expected = c(head, targets), c(ref, targets)
    check_losses(losses, expected)
    assert losses["loss_bbox"] == losses["loss_giou"] == 0
    assert losses["loss_vfl"] > 0 and losses["loss_focal"] > 0
    sum(losses.values()).backward()
    sum(expected.values()).backward()
    for key, leaf in head.items():
        assert leaf.grad is not None and leaf.grad.isfinite().all()
        torch.testing.assert_close(leaf.grad, ref[key].grad.to(dtype), atol=0, rtol=0)
    assert head["pred_boxes"].grad.count_nonzero() == 0
    assert head["pred_logits"].grad.count_nonzero() > 0


@pytest.mark.parametrize("factory", [criterion, det_criterion])
def test_underflowed_point_box_backward(factory):
    boxes = torch.tensor([[[0.5, 0.5, 1e-8, 1e-8]]], dtype=torch.float16, requires_grad=True)
    assert boxes[..., 2:].count_nonzero() == 0
    logits = torch.zeros(1, 1, 80, dtype=torch.float16, requires_grad=True)
    targets = [dict(labels=torch.tensor([7]), boxes=torch.tensor([[0.5, 0.5, 0.0, 0.0]]))]
    losses = factory()(dict(pred_logits=logits, pred_boxes=boxes), targets)
    assert all(v.dtype == torch.float32 and v.isfinite() for v in losses.values())
    assert losses["loss_bbox"] == 0 and losses["loss_giou"] == 2  # GIoU = 0, weight = 2.
    sum(losses.values()).backward()
    for leaf in (boxes, logits):
        assert leaf.grad is not None and leaf.grad.isfinite().all()


@pytest.mark.parametrize(
    "iou_fn,giou_fn",
    [(box_iou, generalized_box_iou), (elementwise_box_iou, elementwise_generalized_box_iou)],
)
def test_zero_and_tiny_box_areas(iou_fn, giou_fn):
    # The second pair has a positive enclosing area smaller than a typical epsilon.
    s = 2.0**-14
    a = torch.tensor([[0, 0, 0, 0], [0, 0, 2 * s, 2 * s]], requires_grad=True)
    b = torch.tensor([[0, 0, 0, 0], [s, s, 3 * s, 3 * s]])
    iou, union = iou_fn(a, b)
    giou = giou_fn(a, b)
    if iou.ndim == 2:
        iou, union, giou = iou.diag(), union.diag(), giou.diag()
    torch.testing.assert_close(union, torch.tensor([0.0, 7 * s * s]), atol=0, rtol=0)
    torch.testing.assert_close(iou, torch.tensor([0.0, 1 / 7]), atol=0, rtol=0)
    torch.testing.assert_close(giou, torch.tensor([0.0, 1 / 7 - 2 / 9]), atol=1e-8, rtol=0)
    (iou + giou).sum().backward()
    assert a.grad.isfinite().all()
