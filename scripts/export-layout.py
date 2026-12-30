"""X2: export koharu-layout RF-DETR Seg 2XL (rfdetr 1.7.0) to split ONNX
(main + mask head), replicating koharu-ml's torch-free forward semantics.

usage:
  export.py main  <weights.safetensors> <native_res> <in_res> <out.onnx> [--dynamic]
  export.py head  <weights.safetensors> <native_res> <in_res> <out.onnx>
                  [--target N] [--no-resize] [--dynamic-spatial] [--dynamic-q]
  export.py fp16  <in.onnx> <out.onnx>
  export.py probe <weights.safetensors> <native_res> <in_res>
"""
import sys, os, warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

# rfdetr >= 1.14 registers a deterministic keypoint-schema buffer (derived from num_keypoints_per_class, not
# learned); the koharu-highres safetensors predate it. Every other key must match exactly.
SCHEMA_BUFFERS = {"_kp_active_mask"}


def load_lw(weights: str, native_res: int):
    from rfdetr import RFDETRSeg2XLarge
    from safetensors.torch import load_file
    m = RFDETRSeg2XLarge(pretrain_weights=None, resolution=native_res, num_select=160, num_classes=4, device="cpu")
    lw = m.model.model
    sd = load_file(weights, device="cpu")
    r = lw.load_state_dict(sd, strict=False)
    missing = set(r.missing_keys) - SCHEMA_BUFFERS
    assert not missing and not r.unexpected_keys, (sorted(missing), r.unexpected_keys)
    lw.eval()
    lw.export()
    return lw


class MainWrap(nn.Module):
    def __init__(self, lw):
        super().__init__()
        self.lw = lw

    def forward(self, pixel_values):
        lw = self.lw
        # rfdetr 1.12 export API (requirements-export.txt): Joiner.forward_export -> (feats, masks, poss, cross_attn);
        # Transformer -> (hs, ref, hs_enc, ref_enc, ..., cls_ts).
        srcs, _, poss, cross = lw.backbone(pixel_values)
        hs, ref = lw.transformer(
            srcs, None, poss,
            lw.refpoint_embed.weight[: lw.num_queries],
            lw.query_feat.weight[: lw.num_queries],
            cross_attn_srcs=cross,
        )[:2]
        delta = lw.bbox_embed(hs)
        cxcy = delta[..., :2] * ref[..., 2:] + ref[..., :2]
        wh = delta[..., 2:].exp() * ref[..., 2:]
        boxes = torch.cat([cxcy, wh], dim=-1)
        logits = lw.class_embed(hs)
        spatial = srcs[0]
        return logits, boxes, spatial, hs


class HeadWrap(nn.Module):
    """koharu-ml semantics: all 6 spatial blocks in sequence, then one query projection."""

    def __init__(self, head, in_res: int, target: int | None, resize: bool, dynamic_spatial: bool):
        super().__init__()
        self.head = head
        self.in_res = in_res
        self.target = target if target is not None else in_res // 4
        self.resize = resize
        self.dynamic_spatial = dynamic_spatial

    def forward(self, spatial_features, query_features):
        h = self.head
        x = spatial_features
        if self.resize:
            if self.dynamic_spatial:
                x = F.interpolate(x, scale_factor=3.0, mode="bilinear", align_corners=False)
            else:
                x = F.interpolate(x, size=(self.target, self.target), mode="bilinear", align_corners=False)
        for block in h.blocks:
            x = block(x)
        sfp = h.spatial_features_proj(x)
        qf = h.query_features_proj(h.query_features_block(query_features))
        return torch.einsum("bchw,bnc->bnhw", sfp, qf) + h.bias


def export_main(lw, in_res, out, dynamic=False, opset=17, dynamo=False):
    w = MainWrap(lw).eval()
    dummy = torch.zeros(1, 3, in_res, in_res)
    if dynamo:
        with torch.no_grad():
            torch.onnx.export(
                w, (dummy,), out,
                input_names=["pixel_values"],
                output_names=["pred_logits", "pred_boxes", "spatial_features", "query_features"],
                opset_version=23, dynamo=True, optimize=True, external_data=False,
            )
        print("exported main (dynamo)", out, os.path.getsize(out) / 1e6, "MB")
        return
    kw = {}
    if dynamic:
        kw["dynamic_axes"] = {
            "pixel_values": {2: "height", 3: "width"},
            "pred_logits": {0: "batch"},
            "pred_boxes": {0: "batch"},
            "spatial_features": {0: "batch", 2: "sh", 3: "sw"},
            "query_features": {0: "batch"},
        }
    with torch.no_grad():
        if "dynamo" in __import__("inspect").signature(torch.onnx.export).parameters:
            kw["dynamo"] = False
        torch.onnx.export(
            w, (dummy,), out,
            input_names=["pixel_values"],
            output_names=["pred_logits", "pred_boxes", "spatial_features", "query_features"],
            opset_version=opset, do_constant_folding=True, export_params=True,
            keep_initializers_as_inputs=False, **kw,
        )
    print("exported main", out, os.path.getsize(out) / 1e6, "MB")


def export_head(lw, in_res, out, target=None, resize=True, dynamic_spatial=False, dynamic_q=True, opset=17):
    w = HeadWrap(lw.segmentation_head, in_res, target, resize, dynamic_spatial).eval()
    side = in_res // 12
    k = 4
    dummy_s = torch.zeros(1, 256, side, side)
    dummy_q = torch.zeros(1, k, 256)
    kw = {}
    if dynamic_q or dynamic_spatial:
        da = {}
        if dynamic_q:
            da["query_features"] = {1: "queries"}
            da["mask_logits"] = {1: "queries"}
        if dynamic_spatial:
            da["spatial_features"] = {2: "sh", 3: "sw"}
            da["mask_logits"] = {2: "mh", 3: "mw"}
        kw["dynamic_axes"] = da
    with torch.no_grad():
        if "dynamo" in __import__("inspect").signature(torch.onnx.export).parameters:
            kw["dynamo"] = False
        torch.onnx.export(
            w, (dummy_s, dummy_q), out,
            input_names=["spatial_features", "query_features"],
            output_names=["mask_logits"],
            opset_version=opset, do_constant_folding=True, export_params=True,
            keep_initializers_as_inputs=False, **kw,
        )
    print("exported head", out, os.path.getsize(out) / 1e6, "MB")


def export_fp16(src, dst):
    import onnx
    from onnxconverter_common import float16
    m = onnx.load(src)
    m16 = float16.convert_float_to_float16(
        m, keep_io_types=True, disable_shape_infer=True,
        op_block_list=["Resize", "Shape", "Slice", "Concat", "Gather", "Unsqueeze", "Squeeze", "Cast"],
    )
    onnx.save(m16, dst)
    print("fp16", dst, os.path.getsize(dst) / 1e6, "MB")


def main():
    a = sys.argv[1:]
    cmd = a[0]
    if cmd == "main":
        weights, native, in_res, out = a[1], int(a[2]), int(a[3]), a[4]
        lw = load_lw(weights, native)
        export_main(lw, in_res, out, dynamic="--dynamic" in a, dynamo="--dynamo" in a)
    elif cmd == "head":
        weights, native, in_res, out = a[1], int(a[2]), int(a[3]), a[4]
        target = None
        if "--target" in a:
            target = int(a[a.index("--target") + 1])
        lw = load_lw(weights, native)
        export_head(lw, in_res, out, target=target,
                    resize="--no-resize" not in a,
                    dynamic_spatial="--dynamic-spatial" in a,
                    dynamic_q="--static-q" not in a)
    elif cmd == "fp16":
        export_fp16(a[1], a[2])
    elif cmd == "probe":
        weights, native, in_res = a[1], int(a[2]), int(a[3])
        lw = load_lw(weights, native)
        w = MainWrap(lw).eval()
        with torch.no_grad():
            out = w(torch.zeros(1, 3, in_res, in_res))
        print([tuple(o.shape) for o in out])
    else:
        raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    main()
