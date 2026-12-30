"""Rewrite ONNX opset-23 std Attention nodes into the shipped-model pattern:
  [B,H,S,D] -> Transpose -> Reshape [B,S,H*D] -> Cast fp16
  -> com.microsoft.MultiHeadAttention(num_heads=H) -> Cast fp32 -> Reshape -> Transpose
usage: rewrite_attention.py in.onnx out.onnx [--fp32-mha]
"""
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def rewrite(src, dst, fp16_mha=True):
    m = onnx.load(src)
    # shape inference for input shapes of Attention nodes
    mi = onnx.shape_inference.infer_shapes(m, strict_mode=False, data_prop=False)
    vi = {}
    for v in list(mi.graph.value_info) + list(mi.graph.input) + list(mi.graph.output):
        if v.type.HasField("tensor_type") and v.type.tensor_type.HasField("shape"):
            dims = [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
            vi[v.name] = dims
    nodes = list(m.graph.node)
    out_nodes = []
    n_rewritten = 0
    for node in nodes:
        if node.op_type != "Attention" or node.domain not in ("", "ai.onnx"):
            out_nodes.append(node)
            continue
        q, k, v = node.input[0], node.input[1], node.input[2]
        out = node.output[0]
        shp = vi.get(q)
        if shp is None or any(d is None for d in shp) or len(shp) != 4:
            raise SystemExit(f"cannot determine shape for {node.name}: {shp}")
        B, H, S, D = shp
        HD = H * D
        pre = f"x2mha{n_rewritten}"
        # Transpose [B,H,S,D] -> [B,S,H,D]
        out_nodes.append(helper.make_node("Transpose", [q], [pre + "_qt"], name=pre + "_qt", perm=[0, 2, 1, 3]))
        out_nodes.append(helper.make_node("Transpose", [k], [pre + "_kt"], name=pre + "_kt", perm=[0, 2, 1, 3]))
        out_nodes.append(helper.make_node("Transpose", [v], [pre + "_vt"], name=pre + "_vt", perm=[0, 2, 1, 3]))
        # Reshape to [B,S,H*D]
        for s, nm in (("q", pre + "_qt"), ("k", pre + "_kt"), ("v", pre + "_vt")):
            out_nodes.append(helper.make_node("Constant", [], [pre + "_" + s + "_shape"], name=pre + "_" + s + "_shape_n",
                                              value=numpy_helper.from_array(np.array([B, S, HD], dtype=np.int64))))
            out_nodes.append(helper.make_node("Reshape", [nm, pre + "_" + s + "_shape"], [pre + "_" + s + "_r"], name=pre + "_" + s + "_r_n"))
        if fp16_mha:
            for s in ("q", "k", "v"):
                out_nodes.append(helper.make_node("Cast", [pre + "_" + s + "_r"], [pre + "_" + s + "_h"], name=pre + "_" + s + "_cast", to=TensorProto.FLOAT16))
            mha_inputs = [pre + "_q_h", pre + "_k_h", pre + "_v_h"]
        else:
            mha_inputs = [pre + "_q_r", pre + "_k_r", pre + "_v_r"]
        out_nodes.append(helper.make_node("MultiHeadAttention", mha_inputs, [pre + "_mha_out"],
                                          name=pre + "_mha", domain="com.microsoft", num_heads=H))
        if fp16_mha:
            out_nodes.append(helper.make_node("Cast", [pre + "_mha_out"], [pre + "_mha_f32"], name=pre + "_mha_cast", to=TensorProto.FLOAT))
            mha_out = pre + "_mha_f32"
        else:
            mha_out = pre + "_mha_out"
        out_nodes.append(helper.make_node("Constant", [], [pre + "_o_shape"], name=pre + "_o_shape_n",
                                          value=numpy_helper.from_array(np.array([B, S, H, D], dtype=np.int64))))
        out_nodes.append(helper.make_node("Reshape", [mha_out, pre + "_o_shape"], [pre + "_o_r"], name=pre + "_o_r_n"))
        out_nodes.append(helper.make_node("Transpose", [pre + "_o_r"], [out], name=pre + "_o_t", perm=[0, 2, 1, 3]))
        n_rewritten += 1
    # torch.export stamps every node with a stack trace holding absolute local paths (venv, script); they make the
    # bytes depend on the machine and leak paths into the shipped file. Inference ignores them.
    for node in out_nodes:
        del node.metadata_props[:]
    del m.graph.node[:]
    m.graph.node.extend(out_nodes)
    # ensure com.microsoft opset import
    has = any(o.domain == "com.microsoft" for o in m.opset_import)
    if not has:
        m.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"rewrote {n_rewritten} attention nodes -> {dst}")


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    fp16 = "--fp32-mha" not in sys.argv
    rewrite(src, dst, fp16)
