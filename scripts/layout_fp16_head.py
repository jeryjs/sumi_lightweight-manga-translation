"""Manual fp16 conversion of the exported mask head, replicating the shipped
perennialtech fp16 head pattern: Cast fp32 inputs -> fp16, all fp32 weights and
float constants -> fp16, Cast final output -> fp32.
usage: fp16_head.py in_fp32.onnx out_fp16.onnx
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def convert(src, dst):
    m = onnx.load(src)
    g = m.graph
    # 1. float initializers -> fp16
    n_init = 0
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float16)
            new = numpy_helper.from_array(arr, name=init.name)
            init.CopyFrom(new)
            n_init += 1
    # 2. float Constant node tensors -> fp16
    n_const = 0
    for node in g.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(arr))
                    n_const += 1
    # 3. Cast graph inputs to fp16
    in_names = [i.name for i in g.input]
    new_nodes = []
    for name in in_names:
        new_nodes.append(helper.make_node("Cast", [name], [name + "_f16"], name="cast_" + name + "_in_f16", to=TensorProto.FLOAT16))
    rename = {name: name + "_f16" for name in in_names}
    # 4. rename consumers of graph inputs
    for node in g.node:
        for i, inp in enumerate(node.input):
            if inp in rename:
                node.input[i] = rename[inp]
    # 5. rename graph output producer and append Cast back to fp32
    out_names = [o.name for o in g.output]
    for node in g.node:
        for i, out in enumerate(node.output):
            if out in out_names:
                node.output[i] = out + "_f16"
    for name in out_names:
        new_nodes.append(helper.make_node("Cast", [name + "_f16"], [name], name="cast_" + name + "_out_f32", to=TensorProto.FLOAT))
    old_nodes = list(g.node)
    in_casts = new_nodes[:len(in_names)]
    out_casts = new_nodes[len(in_names):]
    del g.node[:]
    g.node.extend(in_casts + old_nodes + out_casts)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"fp16 head: {n_init} inits, {n_const} consts -> {dst}")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
