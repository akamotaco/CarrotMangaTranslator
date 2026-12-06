"""Run the pinned 1920px KoharuLayout ONNX graph on PyTorch ROCm GPU.

Executes the exact pinned FP32 ONNX weights without external ONNX/conversion
packages and applies the same sparse qualifying-query mask projection
(max class logit > -1.13) used by the CUDA worker.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

SOURCE_SHA = "b2f8807dfd00adc82233f4456e79a32fdc32d658ddb2a7a0182c523c638e52ea"
SPARSE_LOGIT_THRESHOLD = -1.13
QUERY_COUNT = 300
MASK_SIZE = 480


def _read_varint(buf, pos):
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _iter_fields(buf):
    pos = 0
    length = len(buf)
    while pos < length:
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
            yield field, wire, val
        elif wire == 1:
            yield field, wire, buf[pos : pos + 8]
            pos += 8
        elif wire == 2:
            ln, pos = _read_varint(buf, pos)
            yield field, wire, buf[pos : pos + ln]
            pos += ln
        elif wire == 5:
            yield field, wire, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported ONNX protobuf wire type: {wire}")


def _to_signed64(val):
    return val if val < (1 << 63) else val - (1 << 64)


def _parse_tensor(buf, np, onnx_to_np):
    dims = []
    dtype = 0
    name = ""
    raw = None
    float_data = []
    int32_data = []
    int64_data = []
    double_data = []
    for f, w, v in _iter_fields(buf):
        if f == 1:
            if w == 0:
                dims.append(_to_signed64(v))
            elif w == 2:
                p = 0
                while p < len(v):
                    dv, p = _read_varint(v, p)
                    dims.append(_to_signed64(dv))
        elif f == 2:
            dtype = v
        elif f == 4:
            if w == 5:
                float_data.append(struct.unpack("<f", v)[0])
            elif w == 2:
                float_data.extend(np.frombuffer(v, dtype="<f4").tolist())
        elif f == 5:
            if w == 0:
                int32_data.append(_to_signed64(v))
            elif w == 2:
                p = 0
                while p < len(v):
                    iv, p = _read_varint(v, p)
                    int32_data.append(_to_signed64(iv))
        elif f == 7:
            if w == 0:
                int64_data.append(_to_signed64(v))
            elif w == 2:
                p = 0
                while p < len(v):
                    iv, p = _read_varint(v, p)
                    int64_data.append(_to_signed64(iv))
        elif f == 8:
            name = v.decode("utf-8")
        elif f == 9:
            raw = v
        elif f == 10:
            if w == 1:
                double_data.append(struct.unpack("<d", v)[0])
            elif w == 2:
                double_data.extend(np.frombuffer(v, dtype="<f8").tolist())
    np_dt = onnx_to_np[dtype]
    if raw is not None:
        arr = np.frombuffer(raw, dtype=np_dt).copy()
    elif float_data:
        arr = np.array(float_data, dtype=np_dt)
    elif int64_data:
        arr = np.array(int64_data, dtype=np_dt)
    elif int32_data:
        arr = np.array(int32_data, dtype=np_dt)
    elif double_data:
        arr = np.array(double_data, dtype=np_dt)
    else:
        arr = np.empty(dims, dtype=np_dt)
    return name, arr.reshape(dims)


def _parse_attr(buf, np, onnx_to_np):
    name = ""
    atype = 0
    f_val = None
    i_val = None
    s_val = None
    t_val = None
    ints = []
    for af, aw, av in _iter_fields(buf):
        if af == 1:
            name = av.decode("utf-8")
        elif af == 2:
            f_val = struct.unpack("<f", av)[0]
        elif af == 3:
            i_val = _to_signed64(av)
        elif af == 4:
            s_val = av.decode("utf-8", errors="replace")
        elif af == 5:
            _, t_val = _parse_tensor(av, np, onnx_to_np)
        elif af == 8:
            if aw == 0:
                ints.append(_to_signed64(av))
            elif aw == 2:
                p = 0
                while p < len(av):
                    iv, p = _read_varint(av, p)
                    ints.append(_to_signed64(iv))
        elif af == 20:
            atype = av
    if atype == 1 or f_val is not None:
        return name, f_val
    if atype == 2 or i_val is not None:
        return name, i_val
    if atype == 3 or s_val is not None:
        return name, s_val
    if atype == 4 or t_val is not None:
        return name, t_val
    if atype == 7 or ints:
        return name, ints
    return name, None


def _load_onnx_graph(model_path: Path, np, onnx_to_np):
    data = model_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError("Unrecognized KoharuLayout model revision")
    graph = next(v for f, w, v in _iter_fields(data) if f == 7)
    initializers = {}
    nodes = []
    inputs = []
    outputs = []
    for f, w, v in _iter_fields(graph):
        if f == 1:
            op = ""
            ins = []
            outs = []
            attrs = {}
            for nf, nw, nv in _iter_fields(v):
                if nf == 1:
                    ins.append(nv.decode("utf-8"))
                elif nf == 2:
                    outs.append(nv.decode("utf-8"))
                elif nf == 4:
                    op = nv.decode("utf-8")
                elif nf == 5:
                    k, val = _parse_attr(nv, np, onnx_to_np)
                    attrs[k] = val
            nodes.append((op, ins, outs, attrs))
        elif f == 5:
            name, arr = _parse_tensor(v, np, onnx_to_np)
            initializers[name] = arr
        elif f == 11:
            for tf, tw, tv in _iter_fields(v):
                if tf == 1:
                    inputs.append(tv.decode("utf-8"))
        elif f == 12:
            for tf, tw, tv in _iter_fields(v):
                if tf == 1:
                    outputs.append(tv.decode("utf-8"))
    return inputs, outputs, initializers, nodes


class KoharuRocmSession:
    def __init__(self, model_path: Path, torch_mod, np_mod):
        self.torch = torch_mod
        self.F = torch_mod.nn.functional
        self.np = np_mod
        self.device = torch_mod.device("cuda:0")
        self.onnx_to_np = {
            1: np_mod.float32,
            2: np_mod.uint8,
            3: np_mod.int8,
            4: np_mod.uint16,
            5: np_mod.int16,
            6: np_mod.int32,
            7: np_mod.int64,
            9: np_mod.bool_,
            10: np_mod.float16,
            11: np_mod.float64,
            12: np_mod.uint32,
            13: np_mod.uint64,
        }
        self.onnx_to_torch = {
            1: torch_mod.float32,
            2: torch_mod.uint8,
            3: torch_mod.int8,
            5: torch_mod.int16,
            6: torch_mod.int32,
            7: torch_mod.int64,
            9: torch_mod.bool,
            10: torch_mod.float16,
            11: torch_mod.float64,
        }

        self.inputs, self.outputs, raw_inits, raw_nodes = _load_onnx_graph(
            model_path, np_mod, self.onnx_to_np
        )
        self.constants = {}
        self.gpu_constants = {}
        self.nodes = []
        for name, arr in raw_inits.items():
            t = torch_mod.from_numpy(arr)
            if t.is_floating_point():
                self.constants[name] = t.to(self.device)
            else:
                self.constants[name] = t

        for op, ins, outs, attrs in raw_nodes:
            if op == "Constant":
                t = torch_mod.from_numpy(attrs["value"])
                self.constants[outs[0]] = (
                    t.to(self.device) if t.is_floating_point() else t
                )
            else:
                self.nodes.append((op, ins, outs, attrs))

        # Track last-use index so intermediate GPU tensors are freed immediately.
        last_use = {}
        for idx, (_, ins, _, _) in enumerate(self.nodes):
            for name in ins:
                if name:
                    last_use[name] = idx
        for name in self.outputs:
            last_use[name] = len(self.nodes)
        self.free_after = [[] for _ in range(len(self.nodes))]
        for name, idx in last_use.items():
            if name not in self.constants and idx < len(self.nodes):
                self.free_after[idx].append(name)

        # Locate the final dense mask Einsum so we can apply sparse query selection.
        self.mask_einsum_index = -1
        for idx in range(len(self.nodes) - 1, -1, -1):
            op, _, _, attrs = self.nodes[idx]
            if op == "Einsum" and attrs.get("equation") == "bchw,bnc->bnhw":
                self.mask_einsum_index = idx
                break

    def _to_dev(self, t, name=None):
        if t.device.type == self.device.type:
            return t
        if name is not None and name in self.constants:
            cached = self.gpu_constants.get(name)
            if cached is None:
                cached = t.to(self.device)
                self.gpu_constants[name] = cached
            return cached
        return t.to(self.device)

    def _any_dev(self, *ts):
        dt = self.device.type
        return any(t.device.type == dt for t in ts)

    def run_sparse(self, chw_np):
        torch = self.torch
        F = self.F
        dev = self.device
        with torch.inference_mode():
            env = dict(self.constants)
            env[self.inputs[0]] = torch.from_numpy(chw_np).to(dev)
            qualifying_ids = None

            for idx, (op, ins, outs, attrs) in enumerate(self.nodes):
                if idx == self.mask_einsum_index and "labels" in env:
                    # Only project masks for queries above the sparse logit threshold.
                    labels_t = env["labels"]
                    max_logits = labels_t[0, :, :4].amax(dim=-1)
                    qualifying_ids = (max_logits > SPARSE_LOGIT_THRESHOLD).nonzero(
                        as_tuple=False
                    ).squeeze(-1)
                    a = self._to_dev(env[ins[0]], ins[0])
                    b = self._to_dev(env[ins[1]], ins[1])
                    if qualifying_ids.numel() > 0:
                        b_sparse = b.index_select(1, qualifying_ids)
                        res = torch.einsum("bchw,bnc->bnhw", a, b_sparse)
                    else:
                        res = torch.empty(
                            (1, 0, MASK_SIZE, MASK_SIZE),
                            dtype=a.dtype,
                            device=dev,
                        )
                elif op == "MatMul":
                    res = torch.matmul(
                        self._to_dev(env[ins[0]], ins[0]),
                        self._to_dev(env[ins[1]], ins[1]),
                    )
                elif op == "Add":
                    a, b = env[ins[0]], env[ins[1]]
                    if self._any_dev(a, b):
                        res = self._to_dev(a, ins[0]) + self._to_dev(b, ins[1])
                    else:
                        res = a + b
                elif op == "Sub":
                    a, b = env[ins[0]], env[ins[1]]
                    if self._any_dev(a, b):
                        res = self._to_dev(a, ins[0]) - self._to_dev(b, ins[1])
                    else:
                        res = a - b
                elif op == "Mul":
                    a, b = env[ins[0]], env[ins[1]]
                    if self._any_dev(a, b):
                        res = self._to_dev(a, ins[0]) * self._to_dev(b, ins[1])
                    else:
                        res = a * b
                elif op == "Div":
                    a, b = env[ins[0]], env[ins[1]]
                    if self._any_dev(a, b):
                        a, b = self._to_dev(a, ins[0]), self._to_dev(b, ins[1])
                    if not a.is_floating_point() and not b.is_floating_point():
                        res = torch.div(a, b, rounding_mode="trunc")
                    else:
                        res = a / b
                elif op == "Sqrt":
                    res = torch.sqrt(env[ins[0]])
                elif op == "Exp":
                    res = torch.exp(env[ins[0]])
                elif op == "Erf":
                    res = torch.erf(env[ins[0]])
                elif op == "Sin":
                    res = torch.sin(env[ins[0]])
                elif op == "Cos":
                    res = torch.cos(env[ins[0]])
                elif op == "Relu":
                    res = F.relu(env[ins[0]])
                elif op == "Sigmoid":
                    res = torch.sigmoid(env[ins[0]])
                elif op == "Softmax":
                    res = F.softmax(env[ins[0]], dim=attrs.get("axis", -1))
                elif op == "LayerNormalization":
                    x = self._to_dev(env[ins[0]], ins[0])
                    w = self._to_dev(env[ins[1]], ins[1])
                    b = (
                        self._to_dev(env[ins[2]], ins[2])
                        if len(ins) > 2 and ins[2]
                        else None
                    )
                    eps = attrs.get("epsilon", 1e-5)
                    axis = attrs.get("axis", -1)
                    if axis < 0:
                        axis += x.ndim
                    res = F.layer_norm(x, x.shape[axis:], w, b, eps)
                elif op == "Conv":
                    x = self._to_dev(env[ins[0]], ins[0])
                    w = self._to_dev(env[ins[1]], ins[1])
                    b = (
                        self._to_dev(env[ins[2]], ins[2])
                        if len(ins) > 2 and ins[2]
                        else None
                    )
                    strides = tuple(attrs.get("strides") or [1, 1])
                    dilations = tuple(attrs.get("dilations") or [1, 1])
                    groups = attrs.get("group") or 1
                    pads = attrs.get("pads") or [0, 0, 0, 0]
                    if len(pads) == 2:
                        pads = [pads[0], pads[1], pads[0], pads[1]]
                    if pads[0] == pads[2] and pads[1] == pads[3]:
                        res = F.conv2d(
                            x,
                            w,
                            b,
                            stride=strides,
                            padding=(pads[0], pads[1]),
                            dilation=dilations,
                            groups=groups,
                        )
                    else:
                        x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]))
                        res = F.conv2d(
                            x,
                            w,
                            b,
                            stride=strides,
                            padding=0,
                            dilation=dilations,
                            groups=groups,
                        )
                elif op == "Gemm":
                    a = self._to_dev(env[ins[0]], ins[0])
                    b = self._to_dev(env[ins[1]], ins[1])
                    c = (
                        self._to_dev(env[ins[2]], ins[2])
                        if len(ins) > 2 and ins[2]
                        else None
                    )
                    if attrs.get("transA", 0):
                        a = a.transpose(0, 1)
                    if attrs.get("transB", 0):
                        b = b.transpose(0, 1)
                    alpha = attrs.get("alpha", 1.0)
                    res = torch.matmul(a, b) if alpha == 1.0 else torch.matmul(a, b) * alpha
                    if c is not None:
                        beta = attrs.get("beta", 1.0)
                        res = res + (c if beta == 1.0 else c * beta)
                elif op == "Transpose":
                    res = env[ins[0]].permute(*attrs["perm"])
                elif op == "Reshape":
                    x = env[ins[0]]
                    shape = env[ins[1]].cpu().tolist()
                    if not attrs.get("allowzero", 0):
                        for i, s in enumerate(shape):
                            if s == 0:
                                shape[i] = x.shape[i]
                    res = x.reshape(shape)
                elif op == "Shape":
                    res = torch.tensor(env[ins[0]].shape, dtype=torch.int64)
                elif op == "Unsqueeze":
                    x = env[ins[0]]
                    axes = env[ins[1]].cpu().tolist()
                    new_ndim = x.ndim + len(axes)
                    for a in sorted(a if a >= 0 else a + new_ndim for a in axes):
                        x = x.unsqueeze(a)
                    res = x
                elif op == "Concat":
                    tensors = [env[n] for n in ins]
                    if self._any_dev(*tensors):
                        tensors = [self._to_dev(t, n) for t, n in zip(tensors, ins)]
                    res = torch.cat(tensors, dim=attrs["axis"])
                elif op == "Slice":
                    x = env[ins[0]]
                    starts = env[ins[1]].cpu().tolist()
                    ends = env[ins[2]].cpu().tolist()
                    axes = (
                        env[ins[3]].cpu().tolist()
                        if len(ins) > 3 and ins[3]
                        else list(range(len(starts)))
                    )
                    steps = (
                        env[ins[4]].cpu().tolist()
                        if len(ins) > 4 and ins[4]
                        else [1] * len(starts)
                    )
                    slices = [slice(None)] * x.ndim
                    for st, en, ax, step in zip(starts, ends, axes, steps):
                        if ax < 0:
                            ax += x.ndim
                        dim_sz = x.shape[ax]
                        if st < 0:
                            st = max(0, st + dim_sz)
                        if en < 0:
                            en = max(0, en + dim_sz)
                        slices[ax] = slice(st, min(dim_sz, en), step)
                    res = x[tuple(slices)]
                elif op == "Gather":
                    x = env[ins[0]]
                    indices = env[ins[1]]
                    axis = attrs.get("axis", 0)
                    if axis < 0:
                        axis += x.ndim
                    if indices.ndim == 0:
                        i = int(indices.item())
                        if i < 0:
                            i += x.shape[axis]
                        res = x.select(axis, i)
                    else:
                        idx_t = indices.long().to(x.device)
                        idx_t = torch.where(idx_t < 0, idx_t + x.shape[axis], idx_t)
                        out_shape = (
                            x.shape[:axis] + idx_t.shape + x.shape[axis + 1 :]
                        )
                        res = torch.index_select(
                            x, axis, idx_t.reshape(-1)
                        ).reshape(out_shape)
                elif op == "Cast":
                    t = env[ins[0]]
                    target_dt = self.onnx_to_torch[attrs["to"]]
                    res = t if t.dtype == target_dt else t.to(target_dt)
                elif op == "Expand":
                    x = env[ins[0]]
                    shape = env[ins[1]].cpu().tolist()
                    if x.ndim < len(shape):
                        x = x.reshape(
                            (1,) * (len(shape) - x.ndim) + tuple(x.shape)
                        )
                    res = x.expand([max(a, b) for a, b in zip(x.shape, shape)])
                elif op == "Tile":
                    res = env[ins[0]].repeat(*env[ins[1]].cpu().tolist())
                elif op == "ConstantOfShape":
                    shape = env[ins[0]].cpu().tolist()
                    val_arr = attrs.get("value")
                    if val_arr is not None:
                        val = val_arr.reshape(-1)[0].item()
                        dt = torch.from_numpy(val_arr).dtype
                    else:
                        val = 0.0
                        dt = torch.float32
                    res = torch.full(
                        shape,
                        val,
                        dtype=dt,
                        device=dev if dt.is_floating_point else torch.device("cpu"),
                    )
                elif op == "Where":
                    c, a, b = env[ins[0]], env[ins[1]], env[ins[2]]
                    if self._any_dev(c, a, b):
                        c = self._to_dev(c, ins[0])
                        a = self._to_dev(a, ins[1])
                        b = self._to_dev(b, ins[2])
                    res = torch.where(c.bool(), a, b)
                elif op == "Equal":
                    a, b = env[ins[0]], env[ins[1]]
                    if self._any_dev(a, b):
                        a, b = self._to_dev(a, ins[0]), self._to_dev(b, ins[1])
                    res = torch.eq(a, b)
                elif op == "Greater":
                    a, b = env[ins[0]], env[ins[1]]
                    if self._any_dev(a, b):
                        a, b = self._to_dev(a, ins[0]), self._to_dev(b, ins[1])
                    res = torch.gt(a, b)
                elif op == "Less":
                    a, b = env[ins[0]], env[ins[1]]
                    if self._any_dev(a, b):
                        a, b = self._to_dev(a, ins[0]), self._to_dev(b, ins[1])
                    res = torch.lt(a, b)
                elif op == "And":
                    a, b = env[ins[0]], env[ins[1]]
                    if self._any_dev(a, b):
                        a, b = self._to_dev(a, ins[0]), self._to_dev(b, ins[1])
                    res = torch.logical_and(a, b)
                elif op == "Not":
                    res = torch.logical_not(env[ins[0]])
                elif op == "ReduceSum":
                    x = env[ins[0]]
                    axes = (
                        env[ins[1]].cpu().tolist()
                        if len(ins) > 1 and ins[1]
                        else None
                    )
                    keepdims = bool(attrs.get("keepdims", 1))
                    res = (
                        torch.sum(x, dim=axes, keepdim=keepdims)
                        if axes is not None
                        else torch.sum(x, keepdim=keepdims)
                    )
                elif op == "ReduceMax":
                    x = env[ins[0]]
                    axes = attrs.get("axes")
                    if axes is None and len(ins) > 1 and ins[1]:
                        axes = env[ins[1]].cpu().tolist()
                    res = torch.amax(x, dim=axes, keepdim=bool(attrs.get("keepdims", 1)))
                elif op == "TopK":
                    x = self._to_dev(env[ins[0]], ins[0])
                    k = int(env[ins[1]].cpu().item())
                    vals, indices = torch.topk(
                        x,
                        k,
                        dim=attrs.get("axis", -1),
                        largest=bool(attrs.get("largest", 1)),
                        sorted=bool(attrs.get("sorted", 1)),
                    )
                    env[outs[0]] = vals
                    env[outs[1]] = indices
                    for dead in self.free_after[idx]:
                        env.pop(dead, None)
                    continue
                elif op == "GatherElements":
                    x = self._to_dev(env[ins[0]], ins[0])
                    indices = self._to_dev(env[ins[1]], ins[1]).long()
                    axis = attrs.get("axis", 0)
                    if axis < 0:
                        axis += x.ndim
                    indices = torch.where(indices < 0, indices + x.shape[axis], indices)
                    res = torch.gather(x, axis, indices)
                elif op == "Split":
                    x = env[ins[0]]
                    axis = attrs.get("axis", 0)
                    sizes = (
                        env[ins[1]].cpu().tolist()
                        if len(ins) > 1 and ins[1]
                        else attrs.get("split")
                    )
                    for o, p in zip(outs, torch.split(x, sizes, dim=axis)):
                        env[o] = p
                    for dead in self.free_after[idx]:
                        env.pop(dead, None)
                    continue
                elif op == "GridSample":
                    res = F.grid_sample(
                        self._to_dev(env[ins[0]], ins[0]),
                        self._to_dev(env[ins[1]], ins[1]),
                        mode=attrs.get("mode", "bilinear"),
                        padding_mode=attrs.get("padding_mode", "zeros"),
                        align_corners=bool(attrs.get("align_corners", 0)),
                    )
                elif op == "Resize":
                    x = self._to_dev(env[ins[0]], ins[0])
                    mode = attrs.get("mode", "nearest")
                    torch_mode = "bilinear" if mode == "linear" else mode
                    sizes = (
                        env[ins[3]].cpu().tolist()
                        if len(ins) > 3 and ins[3]
                        else None
                    )
                    scales = (
                        env[ins[2]].cpu().tolist()
                        if len(ins) > 2 and ins[2]
                        else None
                    )
                    align = False if torch_mode == "bilinear" else None
                    if sizes:
                        res = F.interpolate(
                            x,
                            size=tuple(int(s) for s in sizes[2:]),
                            mode=torch_mode,
                            align_corners=align,
                        )
                    else:
                        res = F.interpolate(
                            x,
                            scale_factor=tuple(scales[2:]),
                            mode=torch_mode,
                            align_corners=align,
                        )
                elif op == "Einsum":
                    res = torch.einsum(
                        attrs["equation"],
                        self._to_dev(env[ins[0]], ins[0]),
                        self._to_dev(env[ins[1]], ins[1]),
                    )
                else:
                    raise NotImplementedError(f"Unsupported ONNX op: {op}")

                env[outs[0]] = res
                for dead in self.free_after[idx]:
                    env.pop(dead, None)

            dets = env["dets"].float().cpu().numpy()
            labels = env["labels"].float().cpu().numpy()
            masks = env["masks"].float().cpu().numpy()
            if qualifying_ids is None:
                ids = self.np.arange(QUERY_COUNT, dtype="<u4")
            else:
                ids = qualifying_ids.to(torch.int64).cpu().numpy().astype("<u4")
            return dets, labels, masks, ids


def _import_rocm_torch(package_dir):
    if package_dir:
        sys.path.insert(0, package_dir)
    import numpy as np
    import torch

    if not getattr(torch.version, "hip", None):
        raise RuntimeError("PyTorch ROCm (HIP) runtime is not installed")
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU is not available in PyTorch")
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch, np


def probe(package_dir):
    torch, _ = _import_rocm_torch(package_dir)
    print(torch.cuda.get_device_name(0), flush=True)


def run():
    session = None
    torch_mod = None
    np_mod = None
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("type") == "shutdown":
            break
        reply = {"id": request["id"], "ok": False}
        try:
            config = json.loads(Path(request["config"]).read_text("utf-8"))
            if session is None:
                torch_mod, np_mod = _import_rocm_torch(config.get("packageDir"))
                session = KoharuRocmSession(
                    Path(config["model"]), torch_mod, np_mod
                )
            chw = np_mod.fromfile(config["input"], dtype="<f4").reshape(
                1, 3, 1920, 1920
            )
            boxes, labels, masks, ids = session.run_sparse(chw)
            with open(config["output"], "wb") as output:
                output.write(struct.pack("<I", ids.size))
                ids.astype("<u4", copy=False).tofile(output)
                for data in (boxes, labels, masks):
                    data.astype("<f4", copy=False).tofile(output)
            reply["ok"] = True
        except Exception as error:
            reply["error"] = str(error)
        print(json.dumps(reply), flush=True)
    if torch_mod is not None and torch_mod.cuda.is_available():
        session = None
        torch_mod.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--probe"]:
        probe(sys.argv[2] if len(sys.argv) > 2 else "")
    else:
        run()
