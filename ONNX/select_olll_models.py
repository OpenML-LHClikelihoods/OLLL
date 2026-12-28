#!/usr/bin/env python3
"""Audit the current ONNX directory. Requires onnx, numpy, PyYAML; onnxruntime optional.

Default: --dry-run. Reports are written beside the sources. --apply copies only
resolved selections. For missing signal configuration, pass --uncertainties
with a JSON mapping of exact original filenames to NoSigUnc or WithSigUnc.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
import onnx
import yaml

try:
    import onnxruntime as ort
except ImportError:
    ort = None

SCHEME = "msv0.0.1"
DEST = Path("OLLL_latest_models")
SIG = {"NoSigUnc", "WithSigUnc"}
TABLE = ("original proposed analysis target filename_date training_date scheme "
         "metadata_version SR CR removed_SR removed_CR uncertainty sig_rel_unc "
         "loss inputs outputs inference status decision reason warnings errors").split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique(items):
    result = {}
    for k, v in items:
        require(k not in result, f"duplicate key {k}")
        result[k] = v
    return result


def parse_name(path, r):
    parts = path.stem.split("_")
    require(re.fullmatch(r"ATLAS-SUSY-\d{4}-\d{2}", parts[0]), "unknown analysis format")
    r["analysis"] = parts[0]
    dates = [v for v in parts if re.fullmatch(r"\d{8}", v)]
    require(len(dates) == 1, "expected one YYYYMMDD filename date")
    datetime.strptime(dates[0], "%Y%m%d")
    r["filename_date"] = dates[0]
    labels = SIG.intersection(parts)
    require(len(labels) <= 1, "conflicting filename uncertainties")
    r["filename_uncertainty"] = next(iter(labels), "")
    variants = {"WinoBinoPlus", "WinoBinoMinus", "Higgsino"}.intersection(parts)
    require(len(variants) <= 1, "conflicting variants")
    r["variant"] = next(iter(variants), "")
    fields = [x for x in parts[1:] if x not in labels | variants | {"WWdata", "lowdelta", dates[0]}
              and not re.fullmatch(r"V\d+", x)]
    require(len(fields) <= 1 and all(x.isalnum() for x in fields), "unrecognized target labels")
    r["target"] = fields[0] if fields else ""
    if r["analysis"] == "ATLAS-SUSY-2019-09" and r["target"] == "Offshell":
        if r["variant"] != "WinoBinoPlus":
            r["excluded"] = "Offshell requires WinoBinoPlus"


def tensor(value):
    t = value.type.tensor_type
    return dict(name=value.name, dtype=onnx.TensorProto.DataType.Name(t.elem_type),
                shape=[d.dim_value if d.HasField("dim_value") else d.dim_param or "?"
                       for d in t.shape.dim])


def graph(model, r):
    init = {v.name: list(v.dims) for v in model.graph.initializer}
    r["inputs"] = [tensor(v) for v in model.graph.input if v.name not in init]
    r["outputs"] = [tensor(v) for v in model.graph.output]
    require(len(r["inputs"]) == len(r["outputs"]) == 1, "expected one input and one output")
    x, y = r["inputs"][0], r["outputs"][0]
    for t in (x, y):
        require(len(t["shape"]) == 2 and isinstance(t["shape"][1], int), f"unknown feature width: {t}")
        require(t["dtype"] in {"FLOAT", "DOUBLE", "FLOAT16"}, f"unexpected tensor type: {t}")
    if ort is None:
        r["warnings"].append("onnxruntime unavailable")
    else:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        n = x["shape"][0] if isinstance(x["shape"][0], int) else 1
        require(0 < n <= 1024 and 0 < x["shape"][1] <= 100000, "unsafe test shape")
        dtype = {"FLOAT": np.float32, "DOUBLE": np.float64, "FLOAT16": np.float16}[x["dtype"]]
        data = np.zeros((n, x["shape"][1]), dtype=dtype)
        out, = session.run(None, {x["name"]: data})
        require(out.shape == (n, y["shape"][1]) and np.isfinite(out).all(), "invalid inference output")
        r["inference"] = "finite"
    layers = []
    for node in model.graph.node:
        if node.op_type in ("Gemm", "MatMul") and node.input[1] in init:
            dims = init[node.input[1]]
            if any(a.name == "transB" and a.i for a in node.attribute):
                dims = dims[::-1]
            layers.append(dims)
    r["dense_layers"] = layers


def regions(get, r):
    channels = get("channels")
    removed = get("remove_channels")
    require(len(set(removed)) == len(removed) and set(removed) <= channels.keys(), "invalid removed channels")
    require(set(channels.values()) <= {"SR", "CR", "VR"}, "unknown channel role")
    if get("removeCRsVRs"):
        require(all(c in removed for c, role in channels.items() if role != "SR"), "removeCRsVRs mismatch")
    bins = [k for k, v in get("obs_yields")]
    require(len(set(bins)) == len(bins), "duplicate bins")
    for key in ("bkg_yields", "bkg_unc"):
        require([k for k, v in get(key)] == bins, f"{key} order or bins differ from obs_yields")
    by_channel = defaultdict(list)
    for b in bins:
        c, sep, index = b.rpartition("-")
        require(sep and index.isdigit() and c in channels, f"unknown bin {b}")
        by_channel[c].append(b)
    for c in channels:
        require(c in by_channel or c in removed, f"missing bins for {c}")
    r["active_bins"] = {}
    for role in ("SR", "CR", "VR"):
        active = [b for c in channels if channels[c] == role and c not in removed for b in by_channel[c]]
        r["active_bins"][role] = active
        r[role] = len(active)
        r["removed_" + role] = [c for c in removed if channels[c] == role]
    r["removed_bins"] = {c: by_channel[c] for c in removed}
    sr = r["removed_SR"]
    if not sr:
        r["removal_label"] = "NoSRsRemoved"
    elif all("onelep1track" in c.lower() for c in sr):
        r["removal_label"] = "1l1TSRsRemoved"
    else:
        r["warnings"].append(f"need naming rule for removed SRs: {sr}")
    if r["VR"]:
        r["warnings"].append("active VR bins included in input count")
    return sum(r[k] for k in ("SR", "CR", "VR"))


def normalize(s):
    return re.sub("[^a-z0-9]", "", s.lower())


def metadata(model, r, overrides):
    d = unique((p.key, p.value) for p in model.metadata_props)

    def get(k):
        return json.loads(d[k], object_pairs_hook=unique)

    def check(ok, msg):
        if not ok:
            r["errors"].append(msg)

    r["metadata_version"] = d.get("olll_schema_version", "")
    if not r["metadata_version"]:
        r["warnings"].append("missing olll_schema_version")
    r["training_date"] = d.get("training_date", "")
    if r["training_date"]:
        check_date = date.fromisoformat(r["training_date"]).strftime("%Y%m%d")
        if check_date != r["filename_date"]:
            r["warnings"].append("training date differs from filename")
    else:
        r["warnings"].append("missing training_date")
    source = get("source")
    r["model_name"] = d["model_name"]
    r["dataset"] = get("training_dataset")["name"]
    check(source["analysis_id"] == r["analysis"] and d["model_name"].startswith(r["analysis"] + "_"),
          "analysis disagrees with source or model_name")
    if "analysis_altname" in d:
        check(get("analysis_altname") == r["analysis"], "analysis_altname mismatch")
    evidence = [normalize(s) for s in (d["model_name"], r["dataset"], source["statistical_model"]["filename"])]
    for group in (("EWKinos", "Sleptons", "Offshell", "Onshell"), ("WinoBinoPlus", "WinoBinoMinus", "Higgsino")):
        found = {s for s in group if any(normalize(s) in e for e in evidence)}
        expected = r["target"] if "Onshell" in group else r["variant"]
        check(found == ({expected} if expected else set()), f"target or variant mismatch: {sorted(found)}")

    value = get("sig_rel_unc") if "sig_rel_unc" in d else None
    r["sig_rel_unc"] = value if "sig_rel_unc" in d else "missing"
    signals = {}
    if value is not None:
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid sig_rel_unc")
        signals["sig_rel_unc"] = "WithSigUnc" if value > 0 else "NoSigUnc"
    else:
        r["warnings"].append("sig_rel_unc is " + ("null" if "sig_rel_unc" in d else "missing"))
    if r["filename_uncertainty"]:
        signals["filename"] = r["filename_uncertainty"]
    if re.search(r"(?i)(?:^|[-_])nounc(?:[-_]|$)", r["dataset"]):
        signals["dataset"] = "NoSigUnc"
    if r["original"] in overrides:
        signals["user"] = overrides[r["original"]]
    r["uncertainty_evidence"] = signals
    check(len(set(signals.values())) <= 1, f"conflicting signal uncertainty: {signals}")
    r["uncertainty"] = next(iter(signals.values()), "UNKNOWN")
    if not signals:
        r["warnings"].append("no evidence for uncertainty label")

    count = regions(get, r)
    cfg = yaml.safe_load(d["run_config"])
    params = get("model_parameters")
    net = cfg["model"]["net"]
    losses = [params.get("loss"), cfg["training"].get("loss"), net.get("loss")]
    r["loss_metadata"] = losses
    raw = losses[0] or losses[1]
    if None in losses:
        r["warnings"].append("incomplete loss metadata")
    check(all(v is None or v == raw for v in losses), f"loss disagreement: {losses}")
    require(raw in ("MSE", "HETEROSC", "MAE_TO_HETEROSC"), f"missing or unsupported training loss {raw}")
    width = 4 if raw == "MSE" else 8
    r["loss"] = "MSE" if width == 4 else "Heteroscedastic"
    check(count == r["inputs"][0]["shape"][1] == params["n_inputs"] == net["n_features"],
          f"active bin count {count} disagrees with input dimensions")
    check(r["outputs"][0]["shape"][1] == params["graph_outputs"] == width, f"{raw} requires {width} outputs")
    check(params["out_shape"] == net["out_shape"] == 4, "expected four likelihood targets")
    for key in ("x_min", "x_max", "y_min", "y_max"):
        check(len(get(key)) == (count if key.startswith("x") else 4), f"{key} length mismatch")
    dims = [count, *params["hidden_layers"], width]
    check(r["dense_layers"] == [list(pair) for pair in zip(dims, dims[1:])],
          "dense weight dimensions disagree with architecture or loss")
    check(params["hidden_layers"] == [net["hidden_channels"]] * net["hidden_layers"],
          "hidden layer configuration mismatch")


def inspect(path, overrides):
    r = dict(original=path.name, scheme=SCHEME, inference="not run", checker="not run",
             errors=[], warnings=[], proposed="", decision="discarded", reason="")
    try:
        parse_name(path, r)
    except Exception as exc:
        r["errors"].append(str(exc))
    try:
        r["sha256"] = digest(path)
        with path.open("rb") as f:
            header = f.read(512).lstrip().lower()
        require(not header.startswith(b"version https://git-lfs"), "Git LFS pointer")
        require(not header.startswith((b"<!doctype html", b"<html")), "HTML document")
        model = onnx.load(path, load_external_data=False)
        require(not any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer),
                "external weights cannot be copied as a single model")
        onnx.checker.check_model(model)
        r["checker"] = "passed"
        graph(model, r)
        metadata(model, r, overrides)
    except Exception as exc:
        r["errors"].append(f"{type(exc).__name__}: {exc}")
    r["status"] = "FAIL" if r["errors"] else "WARN" if r["warnings"] else "PASS"
    return r


def select(rows):
    groups = defaultdict(list)
    for r in rows:
        if r.get("excluded"):
            r["reason"] = r["excluded"]
        elif r["errors"]:
            r.update(decision="review", reason="failed validation")
        else:
            groups[r["analysis"], r["target"], r["uncertainty"]].append(r)
    for group in groups.values():
        newest = max(x["filename_date"] for x in group)
        tied = [x for x in group if x["filename_date"] == newest]
        winners = tied
        if len(tied) > 1 and all(x["training_date"] for x in tied):
            latest = max(x["training_date"] for x in tied)
            winners = [x for x in tied if x["training_date"] == latest]
        for r in group:
            if r not in winners:
                r["reason"] = ("earlier training date on filename tie" if r in tied
                               else f"older filename date than {newest}")
                if r["uncertainty"] == "UNKNOWN":
                    r["reason"] += " (provisional pending uncertainty confirmation)"
                continue
            if len(winners) > 1:
                r.update(decision="review", reason="unresolved date tie")
                continue
            if not r.get("removal_label") or r["uncertainty"] == "UNKNOWN":
                r.update(decision="review", reason="unresolved removal or uncertainty label")
                continue
            parts = [r["analysis"], r["target"], newest, SCHEME, f'{r["SR"]}SR',
                     f'{r["CR"]}CR', r["removal_label"], r["uncertainty"]]
            r.update(decision="selected", proposed="_".join(filter(None, parts)) + ".onnx",
                     reason="latest training date on filename tie" if len(tied) > 1 else "latest filename date")


def cell(v):
    return v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))


def summary(rows):
    for decision in ("selected", "review", "discarded"):
        subset = [r for r in rows if r["decision"] == decision]
        print(f"\n{decision.upper()} ({len(subset)})")
        print(" | ".join(TABLE))
        for r in subset:
            print(" | ".join(cell(r.get(k, "-")) or "-" for k in TABLE))
    sys.stdout.flush()


def report(rows, mode):
    # Exclusive creation keeps earlier audits even on repeated runs.
    stem = datetime.now().strftime(f"olll_validation_{mode}_%Y%m%d_%H%M%S_%f")
    with open(stem + ".json", "x", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
    fields = list(TABLE) + sorted(set().union(*(r.keys() for r in rows)) - set(TABLE))
    with open(stem + ".csv", "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: cell(v) for k, v in r.items()})
    print(f"Reports: {stem}.csv and {stem}.json")


def copy_selected(rows):
    require(not any(r["decision"] == "review" for r in rows),
            "resolve review rows before applying; no models copied")
    chosen = [r for r in rows if r["decision"] == "selected"]
    require(chosen, "no selected models")
    require(len({r["proposed"] for r in chosen}) == len(chosen), "destination name collision")
    require(not DEST.is_symlink(), "destination cannot be a symlink")
    for r in chosen:
        dest = DEST / r["proposed"]
        require(not dest.exists() and not dest.is_symlink(), f"destination exists: {dest}")
        require(digest(Path(r["original"])) == r["sha256"], "source changed during audit")
    DEST.mkdir(exist_ok=True)
    for r in chosen:
        dst = DEST / r["proposed"]
        with Path(r["original"]).open("rb") as src, dst.open("xb") as out:
            shutil.copyfileobj(src, out)
        r["destination_sha256"] = digest(dst)
        require(r["destination_sha256"] == r["sha256"], f"checksum mismatch: {dst}")
        print(f"Verified SHA256 {r['sha256']}  {dst}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="preview only (default)")
    mode.add_argument("--apply", action="store_true", help="copy after validation and summary")
    parser.add_argument("--uncertainties", type=Path, help="JSON file with confirmed uncertainty labels")
    args = parser.parse_args()
    files = sorted(p for p in Path.cwd().iterdir() if p.is_file() and p.suffix.lower() == ".onnx")
    require(files, "no ONNX files in current directory")
    overrides = {}
    if args.uncertainties:
        overrides = json.loads(args.uncertainties.read_text(), object_pairs_hook=unique)
        require(isinstance(overrides, dict) and overrides.keys() <= {p.name for p in files}
                and all(v in SIG for v in overrides.values()), "invalid uncertainty mapping")
    rows = [inspect(p, overrides) for p in files]
    select(rows)
    summary(rows)
    try:
        if args.apply:
            copy_selected(rows)
    finally:
        report(rows, "apply" if args.apply else "dry_run")
    return int(any(r["errors"] for r in rows))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))
