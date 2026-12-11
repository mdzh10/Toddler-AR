"""Standalone raw-XYZ MS-TCN++: shared development selection, then 48 LOSO refits.

No HARNet features, weights or probabilities enter this network. Only reference
center/annotation metadata and the fixed development splits are reused. Final
models, optimizer-resume files, per-epoch histories and predictions are retained.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import msvcrt
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toddler_ar.deep_models import BehaviorMSTCNPP
from toddler_ar.deep_training import EarlyStoppingState

spec = importlib.util.spec_from_file_location("raw_mstcn_helpers_149", ROOT / "scripts/10_train_mstcnpp_behavior.py")
HELP = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = HELP
spec.loader.exec_module(HELP)
NAMES = ["CARRIED", "SED", "LPA", "MVPA"]
IGNORE = -100


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    for attempt in range(30):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(.1)


def state_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure(config):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(int(config["compute"]["cpu_threads"]))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def model_for(config):
    values = {k: v for k, v in config["model"].items() if k not in ("name", "class_names")}
    model = BehaviorMSTCNPP(**values)
    assert model.input_channels == 3
    assert model.temporal_radius == config["context_rationale"]["temporal_radius_samples"]
    assert model.receptive_field == config["context_rationale"]["receptive_field_samples"]
    return model


@dataclass
class Block:
    subject: str
    key: str
    start: int
    stop: int
    x: np.ndarray
    y: np.ndarray
    centers: np.ndarray
    metadata: pd.DataFrame


class Store:
    def __init__(self, config):
        self.config = config
        self.reference = ROOT / config["data"]["reference_root"]
        self.path = ROOT / config["data"]["timeline_h5"]
        folds = pd.read_csv(ROOT / config["data"]["folds_csv"])
        self.folds = {str(s): int(k) for s, k in zip(folds.subject_id, folds.outer_fold)}
        self.cache = {}
        self.meta_cache = {}
        self.loaded_subjects = set()

    def metadata(self, subject):
        if subject not in self.meta_cache:
            fields = ["subject_id", "block_id", "center_sample_50hz", "timestamp_seconds", "y_true", "fine_label", "window_purity_3s"]
            frame = pd.read_csv(self.reference / f"children/child_{subject}/predictions_held_out_child.csv", usecols=fields)
            frame["subject_id"] = frame.subject_id.astype(str)
            assert frame.subject_id.eq(subject).all()
            assert not frame.center_sample_50hz.duplicated().any()
            self.meta_cache[subject] = frame
        return self.meta_cache[subject]

    def load(self, subjects):
        result = []
        with h5py.File(self.path, "r") as handle:
            for subject in sorted(subjects, key=int):
                if subject not in self.cache:
                    group = handle["W1"][subject]
                    blocks = []
                    for key, metadata in self.metadata(subject).groupby("block_id", sort=False):
                        # Use physical annotation-block bounds, never the first/last scored center.
                        _, start, stop = key.rsplit("_", 2)
                        start, stop = int(start), int(stop)
                        x = np.asarray(group["X_raw"][start:stop], dtype=np.float32)
                        y = np.asarray(group["y_behavior"][start:stop], dtype=np.int64)
                        valid = np.asarray(group["valid_mask"][start:stop], dtype=bool)
                        assert np.isfinite(x).all() and valid.all()
                        assert ((y >= 0) & (y < 4)).all()
                        centers = metadata.center_sample_50hz.to_numpy(np.int64) - start
                        assert (centers >= 0).all() and (centers < len(x)).all()
                        assert np.array_equal(y[centers], metadata.y_true.to_numpy(np.int64))
                        assert np.array_equal(np.asarray(group["y_orig"][start:stop])[centers], metadata.fine_label.to_numpy())
                        blocks.append(Block(subject, key, start, stop, x, y, centers, metadata.copy()))
                    self.cache[subject] = blocks
                    self.loaded_subjects.add(subject)
                result.extend(self.cache[subject])
        return result

    def clear(self):
        self.cache.clear()
        gc.collect()

    def plan(self, child):
        k = self.folds[child]
        split = json.loads((self.reference / f"selection/group_{k}/subject_split.json").read_text())
        train = [str(s) for s in split["inner_train"]]
        val = [str(s) for s in split["inner_validation"]]
        dev = sorted(set(self.folds) - {child}, key=int)
        assert child not in train + val and not set(train) & set(val)
        assert set(train + val) <= set(dev) and len(dev) == 47
        assert {self.folds[s] for s in train} == set(range(5)) - {k, (k+1) % 5}
        assert {self.folds[s] for s in val} == {(k+1) % 5}
        return dict(child=child, group=k, key=f"group_{k}", train=train, validation=val,
                    development=dev, seed=int(self.config["training"]["seed"]) + 1000*k)


def statistics(blocks, maximum):
    n = sum(len(b.x) for b in blocks)
    mean = sum((b.x.astype(np.float64).sum(0) for b in blocks)) / n
    variance = sum(((b.x.astype(np.float64) ** 2).sum(0) for b in blocks)) / n - mean ** 2
    std = np.sqrt(np.maximum(variance, 1e-12))
    counts = sum((np.bincount(b.y, minlength=4)[:4] for b in blocks))
    assert (counts > 0).all()
    weights = np.sqrt(counts.sum() / (4*counts))
    weights /= weights.mean()
    weights = np.clip(weights, 1/maximum, maximum)
    weights /= weights.mean()
    return dict(axis_mean=mean.astype(np.float32).tolist(), axis_std=std.astype(np.float32).tolist(),
                class_counts=counts.tolist(), class_weights=weights.astype(np.float32).tolist(),
                samples=n, children=sorted({b.subject for b in blocks}, key=int))


class Chunks(Dataset):
    def __init__(self, blocks, stats, config):
        self.blocks = blocks
        self.chunk = config["data"]["chunk_samples"]
        self.emission = config["data"]["emission_samples"]
        self.margin = (self.chunk - self.emission)//2
        assert self.margin >= config["context_rationale"]["temporal_radius_samples"]
        self.mean = np.asarray(stats["axis_mean"], np.float32)
        self.std = np.asarray(stats["axis_std"], np.float32)
        self.index = [(i, start) for i, b in enumerate(blocks) for start in range(0, len(b.y), self.emission)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        bi, start = self.index[i]
        block = self.blocks[bi]
        indices = np.clip(np.arange(start-self.margin, start-self.margin+self.chunk), 0, len(block.y)-1)
        x = ((block.x[indices] - self.mean)/self.std).T.copy()
        y = np.full(self.chunk, IGNORE, np.int64)
        count = min(self.emission, len(block.y)-start)
        y[self.margin:self.margin+count] = block.y[start:start+count]
        return torch.from_numpy(x), torch.from_numpy(y)


def loader_for(blocks, stats, config, seed):
    return DataLoader(Chunks(blocks, stats, config), batch_size=config["training"]["batch_size"],
                      shuffle=True, num_workers=0, pin_memory=True, drop_last=False,
                      generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def infer(model, blocks, stats, config):
    model.eval()
    chunk = config["data"]["chunk_samples"]
    emission = config["data"]["emission_samples"]
    margin = (chunk-emission)//2
    batch_size = config["training"]["inference_batch_size"]
    mean, std = np.asarray(stats["axis_mean"], np.float32), np.asarray(stats["axis_std"], np.float32)
    frames = []
    for block in blocks:
        probabilities = np.full((len(block.centers), 4), np.nan, np.float32)
        starts = list(range(0, len(block.y), emission))
        for offset in range(0, len(starts), batch_size):
            batch_starts = starts[offset:offset+batch_size]
            chunks = []
            for start in batch_starts:
                indices = np.clip(np.arange(start-margin, start-margin+chunk), 0, len(block.y)-1)
                chunks.append(torch.from_numpy(((block.x[indices]-mean)/std).T.copy()))
            values = torch.stack(chunks).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config["training"]["automatic_mixed_precision"]):
                logits = model(values)[-1]
            prob = torch.softmax(logits.float(), 1).permute(0, 2, 1).cpu().numpy()
            for bi, start in enumerate(batch_starts):
                mask = (block.centers >= start) & (block.centers < start+emission)
                local = block.centers[mask] - start + margin
                probabilities[mask] = prob[bi, local]
        assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1, atol=2e-5)
        frame = block.metadata.copy()
        frame["y_pred"] = probabilities.argmax(1)
        for k, name in enumerate(NAMES):
            frame[f"prob_{name}"] = probabilities[:, k]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values(["subject_id", "center_sample_50hz"]).reset_index(drop=True)


def macro_f1(frame):
    return HELP.participant_common_macro_f1(frame)


def optimizer(model, config):
    return torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"],
                            weight_decay=config["training"]["weight_decay"])


def rng_state():
    return dict(torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                numpy_rng=np.random.get_state(), python_rng=random.getstate())


def restore_rng(payload):
    torch.set_rng_state(payload["torch_rng"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in payload["cuda_rng"]])
    np.random.set_state(payload["numpy_rng"])
    random.setstate(payload["python_rng"])


def train_one(model, loader, opt, weights, config, epoch, seed, maximum_batches=None):
    result = HELP.train_epoch(model, loader, opt, weights, config, epoch, seed, maximum_batches)
    if not np.isfinite(result["loss"]):
        raise RuntimeError("Nonfinite training loss")
    return result


def selection(config, store, plan, output):
    directory = output / "selection" / plan["key"]
    directory.mkdir(parents=True, exist_ok=True)
    summary = directory / "selection_summary.json"
    if summary.exists():
        return json.loads(summary.read_text())
    seed_all(plan["seed"])
    model = model_for(config).cuda()
    initial_hash = state_hash(model)
    train_blocks = store.load(plan["train"])
    validation_blocks = store.load(plan["validation"])
    assert plan["child"] not in {b.subject for b in train_blocks+validation_blocks}
    stats = statistics(train_blocks, config["training"]["class_weight_maximum"])
    write_json(directory / "training_statistics.json", stats)
    write_json(directory / "subject_split.json", plan)
    loader = loader_for(train_blocks, stats, config, plan["seed"])
    opt = optimizer(model, config)
    t = config["training"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=t["scheduler_factor"],
        patience=t["scheduler_patience"], threshold=t["meaningful_macro_f1_delta"], threshold_mode="abs", min_lr=t["minimum_learning_rate"])
    stopping = EarlyStoppingState(patience=t["early_stopping_patience"], min_delta=t["meaningful_macro_f1_delta"])
    weights = torch.tensor(stats["class_weights"], dtype=torch.float32, device="cuda")
    last, best, history_path = directory / "selection_last.pt", directory / "selection_best.pt", directory / "history.csv"
    history, first = [], 1
    if last.exists():
        payload = torch.load(last, map_location="cuda", weights_only=False)
        model.load_state_dict(payload["model_state"])
        opt.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        stopping = payload["stopping"]
        history = payload["history"]
        first = payload["epoch"]+1
        restore_rng(payload)
    started = perf_counter()
    for epoch in range(first, t["maximum_epochs"]+1):
        if stopping.should_stop:
            break
        if epoch <= t["warmup_epochs"]:
            lr = HELP.warmup_lr(epoch, t["warmup_epochs"], t["learning_rate"], t["warmup_start_fraction"])
            for group in opt.param_groups:
                group["lr"] = lr
        used_lr = float(opt.param_groups[0]["lr"])
        result = train_one(model, loader, opt, weights, config, epoch, plan["seed"])
        begin = perf_counter()
        val_frame = infer(model, validation_blocks, stats, config)
        score = macro_f1(val_frame)
        val_seconds = perf_counter()-begin
        improved = stopping.update(score, epoch, epoch > t["warmup_epochs"])
        if epoch > t["warmup_epochs"]:
            scheduler.step(score)
        if improved:
            HELP.save_checkpoint(best, dict(epoch=epoch, validation_macro_f1=score, model_state=model.state_dict(),
                initial_state_sha256=initial_hash, training_statistics=stats, config=config))
        row = dict(epoch=epoch, learning_rate_used=used_lr, train_loss=result["loss"], validation_macro_f1=score,
                   best_epoch=stopping.best_epoch, bad_epochs=stopping.bad_epochs,
                   train_seconds=result["seconds"], validation_seconds=val_seconds)
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        HELP.save_checkpoint(last, dict(epoch=epoch, model_state=model.state_dict(), optimizer_state=opt.state_dict(),
            scheduler_state=scheduler.state_dict(), stopping=stopping, history=history, **rng_state()))
        write_json(output / f"status_{plan['key']}.json", dict(status="RUNNING", stage="selection", key=plan["key"], updated_utc=utc(), **row))
        print(json.dumps(dict(stage="selection", key=plan["key"], **row)), flush=True)
    payload = torch.load(best, map_location="cpu", weights_only=False)
    locked = int(payload["epoch"])
    result = dict(status="PASS", key=plan["key"], locked_epoch=locked, seed=plan["seed"],
                  learning_rate_trajectory=[r["learning_rate_used"] for r in history[:locked]],
                  initial_state_sha256=initial_hash, validation_macro_f1=float(payload["validation_macro_f1"]),
                  completed_epochs=len(history), elapsed_seconds=perf_counter()-started, completed_utc=utc())
    write_json(summary, result)
    del model, opt, scheduler, loader, train_blocks, validation_blocks, payload
    store.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def refit(config, store, plan, selected, output):
    directory = output / "children" / f"child_{plan['child']}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "_COMPLETE").exists():
        return
    seed_all(plan["seed"])
    model = model_for(config).cuda()
    initial_hash = state_hash(model)
    assert initial_hash == selected["initial_state_sha256"]
    # Clear the previous outer fit's data before loading the 47-child complement.
    store.clear()
    blocks = store.load(plan["development"])
    assert plan["child"] not in {b.subject for b in blocks} and len({b.subject for b in blocks}) == 47
    stats = statistics(blocks, config["training"]["class_weight_maximum"])
    write_json(directory / "training_statistics.json", stats)
    write_json(directory / "subject_split.json", plan)
    loader = loader_for(blocks, stats, config, plan["seed"])
    opt = optimizer(model, config)
    weights = torch.tensor(stats["class_weights"], dtype=torch.float32, device="cuda")
    resume = directory / "refit_resume.pt"
    history, first = [], 1
    if resume.exists():
        payload = torch.load(resume, map_location="cuda", weights_only=False)
        model.load_state_dict(payload["model_state"])
        opt.load_state_dict(payload["optimizer_state"])
        history = payload["history"]
        first = payload["epoch"]+1
        restore_rng(payload)
    started = perf_counter()
    for epoch in range(first, selected["locked_epoch"]+1):
        for group in opt.param_groups:
            group["lr"] = selected["learning_rate_trajectory"][epoch-1]
        result = train_one(model, loader, opt, weights, config, epoch, plan["seed"])
        row = dict(epoch=epoch, learning_rate_used=float(opt.param_groups[0]["lr"]),
                   train_loss=result["loss"], train_seconds=result["seconds"])
        history.append(row)
        pd.DataFrame(history).to_csv(directory / "refit_history.csv", index=False)
        HELP.save_checkpoint(resume, dict(epoch=epoch, model_state=model.state_dict(), optimizer_state=opt.state_dict(),
                                         history=history, **rng_state()))
        write_json(output / f"status_{plan['key']}.json", dict(status="RUNNING", stage="refit", child=plan["child"],
                   locked_epoch=selected["locked_epoch"], updated_utc=utc(), **row))
        if epoch == first or epoch % 10 == 0 or epoch == selected["locked_epoch"]:
            print(json.dumps(dict(stage="refit", child=plan["child"], **row)), flush=True)
    checkpoint = directory / "raw_mstcnpp_final.pt"
    HELP.save_checkpoint(checkpoint, dict(model_state=model.state_dict(), config=config, training_statistics=stats,
        child=plan["child"], development_children=plan["development"], locked_epoch=selected["locked_epoch"],
        selection_key=plan["key"], initial_state_sha256=initial_hash, completed_utc=utc()))
    checkpoint_hash = sha(checkpoint)
    del blocks, loader, opt
    store.clear()
    # The outer test child's raw acceleration enters this fit only after the checkpoint is written.
    held_out = store.load([plan["child"]])
    prediction = infer(model, held_out, stats, config)
    reference = store.metadata(plan["child"])
    keys = ["subject_id", "block_id", "center_sample_50hz", "y_true", "fine_label"]
    pd.testing.assert_frame_equal(prediction[keys].sort_values(keys).reset_index(drop=True),
                                  reference[keys].sort_values(keys).reset_index(drop=True), check_dtype=False)
    prediction.to_csv(directory / "predictions_held_out_child.csv", index=False)
    write_json(directory / "child_summary.json", dict(status="PASS", completed_utc=utc(), child=plan["child"],
        development_children=47, selection_key=plan["key"], locked_epoch=selected["locked_epoch"],
        checkpoint_sha256=checkpoint_hash, test_loaded_after_checkpoint=True, native_timestamps=len(prediction),
        elapsed_seconds=perf_counter()-started))
    (directory / "_COMPLETE").write_text(utc(), encoding="utf-8")
    print(json.dumps(dict(stage="child_complete", child=plan["child"], native_timestamps=len(prediction),
                          seconds=perf_counter()-started)), flush=True)
    del model, held_out
    store.clear()
    torch.cuda.empty_cache()


def aggregate(config, output, require_all=False):
    files = sorted(p for p in output.glob("children/child_*/predictions_held_out_child.csv") if (p.parent / "_COMPLETE").exists())
    if not files:
        return
    pred = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    pred.to_csv(output / "raw_mstcnpp_loso_oof_predictions.csv", index=False)
    count = pred.subject_id.nunique()
    if require_all:
        assert count == 48 and len(pred) == 112583
        assert not pred.duplicated(["subject_id", "center_sample_50hz"]).any()
    write_json(output / "aggregate_summary.json", dict(status="COMPLETE" if count == 48 else "PARTIAL",
        children_complete=int(count), native_timestamps=len(pred), updated_utc=utc(), all_final_weights_retained=True))
    if count == 48:
        (output / "_ALL_48_COMPLETE").write_text(utc(), encoding="utf-8")


def preflight(config, store, output):
    plans = [store.plan(c) for c in sorted(store.folds, key=int)]
    assert len(plans) == 48 and len({p["key"] for p in plans}) == 5
    model = model_for(config)
    assert config["data"]["chunk_samples"] == 2*config["data"]["emission_samples"]
    assert (config["data"]["chunk_samples"]-config["data"]["emission_samples"])//2 >= model.temporal_radius
    rows = sum(len(store.metadata(c)) for c in store.folds)
    assert rows == 112583
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in [ROOT / "scripts/149_raw_mstcnpp_four_class_loso.py",
        ROOT / "configs/149_raw_mstcnpp_four_class_loso.yaml", ROOT / "src/toddler_ar/deep_models.py",
        ROOT / "scripts/10_train_mstcnpp_behavior.py", ROOT / "03_subject_splits/outer_folds.csv", store.path]}
    result = dict(status="PASS", participants=48, selection_groups=5, native_centers=rows,
        receptive_field_samples=model.receptive_field, raw_context_seconds=model.receptive_field/50,
        parameters=sum(p.numel() for p in model.parameters()), source_sha256=hashes,
        no_encoder_features_weights_or_probabilities_used=True, final_weights_retained=True)
    write_json(output / "preflight.json", result)
    write_json(output / "plans.json", plans)
    print(json.dumps({k: v for k, v in result.items() if k != "source_sha256"}), flush=True)
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/149_raw_mstcnpp_four_class_loso.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--children", help="Optional comma-separated children; default all 48")
    parser.add_argument("--group", type=int, choices=range(5), help="Independent worker for one development group")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    output = ROOT / config["output_directory"]
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "config_snapshot.yaml"
    content = yaml.safe_dump(config, sort_keys=False)
    if snapshot.exists():
        assert snapshot.read_text() == content, "Frozen configuration differs"
    else:
        snapshot.write_text(content, encoding="utf-8")
    if args.aggregate_only:
        aggregate(config, output)
        return
    configure(config)
    store = Store(config)
    audit_directory = output if args.group is None else output / "worker_audits" / f"group_{args.group}"
    plans = preflight(config, store, audit_directory)
    if args.preflight_only:
        return
    assert torch.cuda.is_available(), "CUDA required"
    # OS-owned lock is released even if Python exits unexpectedly.
    global RUN_LOCK
    RUN_LOCK = (output / (f"training_group_{args.group}.lock" if args.group is not None else "training.lock")).open("a+b")
    RUN_LOCK.seek(0)
    RUN_LOCK.write(b"0")
    RUN_LOCK.flush()
    RUN_LOCK.seek(0)
    try:
        msvcrt.locking(RUN_LOCK.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        raise RuntimeError("Another standalone MS-TCN++ trainer owns the run lock") from exc
    write_json(output / (f"environment_group_{args.group}.json" if args.group is not None else "environment.json"), dict(torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), python=sys.version, started_utc=utc()))
    if args.children:
        requested = set(args.children.split(","))
        assert requested <= set(store.folds)
        plans = [p for p in plans if p["child"] in requested]
    if args.group is not None:
        plans = [p for p in plans if p["group"] == args.group]
    # Group order keeps each shared selection fit next to the refits that use it.
    plans.sort(key=lambda p: (p["group"], int(p["child"])))
    for plan in plans:
        if (output / f"children/child_{plan['child']}/_COMPLETE").exists():
            continue
        selected = selection(config, store, plan, output)
        refit(config, store, plan, selected, output)
        if args.group is None:
            aggregate(config, output)
    if args.group is None:
        aggregate(config, output, require_all=not args.children)
    if not args.children and args.group is None:
        analysis = importlib.util.spec_from_file_location("standalone_analysis_151", ROOT / "scripts/151_analyze_raw_mstcnpp_loso.py")
        module = importlib.util.module_from_spec(analysis)
        sys.modules[analysis.name] = module
        analysis.loader.exec_module(module)
        module.main()
    status_file = f"status_group_{args.group}.json" if args.group is not None else "status.json"
    write_json(output / status_file, dict(status="GROUP_COMPLETE" if args.group is not None else "COMPLETE" if not args.children else "REQUESTED_CHILDREN_COMPLETE", updated_utc=utc()))


if __name__ == "__main__":
    main()
