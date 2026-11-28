import time
from dataclasses import dataclass

import numpy as np

from .augment import augment_raw
from .config import PAIR_MONITOR_EPOCHS
from .engine import AdamW, MiraNetwork, weighted_bce_with_logits
from .metrics import epoch_metrics
from .model import EnsembleModel, build_spec

IMPROVEMENT_MARGIN = 1e-5


@dataclass
class TrainingArrays:
    raw: object
    labels: np.ndarray
    weights: np.ndarray
    eval_weights: np.ndarray = None


@dataclass
class TrainResult:
    model: EnsembleModel
    seed_history: list
    ensemble_history: list
    summary: dict


class SeedRun:
    def __init__(self, seed, spec, output_bias, config):
        self.seed = int(seed)
        self.network = MiraNetwork(spec, seed=self.seed, output_bias=output_bias)
        self.optimizer = AdamW(self.network.params, config.learning_rate, config.weight_decay)
        self.rng = np.random.default_rng(self.seed + 1000)
        self.active = True
        self.best_pr_auc = -np.inf
        self.best_loss = np.inf
        self.best_epoch = 0
        self.best_state = self.network.state_dict()
        self.bad_epochs = 0
        self.stopped_epoch = None
        self.train_logits = None
        self.validation_logits = None

    def update_best(self, epoch, pr_auc, loss):
        score = pr_auc if np.isfinite(pr_auc) else -np.inf
        better = score > self.best_pr_auc + IMPROVEMENT_MARGIN
        tied = abs(score - self.best_pr_auc) <= IMPROVEMENT_MARGIN and loss < self.best_loss - 1e-6
        if better or tied:
            self.best_pr_auc = max(score, self.best_pr_auc) if tied and not better else score
            self.best_loss = loss
            self.best_epoch = epoch
            self.best_state = self.network.state_dict()
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    def restore_best(self):
        self.network.load_state_dict(self.best_state)


class EnsembleTrainer:
    def __init__(self, config, builder, train, validation, monitor=None, monitor_epochs=PAIR_MONITOR_EPOCHS, log=print):
        self.config = config
        self.builder = builder
        self.train = train
        self.validation = validation
        self.monitor = monitor
        self.monitor_epochs = tuple(monitor_epochs)
        self.log = log

    def _train_epoch(self, run):
        config = self.config
        count = len(self.train.labels)
        order = run.rng.permutation(count)
        total = 0.0
        seen = 0
        for start in range(0, count, config.batch_size):
            index = order[start:start + config.batch_size]
            raw = augment_raw(self.train.raw.take(index), config.augment, run.rng)
            scalars, categories = self.builder.transform(raw)
            logits, cache = run.network.forward(scalars, categories, train=True, rng=run.rng)
            loss, dlogits = weighted_bce_with_logits(logits, self.train.labels[index], self.train.weights[index])
            run.optimizer.step(run.network.params, run.network.backward(cache, dlogits))
            total += loss * len(index)
            seen += len(index)
        return total / max(1, seen)

    def _refresh_logits(self, run, train_inputs, validation_inputs):
        run.train_logits = run.network.predict_logits(*train_inputs)
        run.validation_logits = run.network.predict_logits(*validation_inputs)

    def run(self):
        config = self.config
        started = time.time()
        for name, arrays in (("training", self.train), ("validation", self.validation)):
            positives = float(arrays.labels.sum())
            if positives <= 0.0 or positives >= float(len(arrays.labels)):
                raise ValueError("the %s split needs both positive and negative pairs" % name)
        spec = build_spec(config, self.builder)
        train_inputs = self.builder.transform(self.train.raw)
        validation_inputs = self.builder.transform(self.validation.raw)
        train_labels = self.train.labels
        train_eval_weights = self.train.eval_weights
        validation_labels = self.validation.labels
        prior = float(np.clip(train_labels.mean(), 1e-3, 1.0 - 1e-3))
        output_bias = float(np.log(prior / (1.0 - prior)))
        runs = [SeedRun(seed, spec, output_bias, config) for seed in config.seeds]
        ensemble = EnsembleModel(spec, [run.network for run in runs])
        if self.monitor is not None:
            self.monitor.record("baseline", 0, ensemble)
        seed_rows = []
        ensemble_rows = []
        epochs_run = 0
        for epoch in range(1, config.max_epochs + 1):
            active = [run for run in runs if run.active]
            if not active:
                break
            epochs_run = epoch
            for run in active:
                running_loss = self._train_epoch(run)
                self._refresh_logits(run, train_inputs, validation_inputs)
                row = {"seed": run.seed, "epoch": epoch, "train_running_loss": running_loss}
                row.update(epoch_metrics(train_labels, run.train_logits, "train", train_eval_weights))
                row.update(epoch_metrics(validation_labels, run.validation_logits, "val"))
                row["val_minus_train_loss"] = row["val_loss"] - row["train_loss"]
                row["train_minus_val_roc_auc"] = row["train_roc_auc"] - row["val_roc_auc"]
                row["is_best"] = bool(run.update_best(epoch, row["val_pr_auc"], row["val_loss"]))
                if run.bad_epochs >= config.patience:
                    run.active = False
                    run.stopped_epoch = epoch
                    run.restore_best()
                    self._refresh_logits(run, train_inputs, validation_inputs)
                row["active_after_epoch"] = bool(run.active)
                seed_rows.append(row)
            train_mean = np.mean([run.train_logits for run in runs], axis=0)
            validation_mean = np.mean([run.validation_logits for run in runs], axis=0)
            ensemble_row = {"epoch": epoch, "stage": "epoch", "active_seeds": int(sum(run.active for run in runs))}
            ensemble_row.update(epoch_metrics(train_labels, train_mean, "train", train_eval_weights))
            ensemble_row.update(epoch_metrics(validation_labels, validation_mean, "val"))
            ensemble_row["val_minus_train_loss"] = ensemble_row["val_loss"] - ensemble_row["train_loss"]
            ensemble_row["train_minus_val_roc_auc"] = ensemble_row["train_roc_auc"] - ensemble_row["val_roc_auc"]
            ensemble_rows.append(ensemble_row)
            self.log(
                "epoch %02d | active %d | train_loss %.4f val_loss %.4f | val_pr_auc %.4f val_roc_auc %.4f val_acc %.4f"
                % (
                    epoch,
                    ensemble_row["active_seeds"],
                    ensemble_row["train_loss"],
                    ensemble_row["val_loss"],
                    ensemble_row["val_pr_auc"],
                    ensemble_row["val_roc_auc"],
                    ensemble_row["val_accuracy"],
                )
            )
            if self.monitor is not None and epoch in self.monitor_epochs:
                self.monitor.record("epoch_%d" % epoch, epoch, ensemble)
        for run in runs:
            run.restore_best()
            self._refresh_logits(run, train_inputs, validation_inputs)
        train_mean = np.mean([run.train_logits for run in runs], axis=0)
        validation_mean = np.mean([run.validation_logits for run in runs], axis=0)
        final_row = {"epoch": epochs_run, "stage": "final", "active_seeds": 0}
        final_row.update(epoch_metrics(train_labels, train_mean, "train", train_eval_weights))
        final_row.update(epoch_metrics(validation_labels, validation_mean, "val"))
        final_row["val_minus_train_loss"] = final_row["val_loss"] - final_row["train_loss"]
        final_row["train_minus_val_roc_auc"] = final_row["train_roc_auc"] - final_row["val_roc_auc"]
        ensemble_rows.append(final_row)
        if self.monitor is not None:
            self.monitor.record("final", epochs_run, ensemble)
        summary = {
            "epochs_run": int(epochs_run),
            "seeds": [int(run.seed) for run in runs],
            "best_epochs": {str(run.seed): int(run.best_epoch) for run in runs},
            "stopped_epochs": {str(run.seed): (None if run.stopped_epoch is None else int(run.stopped_epoch)) for run in runs},
            "best_validation_pr_auc": {str(run.seed): float(run.best_pr_auc) for run in runs},
            "final_ensemble": {key: value for key, value in final_row.items() if key not in ("epoch", "stage", "active_seeds")},
            "parameters_per_member": int(runs[0].network.parameter_count()),
            "members": len(runs),
            "seconds": float(time.time() - started),
        }
        return TrainResult(model=ensemble, seed_history=seed_rows, ensemble_history=ensemble_rows, summary=summary)
