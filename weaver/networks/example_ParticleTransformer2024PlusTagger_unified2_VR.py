"""GloParT with jet radius in particle embeddings, pair features and the FC head.

Use `-o use_radius_embedding False` for checkpoints trained with R only in the FC head.
Set reg_kw['max_abs_mass_factor'] to None to reproduce the unmasked hybrid loss.
"""

import math
import os
import time
from itertools import islice
from types import SimpleNamespace

import tqdm

import torch
import torch.distributed as dist
from torch import nn

from utils.import_tools import import_module
from utils.logger import _logger

_baseline = import_module(os.path.join(os.path.dirname(__file__),
                                     'example_ParticleTransformer2024PlusTagger_unified2.py'), 'GloParTBaseVR')
get_save_fn = _baseline.get_save_fn


class MaskedMassLoss(nn.Module):
    """Keep classification on every jet and mask both mass ratios together."""

    def __init__(self, hybrid, limit):
        super().__init__()
        self.hybrid = hybrid
        self.limit = float(limit)
        if not math.isfinite(self.limit) or self.limit <= 0:
            raise ValueError('max_abs_mass_factor must be finite and positive, or None')

    def forward(self, input_cls, input_reg, target_cls, target_reg):
        # Both ratios share fj_mass. A failed comparison also rejects NaN and +/-inf.
        bad = ~(target_reg.abs() <= self.limit).all(dim=1, keepdim=True)
        masked = bad.sum()
        # Zero both sides before log-cosh, including the class residuals. This
        # preserves the original batch denominator and DDP graph even if all
        # jets on a rank are masked. Never evaluate log-cosh on invalid labels.
        loss, monitor = self.hybrid(input_cls, input_reg.masked_fill(bad, 0),
                                    target_cls, target_reg.masked_fill(bad, 0))
        monitor['reg_masked'] = masked
        return loss, monitor


def get_loss(data_config, **kwargs):
    loss = _baseline.get_loss(data_config, **kwargs)
    if not isinstance(loss, (_baseline.ComposedHybridLoss, _baseline.HybridLoss)):
        return loss
    if tuple(data_config.label_names[1:]) != ('target_res_mass_factor', 'target_parts_mass_factor'):
        return loss
    limit = kwargs.get('reg_kw', {}).get('max_abs_mass_factor', 1.e4)
    if limit is None:
        return loss
    _logger.info('VR mass regression requires both target magnitudes <= %g', limit)
    return MaskedMassLoss(loss, limit)


def _progress(loader, steps, desc):
    main = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
    fmt = '{desc}: {n_fmt}it/{total_fmt}it [{elapsed}, {rate_fmt}{postfix}]'
    return tqdm.tqdm(loader, total=steps, desc=desc, disable=not main,
                     bar_format=fmt if steps is not None else None)


def get_train_fn(data_config, **kwargs):
    if kwargs.get('finetune_kw') is not None:
        return _baseline.get_train_fn(data_config, **kwargs)
    return train_hybrid


def train_hybrid(model, loss_func, opt, scheduler, train_loader, dev, epoch,
                 steps_per_epoch=None, grad_scaler=None, train_loss=None, tb_helper=None):
    # The shared loop breaks before tqdm counts the last batch. Bound its iterator
    # instead so it finishes at N/N without fetching an extra batch.
    def training_progress(loader):
        batches = islice(loader, steps_per_epoch) if steps_per_epoch is not None else loader
        return _progress(batches, steps_per_epoch, 'Training')

    masked = torch.zeros((), device=dev, dtype=torch.long)
    seen = 0

    def training_loss(logits, predictions, truth, targets):
        nonlocal seen
        loss, monitor = loss_func(logits, predictions, truth, targets)
        seen += truth.shape[0]
        if 'reg_masked' in monitor:
            masked.add_(monitor['reg_masked'])
        return loss, monitor

    # GloParTBaseVR is a private module instance. Leave the global tqdm untouched.
    original = _baseline.tqdm
    _baseline.tqdm = SimpleNamespace(tqdm=training_progress)
    try:
        result = _baseline.train_hybrid(
            model, training_loss, opt, scheduler, train_loader, dev, epoch,
            grad_scaler=grad_scaler, train_loss=train_loss, tb_helper=tb_helper)
    finally:
        _baseline.tqdm = original
    if isinstance(loss_func, MaskedMassLoss):
        count = masked.item()
        _logger.info('Train jets excluded from regression (local rank): %d/%d', count, seen)
        if tb_helper:
            tb_helper.write_scalars([('RegMasked/train (epoch)', count, epoch)])
    return result


def get_evaluate_fn(data_config, **kwargs):
    if kwargs.get('finetune_kw') is not None:
        return _baseline.get_evaluate_fn(data_config, **kwargs)
    return evaluate_hybrid


def _physical_radius(radius, params):
    if params['center'] is None:
        return radius
    return radius / params['scale'] + params['center']


def _ak8_mask(inputs, observers, data_config, dev):
    """Identify physical R=0.8 even when observers are omitted during validation."""
    if 'fj_jetR' in observers:
        radius = observers['fj_jetR'].to(dev).reshape(-1)
    else:
        column = data_config.input_dicts['jet_features'].index('fj_jetR')
        radius = inputs[data_config.input_names.index('jet_features')][:, column].reshape(-1)
        radius = _physical_radius(radius, data_config.preprocess_params['fj_jetR'])
    return torch.isclose(radius, radius.new_tensor(0.8), rtol=0, atol=1e-5)


def evaluate_hybrid(model, test_loader, dev, epoch, for_training=True, loss_func=None,
                    steps_per_epoch=None, tb_helper=None, **kwargs):
    """Reduce validation statistics across ranks; keep baseline inference/export."""
    if not for_training:
        return _baseline.evaluate_hybrid(
            model, test_loader, dev, epoch, for_training=False, loss_func=loss_func,
            steps_per_epoch=steps_per_epoch, tb_helper=tb_helper, **kwargs)
    if loss_func is None:
        raise ValueError('VR validation requires the hybrid loss')
    model.eval()
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    wrapped = isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel))
    raw_model = model.module if wrapped else model
    # Evaluation needs no gradient synchronization. Avoid DDP buffer broadcasts so
    # ranks with unequal numbers of validation batches can all reach the reduction.
    eval_model = raw_model if isinstance(model, nn.parallel.DistributedDataParallel) else model
    config = test_loader.dataset.config
    n_cls = raw_model.num_cls_nodes
    n_reg = len(config.label_names) - 1
    legacy_classes = min(374, n_cls)
    loss_names = ['total', 'cls', 'reg', 'reg_split', 'reg_unifd'] + [f'reg_{i}' for i in range(n_reg)]
    # Counts, loss sums/presence, global class counts and AK8 class counts/correct.
    loss_start = 8
    presence_start = loss_start + len(loss_names)
    class_start = presence_start + len(loss_names)
    ak8_class_start = class_start + n_cls
    ak8_correct_start = ak8_class_start + n_cls
    totals = torch.zeros(ak8_correct_start + n_cls, dtype=torch.float64, device=dev)
    started = time.monotonic()
    num_batches = 0
    with torch.no_grad(), _progress(None, steps_per_epoch, 'Validation') as progress:
        for X, y, Z in test_loader:
            inputs = [X[name].to(dev) for name in config.input_names]
            truth = y['truth_label'].long().to(dev)
            size = truth.shape[0]
            if size == 0:
                continue
            target_reg = torch.stack([y[name].float().to(dev) for name in config.label_names[1:]], dim=1) if n_reg else None
            output = eval_model(*inputs)
            logits, predictions_reg = output[:, :n_cls].float(), output[:, n_cls:].float()
            loss, monitor = loss_func(logits, predictions_reg, truth, target_reg)
            correct = logits.argmax(dim=1) == truth
            ak8 = _ak8_mask(inputs, Z, config, dev)
            legacy = ak8 & (truth < legacy_classes)
            legacy_correct = (logits[:, :legacy_classes].argmax(dim=1) == truth) & legacy
            batch_correct = correct.sum()
            totals[0] += size
            totals[1] += batch_correct
            totals[2] += ak8.sum()
            totals[3] += (correct & ak8).sum()
            totals[4] += legacy.sum()
            totals[5] += legacy_correct.sum()
            totals[6] += 1
            totals[7] += monitor.get('reg_masked', 0)
            values = dict(monitor, total=loss.item())
            totals[loss_start:presence_start] += torch.tensor(
                [float(values.get(name, 0)) * size for name in loss_names], dtype=torch.float64, device=dev)
            totals[presence_start:class_start] += torch.tensor(
                [int(name in values) for name in loss_names], dtype=torch.float64, device=dev)
            totals[class_start:ak8_class_start] += torch.bincount(truth, minlength=n_cls)
            totals[ak8_class_start:ak8_correct_start] += torch.bincount(truth[ak8], minlength=n_cls)
            totals[ak8_correct_start:] += torch.bincount(truth[ak8 & correct], minlength=n_cls)
            num_batches += 1
            if rank == 0:
                # Live averages use rank 0's samples. Reduce across ranks only after validation.
                seen, hits, loss_sum, batch_hits = torch.stack((
                    totals[0], totals[1], totals[loss_start], batch_correct)).tolist()
                progress.set_postfix({
                    'Loss': f'{values["cls"]:.5f}',
                    'LossReg': f'{values["reg"]:.5f}',
                    'LossTot': f'{values["total"]:.5f}',
                    'AvgLoss': f'{loss_sum / seen:.5f}',
                    'Acc': f'{batch_hits / size:.5f}',
                    'AvgAcc': f'{hits / seen:.5f}',
                }, refresh=False)
                progress.update()
                if tb_helper and tb_helper.custom_fn:
                    tb_helper.custom_fn(model_output=output, model=eval_model, epoch=epoch,
                                        i_batch=num_batches, mode='eval')
            if steps_per_epoch is not None and num_batches >= steps_per_epoch:
                break
    elapsed = torch.tensor(time.monotonic() - started, dtype=torch.float64, device=dev)
    if distributed:
        # NCCL uses these CUDA tensors; CPU/Gloo tests exercise the same reductions.
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    reduced = totals.cpu().tolist()
    count, hits, ak8_count, ak8_hits, legacy_count, legacy_hits, batches, masked = reduced[:8]
    if count == 0:
        raise RuntimeError('No selected validation jets across all ranks')
    losses = {name: reduced[loss_start + index] / count for index, name in enumerate(loss_names)
              if reduced[presence_start + index] > 0}
    ratio = lambda hits, count: hits / count if count else None
    metrics = dict(epoch=epoch, count=int(count), correct=int(hits), accuracy=hits / count,
                   losses=losses, batches=int(batches), reg_masked=int(masked),
                   ak8_count=int(ak8_count), ak8_correct=int(ak8_hits), ak8_accuracy=ratio(ak8_hits, ak8_count),
                   ak8_legacy_count=int(legacy_count), ak8_legacy_correct=int(legacy_hits),
                   ak8_legacy_accuracy=ratio(legacy_hits, legacy_count),
                   class_counts=[int(x) for x in reduced[class_start:ak8_class_start]],
                   ak8_class_counts=[int(x) for x in reduced[ak8_class_start:ak8_correct_start]],
                   ak8_class_correct=[int(x) for x in reduced[ak8_correct_start:]])
    # Every rank returns exactly the same loss to train.py's checkpoint selection.
    raw_model.validation_metrics = metrics
    if rank == 0:
        show = lambda value: 'n/a' if value is None else f'{value:.5f}'
        _logger.info('Validation (all ranks): entries=%d, AvgLoss=%.5f, AvgLossReg=%.5f, '
                     'AvgLossTot=%.5f, AvgAcc=%.5f; AK8Acc(R=0.8)=%s (n=%d), '
                     'AK8LegacyAcc(374 classes)=%s (n=%d)',
                     int(count), losses['cls'], losses['reg'], losses['total'], metrics['accuracy'],
                     show(metrics['ak8_accuracy']), int(ak8_count), show(metrics['ak8_legacy_accuracy']), int(legacy_count))
        _logger.info('Validation global throughput: %.1f entries/s', count / max(elapsed.item(), 1e-9))
        _logger.info('Validation jets excluded from regression (all ranks): %d/%d', int(masked), int(count))
        if tb_helper:
            scalars = [('Loss/eval (epoch)', losses['cls'], epoch),
                       ('LossReg/eval (epoch)', losses['reg'], epoch),
                       ('LossTot/eval (epoch)', losses['total'], epoch),
                       ('Acc/eval (epoch)', metrics['accuracy'], epoch),
                       ('Entries/eval (epoch)', count, epoch),
                       ('RegMasked/eval (epoch)', masked, epoch),
                       ('Entries/eval_ak8 (epoch)', ak8_count, epoch),
                       ('Entries/eval_ak8_legacy (epoch)', legacy_count, epoch)]
            if metrics['ak8_accuracy'] is not None:
                scalars.append(('Acc/eval_ak8 (epoch)', metrics['ak8_accuracy'], epoch))
            if metrics['ak8_legacy_accuracy'] is not None:
                scalars.append(('Acc/eval_ak8_legacy (epoch)', metrics['ak8_legacy_accuracy'], epoch))
            for name, tag in [('reg_split', 'LossRegSplit'), ('reg_unifd', 'LossRegUnifd')] + [
                    (f'reg_{i}', f'LossReg{i}') for i in range(n_reg)]:
                if name in losses:
                    scalars.append((f'{tag}/eval (epoch)', losses[name], epoch))
            tb_helper.write_scalars(scalars)
            if tb_helper.custom_fn:
                with torch.no_grad():
                    tb_helper.custom_fn(model_output=output if num_batches else None, model=eval_model,
                                        epoch=epoch, i_batch=-1, mode='eval')
    return losses['total']


class ParticleTransformerTaggerWithRadius(nn.Module):
    def __init__(self, main, fc_params, num_nodes, num_cls_nodes, eval_kw, radius_params=None):
        super().__init__()
        self.main = main
        self.radius_params = radius_params
        self.num_nodes = num_nodes
        self.num_cls_nodes = num_cls_nodes
        self.eval_kw = eval_kw
        self.for_inference = main.part.for_inference
        dim = main.part.norm.normalized_shape[0] + 1
        layers = []
        for out_dim, drop in fc_params:
            layers.append(nn.Sequential(nn.Linear(dim, out_dim), nn.ReLU(), nn.Dropout(drop)))
            dim = out_dim
        layers.append(nn.Linear(dim, num_nodes))
        self.fc = nn.Sequential(*layers)

    def no_weight_decay(self):
        return {'main.' + name for name in self.main.no_weight_decay()}

    def forward(self, *args):
        if len(args) != 10:
            raise ValueError('VR GloParT expects nine particle inputs followed by jet_features (R)')
        radius = args[9].flatten(start_dim=1)
        if self.radius_params is None:
            embedding = self.main(*args[:9])
        else:
            # Add the standardized R before trimming so the new channel follows
            # the same particle permutation and padding mask as every other feature.
            particles = list(args[:9])
            for i in (0, 3, 6):
                masked_radius = radius.unsqueeze(-1) * particles[i + 2]
                particles[i] = torch.cat((particles[i], masked_radius), dim=1)
            # AK8 has standardized R=0. Only the physical radius is a divisor.
            jet_radius = _physical_radius(radius, self.radius_params).clamp_min(1e-6)
            embedding = self.main(*particles, jet_radius=jet_radius)
        with torch.autocast('cuda', enabled=self.main.use_amp):
            output = self.fc(torch.cat([embedding, radius], dim=1))
            if self.for_inference:
                cls, reg = output.split([self.num_cls_nodes, self.num_nodes - self.num_cls_nodes], dim=1)
                output = torch.cat([torch.softmax(cls, dim=1), reg], dim=1)
        return output


def get_model(data_config, **kwargs):
    names = ('cpf_features', 'cpf_vectors', 'cpf_mask', 'npf_features', 'npf_vectors', 'npf_mask',
             'sv_features', 'sv_vectors', 'sv_mask', 'jet_features')
    if tuple(data_config.input_names) != names or tuple(data_config.input_dicts['jet_features']) != ('fj_jetR',):
        raise ValueError('VR YAML must contain the nine particle groups followed by one R feature')
    if kwargs.get('finetune_kw') is not None:
        raise ValueError('Use the VR hybrid training entrypoint without finetune_kw')
    num_cls = kwargs.pop('num_cls_nodes', data_config.options['labels']['num_classes'])
    reg_kw = kwargs.get('reg_kw', {})
    n_targets = len(data_config.label_names) - 1
    split = reg_kw.get('composed_split_reg')
    n_reg = n_targets + num_cls * sum(split) if split is not None else (
        n_targets * num_cls if reg_kw.get('split_reg', False) else n_targets)
    num_nodes = kwargs.pop('num_nodes', num_cls + n_reg)
    if num_cls != data_config.options['labels']['num_classes'] or num_nodes != num_cls + n_reg:
        raise ValueError('Output dimensions disagree with the YAML classes/regression layout')
    fc_params = kwargs.pop('fc_params', [(2048, 0.1)])
    eval_kw = dict(kwargs.get('eval_kw') or {})
    radius_params = None
    if kwargs.pop('use_radius_embedding', True):
        radius_params = data_config.preprocess_params['fj_jetR']
        kwargs['input_dims'] = tuple(len(data_config.input_dicts[k]) + 1 for k in names[:9:3])
        kwargs['use_pair_radius'] = True
    main, _ = _baseline.get_model(data_config, num_nodes=num_nodes, num_cls_nodes=num_cls,
                                 fc_params=None, **kwargs)
    model = ParticleTransformerTaggerWithRadius(main, fc_params, num_nodes, num_cls, eval_kw, radius_params)
    _logger.info('VR GloParT: %d classification and %d regression outputs', num_cls, n_reg)
    info = {
        'input_names': list(names),
        'input_shapes': {k: (1,) + s[1:] for k, s in data_config.input_shapes.items()},
        'output_names': ['output'],
        'dynamic_axes': {k: {0: 'N', **({2: 'n_' + k.split('_')[0]} if k != 'jet_features' else {})}
                         for k in names},
    }
    info['dynamic_axes']['output'] = {0: 'N'}
    return model, info
