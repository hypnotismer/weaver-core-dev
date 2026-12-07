import os
import copy
from collections import defaultdict, Counter

import awkward as ak
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
import time

import sklearn.metrics as m
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.use('Agg')

from utils.logger import _logger
from utils.nn.tools import (
    _concat,
    AllGather,
)
from utils.import_tools import import_module


base = import_module(
    os.path.join(os.path.dirname(__file__), 'example_Sophon_CLIP_nocontqcd_dev.py'),
    'SophonCLIPNoContQCD',
)

TEACHER_PATH = '/afs/ihep.ac.cn/users/k/kouzx/mlgpu/weaver-core/weaver/model/Sophon_official_IHEP_2048_3e-3_more_epoch_1/net_epoch-158_state.pt'


class ParticleTransformerSophonCLIPDistillQCDWrapper(base.ParticleTransformerSophonCLIPWrapper):
    def __init__(self, **kwargs) -> None:
        teacher_kw = copy.deepcopy(kwargs)
        clip_kw = copy.deepcopy(kwargs.get('clip_kw', {}))

        self.distill_teacher_path = clip_kw.get('distill_teacher_path', TEACHER_PATH)
        self.distill_qcd_start = int(clip_kw.get('distill_qcd_start', 161))
        self.distill_enable = (
            float(clip_kw.get('distill_qcd_abs_cls_weight', 1.0)) != 0.
            or float(clip_kw.get('distill_qcd_abs_enc_weight', 0.2)) != 0.
            or float(clip_kw.get('distill_boundary_cls_weight', 0.5)) != 0.
            or float(clip_kw.get('distill_boundary_enc_weight', 0.1)) != 0.
        )

        super().__init__(**kwargs)

        teacher_kw.pop('gen_model_kw', None)
        teacher_kw.pop('clip_kw', None)
        teacher_kw['fc_params'] = None
        teacher_kw['num_cls_tokens'] = 1
        teacher_kw.pop('dual_cls_blocks', None)
        teacher_kw.pop('eval_kw', None)
        teacher_kw.pop('label_cls_nodes', None)
        teacher_kw.pop('label_stored', None)

        self.teacher_mod = base.ParticleTransformer_dual_cls(**teacher_kw)
        self._load_teacher_mod(self.distill_teacher_path)
        self.teacher_mod.eval()
        for p in self.teacher_mod.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.teacher_mod.eval()
        return self

    def _load_teacher_mod(self, path):
        teacher_state = {}
        state = torch.load(path, map_location='cpu')
        for key, value in state.items():
            if key.startswith('module.'):
                key = key[len('module.'):]
            if not key.startswith('mod.'):
                continue
            key = key[len('mod.'):]
            if key.startswith('fc.'):
                continue
            teacher_state[key] = value

        missing, unexpected = self.teacher_mod.load_state_dict(teacher_state, strict=False)
        _logger.info(
            'Loaded QCD distillation teacher from %s\n ... Missing: %s\n ... Unexpected: %s',
            path, missing, unexpected,
        )

    @staticmethod
    def _masked_mean(x, padding_mask):
        valid = (~padding_mask).to(dtype=x.dtype).unsqueeze(-1)
        denom = valid.sum(dim=1).clamp_min(1.)
        return (x * valid).sum(dim=1) / denom

    @staticmethod
    def _main_aggregate(mod, x_enc, padding_mask):
        if getattr(mod, 'dual_cls_blocks', False) and (mod.cls_blocks is not None):
            with torch.autocast('cuda', enabled=mod.use_amp):
                cls_token = mod.cls_token.expand(x_enc.size(0), -1, -1)[:, 0:1, :]
                for block in mod.cls_blocks:
                    cls_token = block(x_enc, x_cls=cls_token, padding_mask=padding_mask)
                return mod.norm(cls_token.squeeze(1))
        return mod._forward_aggregator(x_enc, padding_mask)

    def _distill_outputs(self, features, lorentz_vectors, mask, labels):
        sig_idx = torch.where(labels.lt(self.distill_qcd_start))[0]
        qcd_idx = torch.where(labels.ge(self.distill_qcd_start))[0]

        x_enc, padding_mask = self.mod._forward_encoder(features, v=lorentz_vectors, mask=mask)
        x_cls = self._main_aggregate(self.mod, x_enc, padding_mask)
        x_pool = self._masked_mean(x_enc, padding_mask)

        with torch.no_grad():
            x_enc_teacher, padding_mask_teacher = self.teacher_mod._forward_encoder(
                features, v=lorentz_vectors, mask=mask,
            )
            x_cls_teacher = self._main_aggregate(self.teacher_mod, x_enc_teacher, padding_mask_teacher)
            x_pool_teacher = self._masked_mean(x_enc_teacher, padding_mask_teacher)

        return (
            x_cls[sig_idx], x_cls[qcd_idx],
            x_cls_teacher[sig_idx].detach(), x_cls_teacher[qcd_idx].detach(),
            x_pool[sig_idx], x_pool[qcd_idx],
            x_pool_teacher[sig_idx].detach(), x_pool_teacher[qcd_idx].detach(),
        )

    def forward(self, *args):
        output = super().forward(*args)
        labels = None
        distill = None

        if len(args) == 9 and torch.is_tensor(args[-1]):
            labels = args[-1]

        if self.distill_enable and labels is not None and self.clip_mode in ['clip-only', 'clip-with-cls', 'clip-with-gencls']:
            _, features, lorentz_vectors, mask = args[:4]
            distill = self._distill_outputs(features, lorentz_vectors, mask, labels)

        return output[0], output[1], output[2], distill


class CLIPDistillQCDLoss(torch.nn.Module):
    def __init__(
            self, clip_mode=None, beta=1., alpha=1., cont_norm='by_total', cont_min_n=2,
            distill_qcd_abs_cls_weight=1., distill_qcd_abs_enc_weight=0.2,
            distill_boundary_cls_weight=0.5, distill_boundary_enc_weight=0.1,
            distill_margin=0.):
        super().__init__()
        self.clip_mode = clip_mode
        self.beta = beta
        self.alpha = alpha
        self.cont_norm = cont_norm
        self.cont_min_n = int(cont_min_n)
        self.cont_norm_ref_n = None
        self.distill_qcd_abs_cls_weight = float(distill_qcd_abs_cls_weight)
        self.distill_qcd_abs_enc_weight = float(distill_qcd_abs_enc_weight)
        self.distill_boundary_cls_weight = float(distill_boundary_cls_weight)
        self.distill_boundary_enc_weight = float(distill_boundary_enc_weight)
        self.distill_margin = float(distill_margin)
        if clip_mode in ['clip-only', 'clip-with-cls', 'clip-with-gencls']:
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    @staticmethod
    def _absolute_distill(student, teacher):
        if student is None or teacher is None or student.numel() == 0:
            device = student.device if student is not None else teacher.device
            return torch.tensor(0., device=device)
        student = F.normalize(student.float(), p=2, dim=-1)
        teacher = F.normalize(teacher.float(), p=2, dim=-1)
        return (1. - F.cosine_similarity(student, teacher, dim=-1)).mean()

    @staticmethod
    def _boundary_distill(sig_student, qcd_student, sig_teacher, qcd_teacher, margin=0.):
        if (
                sig_student is None or qcd_student is None
                or sig_student.numel() == 0 or qcd_student.numel() == 0):
            device = sig_student.device if sig_student is not None else qcd_student.device
            return torch.tensor(0., device=device)
        sig_student = F.normalize(sig_student.float(), p=2, dim=-1)
        qcd_student = F.normalize(qcd_student.float(), p=2, dim=-1)
        sig_teacher = F.normalize(sig_teacher.float(), p=2, dim=-1)
        qcd_teacher = F.normalize(qcd_teacher.float(), p=2, dim=-1)
        sim_student = sig_student @ qcd_student.t()
        sim_teacher = sig_teacher @ qcd_teacher.t()
        return F.relu(sim_student - sim_teacher - margin).mean()

    def _distill_losses(self, distill, device):
        if distill is None:
            zero = torch.tensor(0., device=device)
            return zero, zero, zero, zero
        (
            x_cls_sig, x_cls_qcd, x_cls_teacher_sig, x_cls_teacher_qcd,
            x_pool_sig, x_pool_qcd, x_pool_teacher_sig, x_pool_teacher_qcd,
        ) = distill
        loss_qcd_abs_cls = self._absolute_distill(x_cls_qcd, x_cls_teacher_qcd)
        loss_qcd_abs_enc = self._absolute_distill(x_pool_qcd, x_pool_teacher_qcd)
        loss_boundary_cls = self._boundary_distill(
            x_cls_sig, x_cls_qcd, x_cls_teacher_sig, x_cls_teacher_qcd,
            margin=self.distill_margin,
        )
        loss_boundary_enc = self._boundary_distill(
            x_pool_sig, x_pool_qcd, x_pool_teacher_sig, x_pool_teacher_qcd,
            margin=self.distill_margin,
        )
        return loss_qcd_abs_cls, loss_qcd_abs_enc, loss_boundary_cls, loss_boundary_enc

    def forward(self, logits, x_mod, x_gen, labels, distill=None):
        if logits is not None:
            loss_cls = F.cross_entropy(logits, labels)
        else:
            loss_cls = torch.tensor(0., device=labels.device)

        if x_mod is not None:
            n_eff = int(x_mod.size(0))
            if n_eff < self.cont_min_n:
                loss_cont = torch.tensor(0., device=labels.device)
            else:
                x_mod = F.normalize(x_mod.float(), p=2, dim=-1)
                x_gen = F.normalize(x_gen.float(), p=2, dim=-1)
                logit_scale = self.logit_scale.float().exp().clamp(max=100.0)
                logits_cont_2d = logit_scale * (x_mod @ x_gen.t())
                logits_cont_2d_t = logits_cont_2d.t()
                indices = torch.arange(x_mod.size(0), device=x_mod.device)
                loss_cont = F.cross_entropy(logits_cont_2d, indices) + F.cross_entropy(logits_cont_2d_t, indices)

                if self.cont_norm == 'by_total':
                    n_total = int(labels.size(0))
                    if n_total > 0:
                        loss_cont = loss_cont * (float(n_eff) / float(n_total))
                elif self.cont_norm == 'by_fixed':
                    ref = self.cont_norm_ref_n if self.cont_norm_ref_n is not None else int(labels.size(0))
                    if ref and ref > 0:
                        loss_cont = loss_cont * (float(n_eff) / float(ref))
        else:
            loss_cont = torch.tensor(0., device=labels.device)

        loss_qcd_abs_cls, loss_qcd_abs_enc, loss_boundary_cls, loss_boundary_enc = self._distill_losses(distill, labels.device)
        loss = (
            self.beta * loss_cls
            + self.alpha * loss_cont
            + self.distill_qcd_abs_cls_weight * loss_qcd_abs_cls
            + self.distill_qcd_abs_enc_weight * loss_qcd_abs_enc
            + self.distill_boundary_cls_weight * loss_boundary_cls
            + self.distill_boundary_enc_weight * loss_boundary_enc
        )
        return loss, loss_cls, loss_cont, loss_qcd_abs_cls, loss_qcd_abs_enc, loss_boundary_cls, loss_boundary_enc


def get_model(data_config, **kwargs):
    cfg = dict(
        input_dim=len(data_config.input_dicts.get('pf_features', [])),
        num_classes=None,
        pair_input_dim=4,
        use_pre_activation_pair=True,
        embed_dims=[128, 512, 128],
        pair_embed_dims=[64, 64, 64],
        num_heads=8,
        num_layers=8,
        num_cls_layers=2,
        block_params=None,
        cls_block_params={'dropout': 0, 'attn_dropout': 0, 'activation_dropout': 0},
        fc_params=[],
        activation='gelu',
        trim=True,
        for_inference=False,
        use_amp=False,
        gen_model_kw=dict(),
        clip_kw=dict()
    )
    cfg['gen_model_kw'].update(
        input_dim=len(data_config.input_dicts.get('gen_features', [])),
        num_classes=None,
        pair_input_dim=4,
        use_pre_activation_pair=True,
        embed_dims=[64, 64, 64],
        pair_embed_dims=[32, 32, 32],
        num_heads=4,
        num_layers=4,
        num_cls_layers=2,
        block_params=None,
        cls_block_params={'dropout': 0, 'attn_dropout': 0, 'activation_dropout': 0},
        fc_params=None,
        activation='gelu',
        trim=True,
        for_inference=False,
    )
    cfg['clip_kw'].update(
        mode='clip-only',
        proj_dim=128,
        share_token=False,
        dual_cls_blocks=False,
        enlarge=False,
        gen_enlarge=True,
        exclude=[],
        main_cont_fc_parmas=[],
        gen_cont_fc_parmas=[],
        cont_norm='by_total',
        cont_min_n=2,
        distill_teacher_path=TEACHER_PATH,
        distill_qcd_start=161,
        distill_qcd_abs_cls_weight=1.,
        distill_qcd_abs_enc_weight=0.2,
        distill_boundary_cls_weight=0.5,
        distill_boundary_enc_weight=0.1,
        distill_margin=0.,
        init_path=None,
        init_opts=dict(),
        beta=1.,
        alpha=1.,
    )

    for k, v in kwargs.pop('gen_model_kw', dict()).items():
        assert k in cfg['gen_model_kw'], 'Invalid key %s in "gen_model_kw"' % k
        cfg['gen_model_kw'][k] = v
    for k, v in kwargs.pop('clip_kw', dict()).items():
        assert k in cfg['clip_kw'], 'Invalid key %s in "clip_kw"' % k
        cfg['clip_kw'][k] = v
    for k, v in kwargs.items():
        assert k in cfg, 'Invalid key %s' % k
        cfg[k] = v

    if cfg['clip_kw']['mode'] == 'clip-with-cls' and (not cfg['clip_kw']['share_token']):
        cfg['clip_kw']['dual_cls_blocks'] = cfg['clip_kw'].get('dual_cls_blocks', True)

    _logger.info('Model config: %s' % str(cfg))
    eval_kw = cfg.pop('eval_kw', dict())
    cfg.pop('label_cls_nodes', None)
    cfg.pop('label_stored', None)

    model = ParticleTransformerSophonCLIPDistillQCDWrapper(**cfg)
    model.eval_kw = eval_kw

    model_info = {
        'input_names': list(data_config.input_names),
        'input_shapes': {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
        'output_names': ['softmax'],
        'dynamic_axes': {**{k: {0: 'N', 2: 'n_' + k.split('_')[0]} for k in data_config.input_names}, **{'softmax': {0: 'N'}}},
    }
    return model, model_info


def get_loss(data_config, **kwargs):
    clip_kw = kwargs.get('clip_kw')
    return CLIPDistillQCDLoss(
        clip_mode=clip_kw['mode'],
        beta=clip_kw['beta'],
        alpha=clip_kw['alpha'],
        cont_norm=clip_kw.get('cont_norm', 'by_total'),
        cont_min_n=clip_kw.get('cont_min_n', 2),
        distill_qcd_abs_cls_weight=clip_kw.get('distill_qcd_abs_cls_weight', 1.),
        distill_qcd_abs_enc_weight=clip_kw.get('distill_qcd_abs_enc_weight', 1.),
        distill_boundary_cls_weight=clip_kw.get('distill_boundary_cls_weight', 1.),
        distill_boundary_enc_weight=clip_kw.get('distill_boundary_enc_weight', 1.),
        distill_margin=clip_kw.get('distill_margin', 0.),
    )


def get_train_fn(data_config, **kwargs):
    return train_classification_sophon_clip


def get_evaluate_fn(data_config, **kwargs):
    return evaluate_classification_sophon_clip


def get_save_fn(data_config, **kwargs):
    return base.save_classification_sophon_clip


def _run_model(model, inputs, label):
    model_ref = model.module if isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)) else model
    use_label_in_forward = getattr(model_ref, 'clip_mode', None) in ['clip-only', 'clip-with-cls', 'clip-with-gencls']
    if use_label_in_forward:
        return model(*inputs, label)
    logits, x_mod, x_gen = model(*inputs)
    return logits, x_mod, x_gen, None


def train_classification_sophon_clip(
        model, loss_func, opt, scheduler, train_loader, dev, epoch, steps_per_epoch=None, grad_scaler=None,
        tb_helper=None, extra_args=None):
    model.train()
    data_config = train_loader.dataset.config

    label_counter = Counter()
    total_loss = 0
    total_loss_cls = 0
    total_loss_cont = 0
    total_loss_qcd_abs_cls = 0
    total_loss_qcd_abs_enc = 0
    total_loss_boundary_cls = 0
    total_loss_boundary_enc = 0
    num_batches = 0
    total_correct = 0
    entry_count = 0
    count = 0
    start_time = time.time()
    with tqdm.tqdm(train_loader) as tq:
        for X, y, _ in tq:
            inputs = [X[k].to(dev) for k in data_config.input_names]
            label = y[data_config.label_names[0]].long().to(dev)
            entry_count += label.shape[0]
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=grad_scaler is not None):
                logits, x_mod, x_gen, distill = _run_model(model, inputs, label)
                loss, loss_cls, loss_cont, loss_qcd_abs_cls, loss_qcd_abs_enc, loss_boundary_cls, loss_boundary_enc = loss_func(
                    logits, x_mod, x_gen, label, distill,
                )
            if grad_scaler is None:
                loss.backward()
                opt.step()
            else:
                grad_scaler.scale(loss).backward()
                grad_scaler.step(opt)
                grad_scaler.update()

            if scheduler and getattr(scheduler, '_update_per_step', False):
                scheduler.step()

            loss = loss.item()
            loss_cls = loss_cls.item()
            loss_cont = loss_cont.item()
            loss_qcd_abs_cls = loss_qcd_abs_cls.item()
            loss_qcd_abs_enc = loss_qcd_abs_enc.item()
            loss_boundary_cls = loss_boundary_cls.item()
            loss_boundary_enc = loss_boundary_enc.item()

            num_examples = label.shape[0]
            label_counter.update(label.numpy(force=True))
            num_batches += 1
            count += num_examples
            total_loss += loss
            total_loss_cls += loss_cls
            total_loss_cont += loss_cont
            total_loss_qcd_abs_cls += loss_qcd_abs_cls
            total_loss_qcd_abs_enc += loss_qcd_abs_enc
            total_loss_boundary_cls += loss_boundary_cls
            total_loss_boundary_enc += loss_boundary_enc
            tq_dict = {
                'lr': '%.2e' % scheduler.get_last_lr()[0] if scheduler else opt.defaults['lr'],
                'LossCls': '%.5f' % loss_cls,
                'LossCont': '%.5f' % loss_cont,
                'LossQcdAbsCls': '%.5f' % loss_qcd_abs_cls,
                'LossQcdAbsEnc': '%.5f' % loss_qcd_abs_enc,
                'LossBndCls': '%.5f' % loss_boundary_cls,
                'LossBndEnc': '%.5f' % loss_boundary_enc,
                'Loss': '%.5f' % loss,
                'AvgLoss': '%.5f' % (total_loss / num_batches),
            }

            if logits is not None:
                _, preds = logits.max(1)
                correct = (preds == label).sum().item()
                total_correct += correct
                tq_dict.update({
                    'Acc': '%.5f' % (correct / num_examples),
                    'AvgAcc': '%.5f' % (total_correct / count),
                })

            tq.set_postfix(tq_dict)
            if steps_per_epoch is not None and num_batches >= steps_per_epoch:
                break

    time_diff = time.time() - start_time
    _logger.info('Processed %d entries in total (avg. speed %.1f entries/s)' % (entry_count, entry_count / time_diff))
    _logger.info('Train AvgLoss: %.5f, AvgAcc: %.5f' % (total_loss / num_batches, total_correct / count))
    _logger.info('Train class distribution: \n    %s', str(sorted(label_counter.items())))
    _logger.info('Max CUDA memory: %.1f MB' % (torch.cuda.max_memory_allocated(dev) / 1024.**2,))

    if tb_helper:
        tb_helper.write_scalars([
            ("Loss/train (epoch)", total_loss / num_batches, epoch),
            ("LossCls/train (epoch)", total_loss_cls / num_batches, epoch),
            ("LossCont/train (epoch)", total_loss_cont / num_batches, epoch),
            ("LossQcdAbsCls/train (epoch)", total_loss_qcd_abs_cls / num_batches, epoch),
            ("LossQcdAbsEnc/train (epoch)", total_loss_qcd_abs_enc / num_batches, epoch),
            ("LossBndCls/train (epoch)", total_loss_boundary_cls / num_batches, epoch),
            ("LossBndEnc/train (epoch)", total_loss_boundary_enc / num_batches, epoch),
        ])
        if logits is not None:
            tb_helper.write_scalars([
                ("Acc/train (epoch)", total_correct / count, epoch),
            ])
        tb_helper.batch_train_count += num_batches

    if scheduler and not getattr(scheduler, '_update_per_step', False):
        scheduler.step()


def evaluate_classification_sophon_clip(model, test_loader, dev, epoch, for_training=True, loss_func=None, steps_per_epoch=None,
                            eval_metrics=['roc_auc_score', 'roc_auc_score_matrix', 'confusion_matrix'],
                            tb_helper=None, extra_args=None):
    model.eval()
    data_config = test_loader.dataset.config

    label_counter = Counter()
    total_loss = 0
    total_loss_cls = 0
    total_loss_cont = 0
    total_loss_qcd_abs_cls = 0
    total_loss_qcd_abs_enc = 0
    total_loss_boundary_cls = 0
    total_loss_boundary_enc = 0
    num_batches = 0
    total_correct = 0
    entry_count = 0
    count = 0
    scores = []
    labels = defaultdict(list)
    labels_counts = []
    observers = defaultdict(list)
    start_time = time.time()
    eval_kw = model.module.eval_kw \
        if isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)) else model.eval_kw
    with torch.no_grad():
        with tqdm.tqdm(test_loader) as tq:
            for X, y, Z in tq:
                inputs = [X[k].to(dev) for k in data_config.input_names]
                label = y[data_config.label_names[0]].long().to(dev)
                entry_count += label.shape[0]
                logits, x_mod, x_gen, distill = _run_model(model, inputs, label)
                if loss_func is not None:
                    loss, loss_cls, loss_cont, loss_qcd_abs_cls, loss_qcd_abs_enc, loss_boundary_cls, loss_boundary_enc = loss_func(
                        logits, x_mod, x_gen, label, distill,
                    )
                else:
                    zero = torch.tensor(0., device=dev)
                    loss, loss_cls, loss_cont, loss_qcd_abs_cls, loss_qcd_abs_enc, loss_boundary_cls, loss_boundary_enc = (
                        zero, zero, zero, zero, zero, zero, zero
                    )

                loss = AllGather.apply(loss.unsqueeze(0)).mean().item()
                loss_cls = AllGather.apply(loss_cls.unsqueeze(0)).mean().item()
                loss_cont = AllGather.apply(loss_cont.unsqueeze(0)).mean().item()
                loss_qcd_abs_cls = AllGather.apply(loss_qcd_abs_cls.unsqueeze(0)).mean().item()
                loss_qcd_abs_enc = AllGather.apply(loss_qcd_abs_enc.unsqueeze(0)).mean().item()
                loss_boundary_cls = AllGather.apply(loss_boundary_cls.unsqueeze(0)).mean().item()
                loss_boundary_enc = AllGather.apply(loss_boundary_enc.unsqueeze(0)).mean().item()

                if logits is not None:
                    logits = AllGather.apply(logits)
                    scores.append(torch.softmax(logits.float(), dim=1).numpy(force=True))
                y = {k: AllGather.apply(v.to(dev)) for k, v in y.items()}
                label = y[data_config.label_names[0]].long().to(dev)
                for k, v in y.items():
                    labels[k].append(v.numpy(force=True))
                if not for_training:
                    for k, v in Z.items():
                        observers[k].append(v.numpy(force=True))

                num_examples = label.shape[0]
                label_counter.update(label.numpy(force=True))
                num_batches += 1
                count += num_examples
                total_loss += loss * num_examples
                total_loss_cls += loss_cls * num_examples
                total_loss_cont += loss_cont * num_examples
                total_loss_qcd_abs_cls += loss_qcd_abs_cls * num_examples
                total_loss_qcd_abs_enc += loss_qcd_abs_enc * num_examples
                total_loss_boundary_cls += loss_boundary_cls * num_examples
                total_loss_boundary_enc += loss_boundary_enc * num_examples
                tq_dict = {
                    'LossCls': '%.5f' % loss_cls,
                    'LossCont': '%.5f' % loss_cont,
                    'LossQcdAbsCls': '%.5f' % loss_qcd_abs_cls,
                    'LossQcdAbsEnc': '%.5f' % loss_qcd_abs_enc,
                    'LossBndCls': '%.5f' % loss_boundary_cls,
                    'LossBndEnc': '%.5f' % loss_boundary_enc,
                    'Loss': '%.5f' % loss,
                    'AvgLoss': '%.5f' % (total_loss / count),
                }

                if logits is not None:
                    _, preds = logits.max(1)
                    correct = (preds == label).sum().item()
                    total_correct += correct
                    tq_dict.update({
                        'Acc': '%.5f' % (correct / num_examples),
                        'AvgAcc': '%.5f' % (total_correct / count),
                    })

                tq.set_postfix(tq_dict)
                if steps_per_epoch is not None and num_batches >= steps_per_epoch:
                    break

    time_diff = time.time() - start_time
    _logger.info('Processed %d entries in total (avg. speed %.1f entries/s)' % (entry_count, entry_count / time_diff))
    _logger.info('Evaluation class distribution: \n    %s', str(sorted(label_counter.items())))

    if tb_helper:
        tb_mode = 'eval' if for_training else 'test'
        tb_helper.write_scalars([
            ("Loss/%s (epoch)" % tb_mode, total_loss / count, epoch),
            ("LossCls/%s (epoch)" % tb_mode, total_loss_cls / count, epoch),
            ("LossCont/%s (epoch)" % tb_mode, total_loss_cont / count, epoch),
            ("LossQcdAbsCls/%s (epoch)" % tb_mode, total_loss_qcd_abs_cls / count, epoch),
            ("LossQcdAbsEnc/%s (epoch)" % tb_mode, total_loss_qcd_abs_enc / count, epoch),
            ("LossBndCls/%s (epoch)" % tb_mode, total_loss_boundary_cls / count, epoch),
            ("LossBndEnc/%s (epoch)" % tb_mode, total_loss_boundary_enc / count, epoch),
        ])
        if logits is not None:
            tb_helper.write_scalars([
                ("Acc/%s (epoch)" % tb_mode, total_correct / count, epoch),
            ])

    if logits is not None:
        scores = np.concatenate(scores)
    labels = {k: _concat(v) for k, v in labels.items()}

    if tb_helper and logits is not None and for_training:
        truth_label = labels['truth_label']
        scores_dict, flag_dict = {}, {}
        roc_kwargs_default = {
            'label_inds_map': {
                'Xbb': [0],
                'Xcc': [1],
                'XYYqqqq': [63],
                'QCD': list(range(161, 188)),
            },
            'comp_list': [('Xbb', 'QCD'), ('Xcc', 'QCD'), ('Xcc', 'Xbb'), ('XYYqqqq', 'QCD')]
        }
        roc_kwargs = eval_kw.get('roc_kw', roc_kwargs_default)

        for name, inds in roc_kwargs.get('label_inds_map').items():
            flag_dict[name] = np.any([truth_label == i for i in inds], axis=0)
            scores_dict[name] = np.sum(scores[:, inds], axis=1)
            print(name, flag_dict[name].shape, scores_dict[name].shape)
        comp_list = roc_kwargs.get('comp_list')
        bkgrej = {}

        f, ax = plt.subplots(figsize=(5, 5))
        ax.plot(np.linspace(0, 1, 1000), np.linspace(0, 1, 1000), linestyle='--', color='gray', label='Random guess')
        for name_sig, name_bkg in comp_list:
            discr = scores_dict[name_sig] / (scores_dict[name_sig] + scores_dict[name_bkg])
            discr_sig, discr_bkg = discr[flag_dict[name_sig]], discr[flag_dict[name_bkg]]
            fpr, tpr, _ = m.roc_curve(
                np.concatenate([np.ones_like(discr_sig), np.zeros_like(discr_bkg)]),
                np.concatenate([discr_sig, discr_bkg])
            )
            ax.plot(tpr, fpr, label='%s vs %s (AUC=%.4f)' % (name_sig, name_bkg, m.auc(fpr, tpr)))
            bkgrej[(name_sig, name_bkg)] = np.interp(0.3, tpr, 1. / np.maximum(fpr, 1e-10))
        ax.legend()
        ax.set_xlabel('True positive rate (signal eff.)', ha='right', x=1.0)
        ax.set_ylabel('False positive rate (BKG eff.)', ha='right', y=1.0)
        ax.set_xlim(0, 1)
        ax.set_ylim(1e-4, 1)
        ax.set_yscale('log')
        tb_helper.writer.add_figure('ROC/%s/epoch%s' % (tb_mode, str(epoch).zfill(4)), f)

        for name_sig, name_bkg in comp_list:
            tb_helper.write_scalars([
                ('BkgRej_%s_vs_%s/%s (epoch)' % (name_sig, name_bkg, tb_mode), bkgrej[(name_sig, name_bkg)], epoch),
            ])

    if for_training:
        return total_correct / count
    else:
        if logits is not None:
            if len(scores) != entry_count:
                if len(labels_counts):
                    labels_counts = np.concatenate(labels_counts)
                    scores = ak.unflatten(scores, labels_counts)
                    for k, v in labels.items():
                        labels[k] = ak.unflatten(v, labels_counts)
                else:
                    assert (count % entry_count == 0)
                    scores = scores.reshape((entry_count, int(count / entry_count), -1)).transpose((1, 2))
                    for k, v in labels.items():
                        labels[k] = v.reshape((entry_count, -1))
        observers = {k: _concat(v) for k, v in observers.items()}
        return total_correct / count, scores, labels, observers
