"""Sophon++ pre-training with classification and symmetric reco/gen contrastive loss.

The reco ParticleTransformer shares its encoder between two independent class
attention branches: mod.cls_token/cls_blocks for classification and
mod.cls_token_aux/cls_blocks_aux for contrastive learning. A separate gen
ParticleTransformer supplies the paired generator representation.

Defaults match the final 188-class configuration: beta=1, alpha=0.5,
soften=0.4, 512-D projections, reco projection hidden layers
[(512, 0.1)] * 3, and gen projection hidden layers [(256, 0.1)].
The existing clip_kw spelling main_cont_fc_parmas is retained so the original
command can be used by changing only --network-config to this file.

Evaluation retains ROC monitoring and optional pre-FC CLS vector export for
mod_cls, mod_clip, and gen. dump_cls_vec_max_batches defaults to 10;
dump_and_stop defaults to True when export is enabled.
"""

import ast
import copy
import os
import time
from collections import Counter, defaultdict
from contextlib import ExitStack

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sklearn.metrics as metrics
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm

from utils.import_tools import import_module
from utils.logger import _logger
from utils.nn.tools import AllGather, _concat


ParT = import_module(
    os.path.join(os.path.dirname(__file__), '../ParticleTransformer2024Plus.py'),
    'ParT_sophonpp',
)

SOPHON_LABELS = (
    'label_X_bb label_X_cc label_X_ss label_X_qq label_X_bc label_X_cs label_X_bq label_X_cq '
    'label_X_sq label_X_gg label_X_ee label_X_mm label_X_tauhtaue label_X_tauhtaum label_X_tauhtauh '
    'label_X_YY_bbbb label_X_YY_bbcc label_X_YY_bbss label_X_YY_bbqq label_X_YY_bbgg label_X_YY_bbee '
    'label_X_YY_bbmm label_X_YY_bbtauhtaue label_X_YY_bbtauhtaum label_X_YY_bbtauhtauh '
    'label_X_YY_bbb label_X_YY_bbc label_X_YY_bbs label_X_YY_bbq label_X_YY_bbg label_X_YY_bbe '
    'label_X_YY_bbm label_X_YY_cccc label_X_YY_ccss label_X_YY_ccqq label_X_YY_ccgg label_X_YY_ccee '
    'label_X_YY_ccmm label_X_YY_cctauhtaue label_X_YY_cctauhtaum label_X_YY_cctauhtauh '
    'label_X_YY_ccb label_X_YY_ccc label_X_YY_ccs label_X_YY_ccq label_X_YY_ccg label_X_YY_cce '
    'label_X_YY_ccm label_X_YY_ssss label_X_YY_ssqq label_X_YY_ssgg label_X_YY_ssee label_X_YY_ssmm '
    'label_X_YY_sstauhtaue label_X_YY_sstauhtaum label_X_YY_sstauhtauh label_X_YY_ssb label_X_YY_ssc '
    'label_X_YY_sss label_X_YY_ssq label_X_YY_ssg label_X_YY_sse label_X_YY_ssm label_X_YY_qqqq '
    'label_X_YY_qqgg label_X_YY_qqee label_X_YY_qqmm label_X_YY_qqtauhtaue label_X_YY_qqtauhtaum '
    'label_X_YY_qqtauhtauh label_X_YY_qqb label_X_YY_qqc label_X_YY_qqs label_X_YY_qqq '
    'label_X_YY_qqg label_X_YY_qqe label_X_YY_qqm label_X_YY_gggg label_X_YY_ggee label_X_YY_ggmm '
    'label_X_YY_ggtauhtaue label_X_YY_ggtauhtaum label_X_YY_ggtauhtauh label_X_YY_ggb label_X_YY_ggc '
    'label_X_YY_ggs label_X_YY_ggq label_X_YY_ggg label_X_YY_gge label_X_YY_ggm label_X_YY_bee '
    'label_X_YY_cee label_X_YY_see label_X_YY_qee label_X_YY_gee label_X_YY_bmm label_X_YY_cmm '
    'label_X_YY_smm label_X_YY_qmm label_X_YY_gmm label_X_YY_btauhtaue label_X_YY_ctauhtaue '
    'label_X_YY_stauhtaue label_X_YY_qtauhtaue label_X_YY_gtauhtaue label_X_YY_btauhtaum '
    'label_X_YY_ctauhtaum label_X_YY_stauhtaum label_X_YY_qtauhtaum label_X_YY_gtauhtaum '
    'label_X_YY_btauhtauh label_X_YY_ctauhtauh label_X_YY_stauhtauh label_X_YY_qtauhtauh '
    'label_X_YY_gtauhtauh label_X_YY_qqqb label_X_YY_qqqc label_X_YY_qqqs label_X_YY_bbcq '
    'label_X_YY_ccbs label_X_YY_ccbq label_X_YY_ccsq label_X_YY_sscq label_X_YY_qqbc label_X_YY_qqbs '
    'label_X_YY_qqcs label_X_YY_bcsq label_X_YY_bcs label_X_YY_bcq label_X_YY_bsq label_X_YY_csq '
    'label_X_YY_bcev label_X_YY_csev label_X_YY_bqev label_X_YY_cqev label_X_YY_sqev label_X_YY_qqev '
    'label_X_YY_bcmv label_X_YY_csmv label_X_YY_bqmv label_X_YY_cqmv label_X_YY_sqmv label_X_YY_qqmv '
    'label_X_YY_bctauev label_X_YY_cstauev label_X_YY_bqtauev label_X_YY_cqtauev label_X_YY_sqtauev '
    'label_X_YY_qqtauev label_X_YY_bctaumv label_X_YY_cstaumv label_X_YY_bqtaumv label_X_YY_cqtaumv '
    'label_X_YY_sqtaumv label_X_YY_qqtaumv label_X_YY_bctauhv label_X_YY_cstauhv label_X_YY_bqtauhv '
    'label_X_YY_cqtauhv label_X_YY_sqtauhv label_X_YY_qqtauhv label_QCD_bbccss label_QCD_bbccs '
    'label_QCD_bbcc label_QCD_bbcss label_QCD_bbcs label_QCD_bbc label_QCD_bbss label_QCD_bbs '
    'label_QCD_bb label_QCD_bccss label_QCD_bccs label_QCD_bcc label_QCD_bcss label_QCD_bcs '
    'label_QCD_bc label_QCD_bss label_QCD_bs label_QCD_b label_QCD_ccss label_QCD_ccs label_QCD_cc '
    'label_QCD_css label_QCD_cs label_QCD_c label_QCD_ss label_QCD_s label_QCD_light'
).split()


def _clip_config(options=None):
    cfg = dict(
        mode='clip-with-cls',
        share_token=False,
        dual_cls_blocks=True,
        beta=1.,
        alpha=0.5,
        soften=0.4,
        proj_dim=512,
        main_cont_fc_parmas=[(512, 0.1), (512, 0.1), (512, 0.1)],
        gen_cont_fc_parmas=[(256, 0.1)],
    )
    for key, value in (options or {}).items():
        if key not in cfg:
            raise ValueError('Unsupported Sophon++ clip_kw option: %s' % key)
        cfg[key] = value
    for key, expected in (
        ('mode', 'clip-with-cls'), ('share_token', False), ('dual_cls_blocks', True),
    ):
        if cfg[key] != expected:
            raise ValueError('Sophon++ requires %s=%r' % (key, expected))
    return cfg


class ParticleTransformerDualCLS(ParT.ParticleTransformer):
    """Keep the original main/aux parameter names and initialization order."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.cls_blocks is None or self.cls_token.shape[1] != 1:
            raise ValueError('Sophon++ requires class-attention blocks and one token per branch')
        self.cls_blocks_aux = copy.deepcopy(self.cls_blocks)
        main_init = self.cls_token[:, :1].detach().clone()
        aux_init = self.cls_token[:, :1].detach().clone()
        self.cls_token = nn.Parameter(main_init)
        self.cls_token_aux = nn.Parameter(aux_init)

    def _forward_aggregator(self, x, padding_mask):
        with torch.autocast('cuda', enabled=self.use_amp):
            cls_token = self.cls_token.expand(x.size(0), -1, -1)
            cls_token_aux = self.cls_token_aux.expand(x.size(0), -1, -1)
            for block in self.cls_blocks:
                cls_token = block(x, x_cls=cls_token, padding_mask=padding_mask)
            for block in self.cls_blocks_aux:
                cls_token_aux = block(x, x_cls=cls_token_aux, padding_mask=padding_mask)
            return self.norm(cls_token.squeeze(1)), self.norm(cls_token_aux.squeeze(1))


class FFN(nn.Module):
    def __init__(self, input_dim, output_dim, fc_params, bias_last=True):
        super().__init__()
        layers = []
        for out_dim, drop_rate in fc_params:
            layers.append(nn.Sequential(
                nn.Linear(input_dim, out_dim), nn.ReLU(), nn.Dropout(drop_rate),
            ))
            input_dim = out_dim
        layers.append(nn.Linear(input_dim, output_dim, bias=bias_last))
        self.fc = nn.Sequential(*layers)

    def forward(self, x):
        return self.fc(x)


class Sophonpp(nn.Module):
    def __init__(self, *, gen_model_kw, clip_kw, **kwargs):
        super().__init__()
        fc_params = kwargs['fc_params']
        kwargs['fc_params'] = None
        gen_model_kw = dict(gen_model_kw, fc_params=None)
        self.mod = ParticleTransformerDualCLS(**kwargs)
        self.gen = ParT.ParticleTransformer(**gen_model_kw)
        # Preserve creation order and state_dict keys for existing checkpoints.
        self.mod_proj = FFN(
            kwargs['embed_dims'][-1], clip_kw['proj_dim'],
            clip_kw['main_cont_fc_parmas'], bias_last=False,
        )
        self.gen_proj = FFN(
            gen_model_kw['embed_dims'][-1], clip_kw['proj_dim'],
            clip_kw['gen_cont_fc_parmas'], bias_last=False,
        )
        self.mod_fc = FFN(kwargs['embed_dims'][-1], kwargs['num_classes'], fc_params)
        self._last_pre_fc = {}

    @torch.jit.ignore
    def no_weight_decay(self):
        # Match the original optimizer's token exemptions.
        return {'mod.cls_token', 'gen.cls_token'}

    def forward(self, points, features, vectors, mask,
                gen_points, gen_features, gen_vectors, gen_mask):
        x_cls, x_clip = self.mod(features, v=vectors, mask=mask)
        x_gen = self.gen(gen_features, v=gen_vectors, mask=gen_mask)
        self._last_pre_fc = {} if self.training else dict(
            mod_cls=x_cls, mod_clip=x_clip, gen=x_gen,
        )
        logits = self.mod_fc(x_cls)
        # Projection heads and the contrastive loss stay in fp32 under AMP.
        with torch.autocast('cuda', enabled=False):
            reco_projection = self.mod_proj(x_clip.float())
            gen_projection = self.gen_proj(x_gen.float())
        return logits, reco_projection, gen_projection


class SophonppLoss(nn.Module):
    """beta * CE + alpha * (reco-to-gen loss + gen-to-reco loss)."""

    def __init__(self, beta=1., alpha=0.5, soften=0.4):
        super().__init__()
        if not 0. <= soften <= 1.:
            raise ValueError('soften must be in [0, 1]')
        self.beta = beta
        self.alpha = alpha
        self.soften = soften
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, logits, x_mod, x_gen, labels):
        loss_cls = F.cross_entropy(logits, labels)
        with torch.autocast('cuda', enabled=False):
            x_mod, x_gen = x_mod.float(), x_gen.float()
            x_mod = x_mod / x_mod.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            x_gen = x_gen / x_gen.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scale = self.logit_scale.float().exp().clamp(max=100.)
            similarities = scale * (x_mod @ x_gen.t())

            # Same-class off-diagonal targets have weight soften; paired events
            # on the diagonal have weight 1. Normalize rows independently.
            target = labels[:, None].eq(labels[None, :]).to(similarities.dtype) * self.soften
            target.fill_diagonal_(1.)
            target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-12)
            loss_r2g = -(target * F.log_softmax(similarities, dim=1)).sum(dim=1).mean()
            # Use the same row-normalized target in both directions.
            loss_g2r = -(target * F.log_softmax(similarities.t(), dim=1)).sum(dim=1).mean()
            loss_cont = loss_r2g + loss_g2r
        return self.beta * loss_cls + self.alpha * loss_cont, loss_cls, loss_cont


def get_model(data_config, **kwargs):
    cfg = dict(
        input_dim=len(data_config.input_dicts['pf_features']),
        num_classes=188,
        pair_input_dim=4,
        use_pre_activation_pair=True,
        embed_dims=[128, 512, 128],
        pair_embed_dims=[64, 64, 64],
        num_heads=8,
        num_layers=8,
        num_cls_layers=2,
        block_params=None,
        cls_block_params={'dropout': 0, 'attn_dropout': 0, 'activation_dropout': 0},
        fc_params=[(512, 0.1)],
        activation='gelu',
        trim=True,
        for_inference=False,
        use_amp=False,
    )
    gen_cfg = dict(
        input_dim=len(data_config.input_dicts['gen_features']),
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
    clip_cfg = _clip_config(kwargs.pop('clip_kw', None))
    eval_kw = kwargs.pop('eval_kw', {})
    kwargs.pop('label_cls_nodes', None)
    kwargs.pop('label_stored', None)
    for key, value in kwargs.pop('gen_model_kw', {}).items():
        if key not in gen_cfg:
            raise ValueError('Unsupported gen_model_kw option: %s' % key)
        gen_cfg[key] = value
    for key, value in kwargs.items():
        if key not in cfg:
            raise ValueError('Unsupported Sophon++ option: %s' % key)
        cfg[key] = value
    _logger.info('Sophon++ config: reco=%s, gen=%s, clip=%s', cfg, gen_cfg, clip_cfg)
    model = Sophonpp(gen_model_kw=gen_cfg, clip_kw=clip_cfg, **cfg)
    model.eval_kw = eval_kw
    output_names = ['logits', 'reco_projection', 'gen_projection']
    model_info = dict(
        input_names=list(data_config.input_names),
        input_shapes={k: (1,) + s[1:] for k, s in data_config.input_shapes.items()},
        output_names=output_names,
        dynamic_axes={
            **{k: {0: 'N', 2: 'n_' + k.split('_')[0]} for k in data_config.input_names},
            **{k: {0: 'N'} for k in output_names},
        },
    )
    return model, model_info


def get_loss(data_config, **kwargs):
    cfg = _clip_config(kwargs.get('clip_kw'))
    return SophonppLoss(beta=cfg['beta'], alpha=cfg['alpha'], soften=cfg['soften'])


def get_train_fn(data_config, **kwargs):
    return train_sophonpp


def get_evaluate_fn(data_config, **kwargs):
    return evaluate_sophonpp


def get_save_fn(data_config, **kwargs):
    return save_sophonpp


def _unwrap_model(model):
    if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        return model.module
    return model


def _write_scalars(tb_helper, mode, losses, accuracy, epoch):
    if tb_helper is not None:
        tb_helper.write_scalars([
            ('%s/%s (epoch)' % (name, mode), float(value), epoch)
            for name, value in zip(('Loss', 'LossCls', 'LossCont', 'Acc'), (*losses, accuracy))
        ])


def train_sophonpp(model, loss_func, opt, scheduler, train_loader, dev, epoch,
                  steps_per_epoch=None, grad_scaler=None, tb_helper=None, extra_args=None):
    model.train()
    data_config = train_loader.dataset.config
    totals = np.zeros(3)
    label_counter = Counter()
    count = total_correct = num_batches = 0
    start_time = time.time()
    with tqdm.tqdm(train_loader) as tq:
        for X, y, _ in tq:
            inputs = [X[k].to(dev) for k in data_config.input_names]
            label = y[data_config.label_names[0]].long().to(dev)
            opt.zero_grad()
            with torch.autocast('cuda', enabled=grad_scaler is not None):
                logits, x_mod, x_gen = model(*inputs)
                losses = loss_func(logits, x_mod, x_gen, label)
            if grad_scaler is None:
                losses[0].backward()
                opt.step()
            else:
                grad_scaler.scale(losses[0]).backward()
                grad_scaler.step(opt)
                grad_scaler.update()
            if scheduler and getattr(scheduler, '_update_per_step', False):
                scheduler.step()

            correct = (logits.argmax(dim=1) == label).sum().item()
            total_correct += correct
            values = np.array([value.item() for value in losses])
            totals += values
            count += label.shape[0]
            label_counter.update(label.detach().cpu().numpy())
            num_batches += 1
            tq.set_postfix({
                'lr': '%.2e' % (scheduler.get_last_lr()[0] if scheduler else opt.defaults['lr']),
                'Loss': '%.5f' % values[0], 'LossCls': '%.5f' % values[1],
                'LossCont': '%.5f' % values[2], 'AvgLoss': '%.5f' % (totals[0] / num_batches),
                'Acc': '%.5f' % (correct / label.shape[0]), 'AvgAcc': '%.5f' % (total_correct / count),
            })
            if steps_per_epoch is not None and num_batches >= steps_per_epoch:
                break
    if not num_batches:
        raise RuntimeError('No training batches were loaded')
    _logger.info('Processed %d training entries in %.1fs', count, time.time() - start_time)
    _logger.info('Train AvgLoss: %.5f, AvgAcc: %.5f', totals[0] / num_batches, total_correct / count)
    _logger.info('Train class distribution: %s', sorted(label_counter.items()))
    _write_scalars(tb_helper, 'train', totals / num_batches, total_correct / count, epoch)
    if tb_helper is not None:
        tb_helper.batch_train_count += num_batches
    if scheduler and not getattr(scheduler, '_update_per_step', False):
        scheduler.step()


def _dump_cls_vectors(handles, features, label):
    label = label.detach().cpu().numpy()
    arrays = {name: feat.detach().float().cpu().numpy() for name, feat in features.items()}
    for name, array in arrays.items():
        if array.shape[0] != len(label):
            raise RuntimeError('CLS vector/label batch size mismatch for %s' % name)
    # Write paths in lockstep so interrupted files stay aligned across events.
    for i, lb in enumerate(label):
        for name, array in arrays.items():
            handles[name].write('%d\t%s\n' % (lb, ' '.join('%.6e' % v for v in array[i])))
    for handle in handles.values():
        handle.flush()
        os.fsync(handle.fileno())


def _write_roc(tb_helper, scores, truth_label, eval_kw, epoch):
    roc_kw = eval_kw.get('roc_kw', dict(
        label_inds_map={'Xbb': [0], 'Xcc': [1]}, comp_list=[('Xcc', 'Xbb')],
    ))
    flags = {name: np.isin(truth_label, indices) for name, indices in roc_kw['label_inds_map'].items()}
    grouped = {name: scores[:, indices].sum(axis=1) for name, indices in roc_kw['label_inds_map'].items()}
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random guess')
    for signal, background in roc_kw['comp_list']:
        denominator = grouped[signal] + grouped[background]
        discr = np.divide(grouped[signal], denominator,
                          out=np.full_like(denominator, np.nan), where=denominator > 0)
        sig = discr[flags[signal]]
        bkg = discr[flags[background]]
        sig, bkg = sig[np.isfinite(sig)], bkg[np.isfinite(bkg)]
        if not len(sig) or not len(bkg):
            _logger.warning('Skip ROC %s vs %s: no finite scores for one class', signal, background)
            continue
        fpr, tpr, _ = metrics.roc_curve(
            np.concatenate((np.ones_like(sig), np.zeros_like(bkg))), np.concatenate((sig, bkg)),
        )
        ax.plot(tpr, fpr, label='%s vs %s (AUC=%.4f)' % (signal, background, metrics.auc(fpr, tpr)))
        rejection = np.interp(0.3, tpr, 1. / np.maximum(fpr, 1e-10))
        tb_helper.write_scalars([('BkgRej_%s_vs_%s/eval (epoch)' % (signal, background), rejection, epoch)])
    ax.legend()
    ax.set(xlabel='True positive rate (signal eff.)', ylabel='False positive rate (BKG eff.)',
           xlim=(0, 1), ylim=(1e-4, 1), yscale='log')
    tb_helper.writer.add_figure('ROC/eval/epoch%04d' % epoch, fig)
    plt.close(fig)


def evaluate_sophonpp(model, test_loader, dev, epoch, for_training=True, loss_func=None,
                      steps_per_epoch=None, eval_metrics=None, tb_helper=None, extra_args=None):
    model.eval()
    raw = _unwrap_model(model)
    data_config = test_loader.dataset.config
    eval_kw = raw.eval_kw
    max_dump_batches = int(eval_kw.get('dump_cls_vec_max_batches', 10))
    dump_requested = bool(eval_kw.get('dump_cls_vec_enabled', False)) and max_dump_batches > 0
    dump_and_stop = dump_requested and bool(eval_kw.get('dump_and_stop', True))
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    is_rank0 = not distributed or torch.distributed.get_rank() == 0
    totals = np.zeros(3)
    label_counter = Counter()
    scores, labels, observers = [], defaultdict(list), defaultdict(list)
    count = total_correct = num_batches = 0
    start_time = time.time()
    with ExitStack() as stack, torch.no_grad(), tqdm.tqdm(test_loader) as tq:
        handles = {}
        if dump_requested and is_rank0:
            dump_dir = os.path.abspath(eval_kw.get('dump_cls_vec_dir') or '.')
            os.makedirs(dump_dir, exist_ok=True)
            for name in ('mod_cls', 'mod_clip', 'gen'):
                path = os.path.join(dump_dir, '%s_last_cls_eval_epoch%04d_first%dbatches.txt' % (
                    name, epoch, max_dump_batches,
                ))
                handles[name] = stack.enter_context(open(path, 'w', encoding='utf-8'))
            _logger.info('Dump pre-FC CLS vectors for first %d batches to %s', max_dump_batches, dump_dir)
        for X, y, Z in tq:
            inputs = [X[k].to(dev) for k in data_config.input_names]
            local_label = y[data_config.label_names[0]].long().to(dev)
            logits, x_mod, x_gen = model(*inputs)
            losses = (loss_func(logits, x_mod, x_gen, local_label) if loss_func is not None
                      else (torch.zeros((), device=dev),) * 3)
            if handles and num_batches < max_dump_batches:
                _dump_cls_vectors(handles, raw._last_pre_fc, local_label)

            # Complete this batch on every rank before applying the dump limit.
            values = AllGather.apply(torch.stack(losses)).reshape(-1, 3).mean(dim=0).cpu().numpy()
            logits = AllGather.apply(logits)
            gathered_labels = {k: AllGather.apply(v.to(dev)) for k, v in y.items()}
            label = gathered_labels[data_config.label_names[0]].long()
            scores.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            for key, value in gathered_labels.items():
                labels[key].append(value.cpu().numpy())
            if not for_training:
                for key, value in Z.items():
                    observers[key].append(AllGather.apply(value.to(dev)).cpu().numpy())
            num_examples = label.shape[0]
            count += num_examples
            num_batches += 1
            totals += values * num_examples
            total_correct += (logits.argmax(dim=1) == label).sum().item()
            label_counter.update(label.cpu().numpy())
            tq.set_postfix({
                'Loss': '%.5f' % values[0], 'LossCls': '%.5f' % values[1],
                'LossCont': '%.5f' % values[2], 'AvgLoss': '%.5f' % (totals[0] / count),
                'AvgAcc': '%.5f' % (total_correct / count),
            })
            if steps_per_epoch is not None and num_batches >= steps_per_epoch:
                break
            # All ranks stop together; rank zero alone writes its local vectors.
            if dump_and_stop and num_batches >= max_dump_batches:
                break
    if not count:
        raise RuntimeError('No evaluation batches were loaded')
    accuracy = total_correct / count
    _logger.info('Processed %d evaluation entries in %.1fs; accuracy=%.5f', count, time.time() - start_time, accuracy)
    _logger.info('Evaluation class distribution: %s', sorted(label_counter.items()))
    _write_scalars(tb_helper, 'eval' if for_training else 'test', totals / count, accuracy, epoch)
    scores = np.concatenate(scores)
    labels = {key: _concat(value) for key, value in labels.items()}
    if tb_helper is not None and for_training:
        _write_roc(tb_helper, scores, labels[data_config.label_names[0]], eval_kw, epoch)
    if for_training:
        return accuracy
    observers = {key: _concat(value) for key, value in observers.items()}
    return accuracy, scores, labels, observers


def save_sophonpp(args, data_config, scores, labels, observers):
    options = {key: ast.literal_eval(value) for key, value in args.network_option}
    num_classes = scores.shape[1]
    label_names = options.get('label_cls_nodes', SOPHON_LABELS)
    if len(label_names) != num_classes:
        raise ValueError('label_cls_nodes must match the number of classification outputs')
    stored = set(options.get('label_stored', label_names))
    primary_label = data_config.label_names[0]
    truth_label = labels['truth_label'] if 'truth_label' in labels else labels[primary_label]
    output = {'cls_index': truth_label}
    for index, name in enumerate(label_names):
        if name in stored:
            output[name] = truth_label == index
            output['score_' + name] = scores[:, index]
    for key, value in labels.items():
        if key != primary_label:
            if value.ndim != 1:
                raise ValueError('Expected a one-dimensional label: %s' % key)
            output[key] = value
    for key, value in observers.items():
        if value.ndim != 1:
            raise ValueError('Expected a one-dimensional observer: %s' % key)
        output[key] = value
    return output
