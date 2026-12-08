"""Run from weaver: python -m unittest discover -s tests -p test_vr_parquet.py -v."""
import copy
import importlib.util
import json
import math
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import awkward as ak
import numpy as np
import torch

WEAVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEAVER))
sys.path.insert(0,str(WEAVER/'scripts'))
from vr_parquet_data import DataConfig, WeightMaker, VRDataset, _build_weights, _read_parquet, _read_files, _preprocess
from utils.import_tools import import_module

spec = importlib.util.spec_from_file_location('prepare_vr_training', WEAVER/'scripts/prepare_vr_training.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
CONFIG = WEAVER/'data_new/inclv10/vr_MD_inclv10beta4_parquet.yaml'
REG = dict(gamma=5., composed_split_reg=[True, False], as_resid_of=[0])


class ParquetTests(unittest.TestCase):
    def test_group_pruning_jagged_data_and_source_entry_numbers(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            p = Path(tmp)/'data.parquet'
            a = ak.Array(dict(x=np.arange(200,dtype=np.float32), j=ak.unflatten(np.arange(400,dtype=np.float32),2)))
            ak.to_parquet(a,p,row_group_size=20,extensionarray=False)
            original = ak.from_parquet
            with patch.object(ak,'from_parquet',wraps=original) as read:
                actual = _read_parquet(p,['x','j','entry_idx'],(.23,.26))
            self.assertEqual(read.call_args.kwargs['row_groups'],[2])
            np.testing.assert_array_equal(ak.to_numpy(actual.entry_idx),np.arange(46,52))
            self.assertTrue(ak.almost_equal(actual[['x','j']],a[46:52]))
            stored = ak.with_field(a,np.arange(200,dtype=np.int64)+1000,'entry_idx')
            ak.to_parquet(stored,p,row_group_size=20,extensionarray=False)
            actual = _read_parquet(p,['x','entry_idx'],(.23,.26))
            np.testing.assert_array_equal(ak.to_numpy(actual.entry_idx),np.arange(1046,1052))

    def test_empty_file_and_selection_are_valid_empty_batches(self):
        cfg = DataConfig(print_info=False, selection='event_split<8000',
                         inputs={'features':dict(length=1,vars=['x'])},
                         labels=dict(type='custom',value={'truth_label':'cache_truth_label'}))
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            p = Path(tmp)/'empty.parquet'
            ak.to_parquet(ak.Array(dict(x=np.array([],dtype=np.float32),event_split=np.array([],dtype=np.int32),
                                       cache_truth_label=np.array([],dtype=np.int64))),p,extensionarray=False)
            empty = _read_files([str(p)],cfg.load_branches)
            table,indices = _preprocess(empty,cfg,dict(training=True,reweight=False,shuffle=False))
            self.assertEqual(table,{})
            self.assertEqual(len(indices),0)

    def test_vr_dataset_visits_selected_rows_with_shared_reader_untouched(self):
        import utils.data.fileio as shared_io
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            p=Path(tmp)/'data.parquet'
            ak.to_parquet(ak.Array(dict(x=np.arange(100,dtype=np.float32),
                                       jet_entry=np.arange(100,dtype=np.int64),
                                       event_split=np.where(np.arange(100)%2==0,100,9000),
                                       cache_truth_label=np.zeros(100,dtype=np.int64))),p,extensionarray=False)
            cfg=DataConfig(print_info=False,selection='event_split<8000',
                           inputs={'features':dict(length=1,vars=['x'])},
                           labels=dict(type='custom',num_classes=375,value={'truth_label':'cache_truth_label'}),
                           observers=['jet_entry'])
            config=Path(tmp)/'data.yaml';cfg.dump(config)
            with patch.object(shared_io,'_read_parquet',side_effect=AssertionError('Shared reader must not be used')):
                dataset=VRDataset({'sample':[str(p)]},str(config),for_training=False,
                                  load_range_and_fraction=((0,1),1,4),fetch_step=.25,async_load=False)
                actual=[int(z['jet_entry']) for x,y,z in dataset]
            self.assertEqual(actual,list(range(0,100,2)))
            table,indices = _preprocess(ak.Array(dict(x=[1.],event_split=[9000],cache_truth_label=[1])),cfg,
                                        dict(training=True,reweight=False,shuffle=False))
            self.assertEqual(table,{})
            self.assertEqual(len(indices),0)


class WeightTests(unittest.TestCase):
    def test_r_slices_match_2d_and_do_not_change_other_radii(self):
        weights=dict(use_precomputed_weights=False,reweight_method='flat',
                     reweight_vars={'pt':[0,1,2],'mass':[0,1,2],'R':[.05,.45,1.15,1.55]},
                     reweight_slice_axis='R',reweight_classes=['a','b','absent'],class_weights=[.4,1.,.1])
        cfg=DataConfig(print_info=False,labels=dict(type='custom',value={'truth_label':'a'}),weights=weights)
        legacy_opts=copy.deepcopy(cfg.options)
        legacy_opts['weights'].pop('reweight_slice_axis')
        legacy_opts['weights']['reweight_vars'].pop('R')
        legacy=DataConfig(print_info=False,**legacy_opts)
        rows=[]
        for ir,radius in enumerate([.1,1.5]):
            for label in ['a','b']:
                for x,y in np.ndindex(2,2):
                    rows += [dict(pt=x+.5,mass=y+.5,R=radius,a=int(label=='a'),b=int(label=='b'),absent=0)]*(1+(ir+2)*(x+2*y+1)+(7 if label=='b' else 0))
        a=ak.Array(rows)
        maker=WeightMaker([],cfg)
        raw,count,total=maker._make_raw_hists(a)
        h=maker._make_weights_from_raw_hists(raw,count,total)
        runtime=_build_weights(a,cfg,h)
        for radius,index in [(.1,0),(1.5,2)]:
            selected=a[a.R==radius]
            expected=WeightMaker([],legacy).make_weights(selected)
            for label in h:
                np.testing.assert_array_equal(h[label][:,:,index],expected[label])
            np.testing.assert_array_equal(runtime[ak.to_numpy(a.R==radius)],_build_weights(selected,legacy,expected))
        self.assertTrue(all(np.all(hist[:,:,1]==0) for hist in h.values()))
        changed={k:v.copy() for k,v in raw.items()}
        changed['a'][:,:,0]*=100
        other=maker._make_weights_from_raw_hists(changed,sum(x.sum() for x in changed.values()),total)
        for label in h:np.testing.assert_array_equal(other[label][:,:,2],h[label][:,:,2])

    def test_prepared_weights_exclude_validation_and_preserve_base_selection(self):
        cfg=DataConfig(print_info=False,selection='event_split>=0',
                       labels=dict(type='custom',value={'truth_label':'cache_truth_label'}),
                       weights=dict(use_precomputed_weights=False,reweight_method='flat',
                                    reweight_vars={'pt':[0,1,2],'mass':[0,1,2],'R':[0,2]},
                                    reweight_slice_axis='R',reweight_classes=['signal'],class_weights=[1.]))
        a=ak.Array(dict(pt=[.5]*4+[1.5]*100,mass=[.5]*104,R=[1.]*104,
                        event_split=[100]*4+[9000]*100,signal=[True]*104,cache_truth_label=[0]*104))
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            p=Path(tmp)/'data.parquet';ak.to_parquet(a,p,extensionarray=False)
            out=Path(tmp)/'prepared.yaml'
            prepare.prepare_weights(cfg,{'sample':[str(p)]},out,{'key':'test'})
            saved=DataConfig.load(out)
            self.assertEqual(saved.selection,'event_split>=0')
            self.assertEqual(saved.reweight_hists['signal'][1,0,0],0)
            self.assertGreater(saved.reweight_hists['signal'][0,0,0],0)
            prepare.prepare_weights(cfg,{'sample':[str(p)]},out,{'key':'test'})


class EntrypointTests(unittest.TestCase):
    def test_config_and_dryrun_command(self):
        manifest=json.loads((WEAVER/'data_new/inclv10/vr_parquet_manifest.json').read_text())
        cfg=prepare.validate_config(CONFIG,manifest)
        self.assertEqual(manifest['total_files'],32524)
        # Preview the parameter-only launcher without changing its final source line.
        preview='''source() {
    builtin source "$1" dryrun 0,1 "${@:4}" --steps-per-epoch 1 --steps-per-epoch-val 1
}
builtin source ./train_vr.sh
'''
        result=subprocess.run(['bash','-c',preview],
                              cwd=WEAVER,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
        command=shlex.split(next(line for line in result.stdout.splitlines() if line.startswith('Train: '))[7:])
        self.assertEqual(sum(arg.endswith('/*.parquet') for arg in command),38)
        self.assertIn('--gpus 0\\,1',result.stdout)
        self.assertNotIn('--samples-per-epoch ',result.stdout)
        self.assertNotIn('torchrun',result.stdout)
        self.assertEqual(cfg.label_names,('truth_label','target_res_mass_factor','target_parts_mass_factor'))
        from train_vr_parquet import load_trainer
        import utils.dataset as shared_dataset
        import utils.data.fileio as shared_io
        before_reader=shared_io._read_parquet
        before_dataset=shared_dataset.SimpleIterDataset
        trainer=load_trainer()
        args=trainer.parser.parse_args(command[2:])
        self.assertEqual(args.gpus,'0,1')
        self.assertEqual(args.run_mode,['train','val'])
        self.assertEqual(args.data_split_num,500)
        self.assertIs(trainer.SimpleIterDataset,VRDataset)
        self.assertIs(shared_dataset.SimpleIterDataset,before_dataset)
        self.assertIs(shared_io._read_parquet,before_reader)

    def test_audit_rejects_missing_and_incompatible_markers(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            d=Path(tmp);(d/'sample').mkdir();(d/'sample/one.parquet').write_bytes(b'x')
            manifest=dict(fingerprint='correct',total_files=2,samples={'sample':[['one',1,2],['two',1,2]]})
            marker=d/'sample/one.done.json'
            marker.write_text(json.dumps(dict(fingerprint='wrong',source_size=1,source_mtime_ns=2,output_bytes=1,rows=3)))
            _,summary=prepare.audit(d,manifest)
            self.assertEqual(summary['incomplete_files'],2)
            self.assertEqual(summary['valid_files'],0)

    def test_real_parquet_and_radius_gradient_with_cpu_optimizer_step(self):
        root=Path('/publicfs/cms/user/kouzx/dnntuples')
        examples=[root/'VRslim-v1-parquet/BulkGravitonToHHTo4QGluLTau_MX-600to6000_MH-15to250/dnnTuples_20307105-0.parquet',
                  root/'VRslim-v1-parquet/BulkGravitonToHHTo4W_MX-600to6000_MH-15to250_JHUVariableWMass/dnnTuples_20944839-0.parquet',
                  root/'VRslim-v1-parquet-pilot/BulkGravitonToHHTo6Glu_MX-600to6000_MH-15to250/dnnTuples_20944832-0.parquet',
                  root/'VRslim-v1-parquet-pilot/QCD_Pt_170toInf_ptBinned_TuneCP5_13TeV_pythia8/dnnTuples_21005813-0_input0_part0.parquet']
        if not all(p.exists() for p in examples):self.skipTest('Representative real files are not mounted')
        cfg=DataConfig.load(CONFIG)
        batch=ak.concatenate([_read_parquet(p,cfg.load_branches,(0,.002))[:12] for p in examples])
        data,indices=_preprocess(batch,cfg,dict(training=True,reweight=False,shuffle=False))
        self.assertEqual(len(indices),48)
        module=import_module(str(WEAVER/'networks/example_ParticleTransformer2024PlusTagger_unified2_VR.py'))
        torch.set_num_threads(2);torch.manual_seed(12345)
        model,info=module.get_model(cfg,num_nodes=752,num_cls_nodes=375,reg_kw=REG,
                                    embed_dims=[16,32,16],pair_embed_dims=[8,8,8],num_heads=4,num_layers=1,
                                    num_cls_layers=1,fc_params=[(32,0)],trim=False,
                                    use_swiglu_config=True,use_pair_norm_config=True)
        self.assertEqual(info['dynamic_axes']['jet_features'],{0:'N'})
        x=[torch.from_numpy(data['_'+name]) for name in cfg.input_names]
        y=torch.from_numpy(data[cfg.label_names[0]]).long()
        target=torch.stack([torch.from_numpy(data[name]) for name in cfg.label_names[1:]],dim=1).float()
        pred=model(*x);self.assertEqual(tuple(pred.shape),(48,752))
        loss,_=module.get_loss(cfg,reg_kw=REG)(pred[:,:375],pred[:,375:],y,target)
        self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(float(model.fc[0][0].weight.grad[:,-1].abs().sum()),0)
        from utils.nn.optimizer.ranger import Ranger
        optimizer=Ranger(model.parameters(),lr=1e-3);optimizer.step()
        model.eval()
        with torch.no_grad():self.assertTrue(torch.isfinite(model(*x)).all())


if __name__=='__main__':unittest.main()
