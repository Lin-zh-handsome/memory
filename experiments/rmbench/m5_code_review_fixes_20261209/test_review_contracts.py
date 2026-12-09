import copy,importlib.util,json,sys,unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
HERE=Path(__file__).resolve().parent
STAGE=HERE/"staged" if (HERE/"staged").is_dir() else HERE.parents[2]
MAIN=STAGE/"implementation/rmbench"
VARIANT=STAGE/"implementation/variants/m5_r3m"
sys.path.insert(0,str(MAIN))
from memory_calibration import (validate_fresh_protocol,replay_embeddings,
    calibrate_policy,apply_checkpoint_memory)
spec=importlib.util.spec_from_file_location("review_r3m_init",VARIANT/"r3m_init.py")
r3m=importlib.util.module_from_spec(spec);spec.loader.exec_module(r3m)
torch.set_num_threads(2)

class Contracts(unittest.TestCase):
    def test_fresh_rgb_and_explicit_pretrained_norm(self):
        cfg={"vision":{},"memory_calibration":{"enabled":True}}
        with self.assertRaises(ValueError):validate_fresh_protocol(cfg,"M5")
        cfg["vision"]={"rgb_normalization":"identity"}
        validate_fresh_protocol(cfg,"M5")
        cfg["vision"]["weights"]="r3m"
        with self.assertRaises(ValueError):validate_fresh_protocol(cfg,"M5")
        cfg["vision"]["norm_type"]="frozen_batchnorm"
        validate_fresh_protocol(cfg,"M5")
        validate_fresh_protocol({"vision":{}},"M5",resuming=True)

    def test_calibration_replays_latest_admitted_not_previous_frame(self):
        angles=np.array([0,.08,.12,.25],dtype=np.float32)
        vectors=np.stack([np.cos(angles),np.sin(angles)],axis=1).astype(np.float32)
        scores,rows=replay_embeddings([(0,vectors,vectors)],
            {"visual":float(np.cos(.1)),"history":float(np.cos(.1))},include_indices=True)
        self.assertEqual(rows[0]["written_indices"],[0,2,3])
        self.assertEqual(rows[0]["compared_to_indices"],[None,0,0,2])
        self.assertTrue(rows[0]["initial_retained"])

    def test_current_model_features_are_used_and_modes_restored(self):
        class Dataset:
            episodes=[{"id":0},{"id":1}]
            def episode_observations(self,episode_id):
                return {"angle":torch.linspace(0,1,19)[:,None]**2+.03*episode_id}
        class Policy(nn.Module):
            def __init__(self):
                super().__init__();self.scale=nn.Parameter(torch.tensor(.4));self.child=nn.Identity()
            def encode_observations(self,obs):return obs["angle"]
            def history_sequence(self,features):return features,None
            def event_features(self,features,history):
                a=features[:,0]*self.scale
                v=torch.stack((a.cos(),a.sin()),-1);return v,v
        p=Policy().train();p.child.eval()
        cfg={"memory_calibration":{"train_episodes":2,"quantile":.2,"max_refinements":8}}
        first=calibrate_policy(p,Dataset(),cfg,model_variant="M5",epoch=3,weight_role="training_policy")
        with torch.no_grad():p.scale.fill_(2.0)
        second=calibrate_policy(p,Dataset(),cfg,model_variant="M5",epoch=4,weight_role="ema")
        self.assertNotEqual(first["event_thresholds"],second["event_thresholds"])
        self.assertEqual(second["model_variant"],"M5")
        self.assertEqual(second["trained_epoch"],4)
        self.assertFalse(second["evaluation_data_used"])
        self.assertTrue(p.training);self.assertFalse(p.child.training)

    def test_checkpoint_thresholds_do_not_use_later_global_config(self):
        class Policy:pass
        p=Policy();p.event_thresholds={"visual":.3,"history":.4}
        old=p.event_thresholds.copy()
        apply_checkpoint_memory(p,{})
        self.assertEqual(p.event_thresholds,old)
        payload={"runtime_event_thresholds":{"visual":.8,"history":.7}}
        apply_checkpoint_memory(p,payload)
        p.event_thresholds["visual"]=.1
        self.assertEqual(payload["runtime_event_thresholds"]["visual"],.8)

    def test_frozen_bn_preserves_real_r3m_forward_and_causal_batch_independence(self):
        checkpoint=Path("/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_goal_spatial_r3m/teacher/pytorch_model.bin")
        reference=resnet18(weights=None);reference.fc=nn.Identity()
        r3m.initialize_r3m(reference,checkpoint);reference.eval()
        converted=r3m.freeze_batchnorm_stats(copy.deepcopy(reference)).train()
        dataset=Path("/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_ablation_seeds/datasets/observe_and_pickup/prepared")
        arrays=[]
        for ident in (0,7,14,21):
            a=np.load(dataset/f"episode_{ident:07d}/rgb.npy",mmap_mode="r")[0].copy()
            if a.shape[0]!=3:a=a.transpose(2,0,1)
            arrays.append(torch.from_numpy(a).float()/255)
        x=torch.stack(arrays)[:,:,6:90,6:90]
        x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        with torch.no_grad():
            expected=reference(x);actual=converted(x)
            changed=x.clone();changed[1:]=0
            changed_output=converted(changed)
        self.assertTrue(torch.allclose(expected,actual,atol=1e-6,rtol=1e-6))
        self.assertTrue(torch.allclose(actual[0],changed_output[0],atol=1e-6,rtol=1e-6))
        self.assertTrue(all(not m.training for m in converted.modules() if isinstance(m,nn.BatchNorm2d)))
        before=converted.bn1.running_mean.clone()
        converted(x).square().mean().backward()
        self.assertTrue(torch.equal(before,converted.bn1.running_mean))
        self.assertGreater(float(converted.conv1.weight.grad.norm()),0)
        self.assertIsNotNone(converted.bn1.weight.grad)

    def test_actual_m5_r3m_interface_calibration_and_checkpoint_binding(self):
        sys.path.insert(0,str(VARIANT))
        spec=importlib.util.spec_from_file_location("review_candidate_models",VARIANT/"models.py")
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        from data import EpisodeDataset,observation_meta
        from memory_calibration import append_calibration_log
        cfg=json.loads((HERE/"EXAMPLE_PROTOCOL_FOR_REVIEW.json").read_text())
        cfg["unet"]={"down_dims":[32,64],"diffusion_step_embed_dim":16,"kernel_size":5,"n_groups":8,"cond_predict_scale":True}
        cfg["memory_calibration"]["train_episodes"]=2
        original=EpisodeDataset(Path("/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_ablation_seeds/datasets/observe_and_pickup/prepared"))
        class ShortDataset:
            episodes=original.episodes
            def episode_observations(self,ident):
                return {k:v[:4] for k,v in original.episode_observations(ident).items()}
        policy=module.build_policy("M5",observation_meta(cfg),cfg)
        policy.set_normalizer(original.normalizer(cfg["vision"]))
        info=policy.obs_encoder.pretrained_info
        self.assertEqual(info["normalization"],"frozen_batchnorm")
        self.assertEqual(info["batchnorm_running_buffers_discarded"],[])
        self.assertEqual(info["batchnorm_affine_discarded_by_official_gn_conversion"],[])
        policy.train()
        calibrated=calibrate_policy(policy,ShortDataset(),cfg,model_variant="M5",epoch=1,weight_role="ema")
        apply_checkpoint_memory(policy,{"runtime_event_thresholds":calibrated["event_thresholds"]})
        self.assertIsNone(cfg["event_thresholds"])
        self.assertTrue(all(not m.training for m in policy.modules() if isinstance(m,nn.BatchNorm2d)))
        self.assertEqual(calibrated["train_episode_ids"],[0,49])
        raw=ShortDataset().episode_observations(0)
        obs={k:v.float()/255 if v.dtype==torch.uint8 else v for k,v in raw.items()}
        policy.eval()
        with torch.no_grad():expected,_,_=policy.segment_condition(obs)
        self.assertEqual(tuple(expected.shape),(4,1564))
        restored=module.build_policy("M5",observation_meta(cfg),cfg)
        restored.load_state_dict(policy.state_dict())
        apply_checkpoint_memory(restored,{"runtime_event_thresholds":calibrated["event_thresholds"]})
        restored.eval()
        with torch.no_grad():actual,_,_=restored.segment_condition(obs)
        self.assertTrue(torch.allclose(expected,actual,atol=1e-5,rtol=1e-5))
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"calibration.jsonl"
            append_calibration_log(p,{"epoch":1})
            append_calibration_log(p,{"epoch":2})
            self.assertEqual([json.loads(line)["epoch"] for line in p.read_text().splitlines()],[1,2])

if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2,stream=sys.stdout).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    (HERE/"CPU_CHECKS.json").write_text(json.dumps({"tests_run":result.testsRun,"success":result.wasSuccessful(),
        "failures":len(result.failures),"errors":len(result.errors),"cuda_visible_devices":"",
        "scope":"CPU contracts and four real expert images; no training or simulator rollout",
        "closed_loop_performance_verified":False},indent=2)+"\n")
    sys.exit(not result.wasSuccessful())
