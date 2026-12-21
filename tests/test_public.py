import hashlib
import json
from pathlib import Path
import unittest
import torch

REPO=Path(__file__).resolve().parents[1]
GROUPS=[[0,1,2],[3,4,5,6,7],[8,9,10],[11,12,13,14,15,16,17,18],[19,20,21,22]]

from ahrg_net import load_ensemble
from ahrg_net.distillation import distillation_loss, load_frozen_teacher_ensemble
from ahrg_net.taxonomy import CLASS_TO_INDEX

class PublicArtifactTests(unittest.TestCase):
    def test_manifest_hashes_taxonomy_and_strict_student_load(self):
        manifest=json.loads((REPO/'checkpoints/manifest.json').read_text())
        self.assertEqual(list(CLASS_TO_INDEX.values()),list(range(23)))
        self.assertEqual(list(CLASS_TO_INDEX),manifest['class_order'])
        for entry in manifest['students']:
            path=REPO/entry['checkpoint']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),entry['sha256'])
        ensemble=load_ensemble()
        self.assertEqual(len(ensemble.models),3)

    def test_teacher_loading_freezes_parameters_and_equal_mean(self):
        paths=[REPO/f'checkpoints/student_seed_{seed}.pth' for seed in (1821,1822,1823)]
        models,groups,_=load_frozen_teacher_ensemble(paths,GROUPS)
        self.assertEqual(groups,GROUPS)
        self.assertTrue(all(not model.training and all(not p.requires_grad for p in model.parameters()) for model in models))
        audio,text=torch.randn(3,512),torch.randn(3,512)
        with torch.inference_mode():
            individual=torch.stack([model(audio,text)[1].exp() for model in models])
            expected=individual.mean(0)
            actual=load_ensemble().predict_proba(audio,text)
        self.assertTrue(torch.equal(expected,actual))
        self.assertTrue(torch.allclose(actual.sum(-1),torch.ones(3),atol=1e-6))

    def test_original_hierarchical_distillation_loss_gradients(self):
        student_logits=torch.randn(4,23,requires_grad=True)
        student=torch.log_softmax(student_logits,dim=-1)
        labels=torch.tensor([0,3,8,11])
        teacher=torch.softmax(torch.randn(4,23),dim=-1).requires_grad_()
        loss,terms=distillation_loss(student,labels,teacher,GROUPS,temperature=2.,alpha=.25,beta=.25)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(value) for value in terms.values()))
        self.assertIsNotNone(student_logits.grad)
        self.assertIsNone(teacher.grad)

if __name__=='__main__': unittest.main()
