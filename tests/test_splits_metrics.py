import unittest,tempfile
from pathlib import Path
import numpy as np
from adni_multimodal.splits import create_group_splits,load_split
from adni_multimodal.metrics import classification_metrics


class StatisticalTests(unittest.TestCase):
    def test_repeated_visits_stay_with_subject(self):
        classes=['CN','MCI','AD'];rows=[dict(subject_id=f'synthetic_{c}_{s}',label=c) for c in classes for s in range(20) for visit in range(2)]
        with tempfile.TemporaryDirectory() as d:
            create_group_splits(rows,classes,d);counts=np.zeros(len(rows),int)
            for fold in range(1,11):
                parts=load_split(Path(d)/f'fold{fold}_indices.npz',rows);counts[parts['test_idx']]+=1
            self.assertTrue(np.all(counts==1))

    def test_leaking_subject_rejected(self):
        rows=[{'subject_id':'same'},{'subject_id':'same'},{'subject_id':'other'}]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.npz';np.savez(p,train_idx=[0],val_idx=[2],test_idx=[1])
            with self.assertRaises(ValueError):load_split(p,rows)

    def test_multiclass_averages(self):
        # CM = [[2,0,0],[1,1,0],[0,1,1]]; precision macro = (2/3+1/2+1)/3.
        y=[0,0,1,1,2,2];pred=[0,0,0,1,1,2];r=classification_metrics(y,np.eye(3)[pred],3)
        self.assertAlmostEqual(r['precision'],(2/3+1/2+1)/3)
        self.assertAlmostEqual(r['sensitivity'],2/3)
        self.assertAlmostEqual(r['specificity'],5/6)
        self.assertAlmostEqual(r['f1'],(.8+.5+2/3)/3)

    def test_binary_positive_class(self):
        r=classification_metrics([0,0,1,1],np.eye(2)[[0,1,1,1]],2)
        self.assertAlmostEqual(r['precision'],2/3);self.assertAlmostEqual(r['sensitivity'],1.)
        self.assertAlmostEqual(r['specificity'],.5);self.assertAlmostEqual(r['f1'],.8)

    def test_f1_is_support_weighted_for_unequal_classes(self):
        r=classification_metrics([0,0,0,1,1,2],np.eye(3)[[0,0,0,0,1,1]],3)
        self.assertAlmostEqual(r['f1'],(3*(6/7)+2*.5)/6)
        self.assertNotAlmostEqual(r['f1'],((6/7)+.5)/3)


if __name__=='__main__':unittest.main()
