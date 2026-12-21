"""Regression tests for the label mapping and complete saved pipeline."""
from pathlib import Path
import unittest
import joblib
import pandas as pd
import numpy as np
from banknote_labels import class_label, prediction_label
from banknote_prediction import FEATURES, validate, outside_training_range, predict_with_explanation

ROOT = Path(__file__).resolve().parents[1]
class DefenseReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle=joblib.load(ROOT/'results/model.joblib')
        cls.test=pd.read_csv(ROOT/'results/predictions.csv')
    def test_mapping(self):
        self.assertEqual(class_label(0),'Genuine (Class 0)')
        self.assertEqual(class_label(1),'Forged (Class 1)')
        self.assertEqual(prediction_label(0),'Likely genuine')
        self.assertEqual(prediction_label(1),'Suspected forgery')
    def test_missing_and_invalid(self):
        valid=dict.fromkeys(FEATURES,0.0)
        for value in ['', None, 'abc', 'nan', 'inf', -np.inf]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate(dict(valid, variance=value))
        with self.assertRaises(ValueError):
            validate(dict(list(valid.items())[:3]))
        with self.assertRaises(ValueError):
            validate(dict(reversed(list(valid.items()))))
    def test_range(self):
        values=dict(self.bundle['median'])
        row=validate({f:values[f] for f in FEATURES})
        self.assertEqual(outside_training_range(row,self.bundle),[])
        row.at[0,'variance']=self.bundle['maximum']['variance']+1
        self.assertIn('variance',outside_training_range(row,self.bundle))
    def test_two_classes_and_xai(self):
        for target in (0,1):
            row=self.test[self.test.actual==target].iloc[0]
            label,score,changes=predict_with_explanation(validate({f:row[f] for f in FEATURES}),self.bundle)
            self.assertEqual(label,target)
            self.assertEqual(score,1.0)
            self.assertEqual(list(changes),FEATURES)
            self.assertTrue(all(np.isfinite(list(changes.values()))))
    def test_all_historical_predictions(self):
        model=self.bundle['pipeline']
        self.assertTrue(np.array_equal(model.predict(self.test[FEATURES]),self.test.predicted))
        self.assertEqual(len(self.test),270)

if __name__ == '__main__':
    unittest.main()
