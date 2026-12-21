"""Run with the pinned application dependencies; no hosted site required."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[1]

class DefenseUI(unittest.TestCase):
    def test_pages_and_prediction(self):
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
        self.assertFalse(app.exception)
        for name in ('Dataset Explorer','Model Performance','ML Notebook','Live Prediction'):
            app.radio[0].set_value(name).run()
            self.assertFalse(app.exception,name)
        for source_idx, expected in ((131,'Likely genuine'),(1164,'Suspected forgery')):
            app.selectbox[0].set_value(source_idx).run()
            next(b for b in app.button if b.label=='Analyse measurements').click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any(m.value==expected for m in app.metric))
        app.text_input[0].set_value('abc').run()
        self.assertTrue(any('four finite numbers' in e.value for e in app.error))
        app.text_input[0].set_value('1000').run()
        self.assertTrue(any('Outside the range' in e.value for e in app.warning))
