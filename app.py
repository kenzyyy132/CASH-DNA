from pathlib import Path
import base64
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
COLS = ["variance", "skewness", "curtosis", "entropy"]

@st.cache_resource
def load_model():
    return joblib.load(R/"model.joblib")

def validate(values):
    if list(values) != COLS:
        raise ValueError("Use the four fields in model order.")
    try:
        row = pd.DataFrame([values], dtype=float)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Enter four numbers.")
    if not np.isfinite(row.values).all():
        raise ValueError("All four numbers must be finite.")
    return row

def notebook():
    book = json.loads((ROOT/"notebooks/CASH_DNA.ipynb").read_text(encoding="utf8"))
    st.link_button("Open in Google Colab", "https://colab.research.google.com/github/kenzyyy132/CASH-DNA/blob/main/notebooks/CASH_DNA.ipynb")
    headings = [line[3:] for c in book["cells"] if c["cell_type"]=="markdown"
                for line in "".join(c["source"]).splitlines() if line.startswith("## ")]
    st.markdown(" · ".join(f"[{h}](#part-{i})" for i,h in enumerate(headings)))
    number = 0
    for cell in book["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"]=="markdown":
            for block in source.split("\n## "):
                if block.startswith("## ") or (block and block[0].isdigit() and ". " in block.splitlines()[0]):
                    title,_,body = block.removeprefix("## ").partition("\n")
                    st.header(title,anchor=f"part-{number}")
                    number += 1
                    st.markdown(body)
                else:
                    st.markdown(block)
            continue
        st.caption(f"In [{cell['execution_count']}]")
        st.code(source,language="python")
        for output in cell["outputs"]:
            data = output.get("data",{})
            if "image/png" in data:
                st.image(base64.b64decode("".join(data["image/png"])))
            elif "text/html" in data:
                st.html("".join(data["text/html"]))
            else:
                st.code("".join(output.get("text",data.get("text/plain",[]))),language=None,wrap_lines=True)

def prediction(bundle):
    data = pd.read_csv(ROOT/"data/data_banknote_authentication.txt",names=COLS+["class"])
    index = st.selectbox("UCI source row · zero based",list(data.index),index=None,placeholder="Manual entry or choose a record")
    values = {}
    fields = st.columns(2)
    for i,col in enumerate(COLS):
        initial = "" if index is None else str(data.loc[index,col])
        values[col] = fields[i%2].text_input(col.title(),initial,key=f"{index}-{col}")
    if index is not None and st.checkbox("Reveal source class"):
        st.info(f"Unedited row {index} · class {data.loc[index,'class']}. Edits change the input only.")
    if not st.button("Analyse measurements",type="primary"):
        return
    try:
        row = validate(values)
        if list(bundle["pipeline"].feature_names_in_) != COLS:
            raise ValueError("Unexpected model schema.")
        outside = [c for c in COLS if not bundle["minimum"][c] <= row.at[0,c] <= bundle["maximum"][c]]
        if outside:
            st.warning("Outside development range · "+", ".join(outside)+". Interpret with caution.")
        model = bundle["pipeline"]
        label = int(model.predict(row)[0])
        score = model.predict_proba(row)[0,label]
        changes = {}
        for c in COLS:
            alternative = row.copy()
            alternative[c] = bundle["median"][c]
            changes[c] = score-model.predict_proba(alternative)[0,label]
    except (ValueError,OverflowError,FloatingPointError) as error:
        st.error(str(error))
        return
    a,b = st.columns(2)
    a.metric("Predicted class",str(label))
    b.metric("Model score",f"{score:.3f}")
    st.caption("Uncalibrated support for the predicted class. Dataset examples can include training rows.")
    st.subheader("What changed the vote?")
    st.bar_chart(pd.Series(changes,name="Score difference"),color="#37D6A2",horizontal=True)
    st.write("Each bar subtracts the score after replacing one measurement with its development median. Positive bars indicate support. Zero means this check left the score unchanged.")

def main():
    st.set_page_config(page_title="CASH DNA",layout="wide")
    st.html("""<style>.block-container{max-width:1140px;padding-top:3rem}
    [data-testid=stMetric]{border-top:2px solid #43dbaa;padding:12px;background:#132538;border-radius:6px}
    table.dataframe{display:block;overflow:auto;max-width:100%;font-size:.88rem}
    .dataframe td,.dataframe th{padding:6px 11px;border:1px solid #304456}
    .dataframe th{color:#efcc84} h1{letter-spacing:-.04em}</style>""")
    st.sidebar.title("CASH DNA")
    st.sidebar.caption("BANKNOTE INTELLIGENCE LAB")
    page = st.sidebar.radio("Workspace",["Overview","Live Prediction","Model Performance","ML Notebook"])
    st.sidebar.info("Educational prototype for extracted measurements only. No photo analysis or certified authentication. UCI does not specify the class code key.")
    if page=="ML Notebook":
        notebook()
        return
    bundle = load_model()
    metrics = json.loads((R/"metrics.json").read_text())
    st.caption("CASH DNA    /    BANKNOTE INTELLIGENCE LAB")
    st.title("Reading the patterns in cash" if page=="Overview" else page)
    if page=="Live Prediction":
        prediction(bundle)
        return
    st.write("Locked model · **"+bundle["winner"]+"**")
    for column,key in zip(st.columns(3),["accuracy","macro_f1","auc"]):
        column.metric({"accuracy":"Test accuracy","macro_f1":"Macro F1","auc":"ROC AUC"}[key],f"{metrics[key]:.4f}")
    if page=="Overview":
        st.markdown("""Counterfeits erode trust in cash. Can four image measurements separate two specimen classes? Explore the evidence and inspect one model decision at a time.

### From camera to classification
[Volker Lohweg · UCI · CC BY 4.0](https://doi.org/10.24432/C55P57) supplied 1,372 records from genuine and forged specimens. Wavelet variance measures spread, skewness measures asymmetry, curtosis describes tail weight and entropy reflects image irregularity.

**01**  Check identities and reserve the test set.  
**02**  Compare neighbours, trees and forests across five folds.  
**03**  Lock one pipeline and evaluate on unseen vectors.

The output is class 0 or 1. A single camera study cannot establish performance on other currencies or devices.""")
        st.image(str(R/"classes.png"))
    else:
        st.json(metrics)
        for title,file in [("Development comparison","comparison"),("Search winners by representation","features"),
                           ("Validation folds • test_ denotes fold validation","folds"),("Held-out report","report")]:
            st.subheader(title)
            st.dataframe(pd.read_csv(R/(file+".csv")),hide_index=True,use_container_width=True)
        st.image(str(R/"evaluation.png"))
        st.subheader("Global sensitivity")
        st.image(str(R/"importance.png"))
        st.write("Larger drops mean shuffling that input disrupted validation predictions more. Related measurements may share information.")

if __name__=="__main__":
    main()
