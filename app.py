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

from artwork import icon, brand, banknote, uri
from sklearn.metrics import roc_curve

NAMES = ['Variance','Skewness','Curtosis','Entropy']
NOTES = ['Spread of wavelet coefficients','Asymmetry of the wavelet distribution',
         'Tail weight of the wavelet distribution (kurtosis)','Irregularity in the source image']
PAGES = {'Overview':'Overview','Live Prediction':'Laboratory','Model Performance':'Intelligence','ML Notebook':'ML Notebook'}

html = st.html

def switch(page):
    st.session_state.section = page

def heading(label,title,body=''):
    html(f'<div class="eyebrow">{label}</div><h1 class="title">{title}</h1><p class="lead">{body}</p>')

def sub(label,title):
    html(f'<div class="section"><small>{label}</small><h2>{title}</h2></div>')

def symbol(key):
    return uri(icon(key).replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ').replace('currentColor','#64e4b8'))

def score_strip(values):
    html('<div class="stats">'+''.join(f'<div><img alt="" src="{symbol(key)}"><span>{label}</span><strong>{value}</strong><em>{desc}</em></div>'
        for key,label,value,desc in values)+'</div>')

def menu():
    css = (ROOT/'style.css').read_text(encoding='utf8')
    for i,name in enumerate(['overview','lab','model','book'],1):
        src = uri(icon(name).replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" '))
        css += f'.st-key-section label:nth-of-type({i}) p:before {{ mask-image:url("{src}"); }}'
    html('<style>'+css+'</style>')
    with st.container(key='mast'):
        left,right=st.columns([.32,.68],vertical_alignment='center')
        left.html(f'<div class="word"><img src="{brand()}" alt=""/>CASH<span>DNA</span></div>')
        return right.radio('Workspace',list(PAGES),format_func=PAGES.get,horizontal=True,
                           label_visibility='collapsed',key='section')

def overview(data,comp,metrics):
    tuned = comp.loc['KNN tuned']
    with st.container(key='intro'):
        copy,art=st.columns([.51,.49],vertical_alignment='center')
        with copy:
            html("""<div class="eyebrow">Banknote intelligence lab</div>
            <h1 class="question">Can the hidden statistical <i>fingerprint</i> of a banknote reveal its identity?</h1>
            <p class="lead">Explore how four measurements from a banknote image become a classification, then see what shaped the vote.</p>""")
            st.button('Open laboratory',icon=':material/arrow_forward:',type='primary',on_click=switch,args=('Live Prediction',))
        art.html(f"""<div class="art"><div class="scope"><img alt="Illustrative CASH DNA specimen with a fingerprint seal" src="{banknote()}"/>
        <b></b><b></b><b></b><b></b><div class="beam"></div></div><div class="plate">FIG. 01 &nbsp; / &nbsp; ILLUSTRATIVE SPECIMEN</div></div>""")
    score_strip([('data','UCI records',f'{len(data):,}','Banknote specimens'),
                 ('layers','Input features',len(COLS),'Numerical descriptors'),
                 ('pulse','CV accuracy',f'{tuned.accuracy:.2%}','Five-fold mean · KNN'),
                 ('target','Test accuracy',f'{metrics["accuracy"]:.0%}',f'{metrics["correct"]} of {metrics["correct"]+metrics["incorrect"]} correct')])
    sub('01 / Evidence','Reading the patterns in cash')
    st.markdown('Counterfeits cause losses and erode trust. Can measurements of texture separate two groups of specimens? An industrial camera captured the images. The [UCI study by Volker Lohweg](https://doi.org/10.24432/C55P57) supplies four summaries per record under CC BY 4.0.')
    cards=''
    for j,(name,note) in enumerate(zip(NAMES,NOTES)):
        counts,_=np.histogram(data[COLS[j]],bins=32)
        bars=''.join(f'<i style="height:{max(2,int(100*v/counts.max()))}%"></i>' for v in counts)
        cards+=f'<article><div class="hist">{bars}</div><h3>{name}</h3><p>{note}.</p></article>'
    html(f'<div class="features">{cards}</div>')
    st.caption('Original UCI distributions · 32 bins per feature, scaled to each peak. The model uses extracted measurements only.')
    sub('02 / Method','From specimen to decision')
    split=pd.read_csv(R/'split.csv')
    sizes=split.partition.value_counts()
    steps=[('Audit',f'{len(data)-len(split)} repeated rows excluded'),('Partition',f'{sizes.development:,} development · {sizes.test} test'),
           ('Compare','Three classifiers · five folds'),('Explain','Neighbour votes and feature sensitivity')]
    html('<div class="steps">'+''.join(f'<div><small>0{i}</small><b>{a}</b><p>{b}</p></div>' for i,(a,b) in enumerate(steps,1))+'</div>')
    st.write('The selected KNN pipeline uses the four original inputs. Perfect performance on this one holdout cannot establish reliability on unfamiliar currencies or cameras.')
    st.button('Explore model intelligence',on_click=switch,args=('Model Performance',),icon=':material/monitoring:')

def range_chart(row,bundle):
    parts=[]
    for c in COLS:
        lo,hi=bundle['minimum'][c],bundle['maximum'][c]
        x=row.at[0,c]
        pct=max(0,min(100,(x-lo)/(hi-lo)*100))
        color='mint' if lo<=x<=hi else 'gold'
        parts.append(f'<div class="measure"><b>{c.title()}</b><strong class="{color}">{x:.6g}</strong>'
                     f'<div class="track"><i class="{color}" style="left:{pct}%"></i></div>'
                     f'<em>{lo:.3f}</em><em>{hi:.3f}</em></div>')
    html('<div class="ranges">'+''.join(parts)+'</div>')

def impact(series,local=False):
    peak=max(.001,series.abs().max())
    body=''
    for name,val in series.items():
        w=abs(val)/peak*(49 if local else 100)
        pos=(50 if val>=0 else 50-w) if local else 0
        body+=f'<div><b>{name.title()}</b><span><i style="left:{pos}%;width:{w}%;background:var(--{"gold" if val<0 else "mint"})"></i></span><strong>{val:+.3f}</strong></div>'
    html(f'<div class="impact {"local" if local else ""}">{body}</div>')

def prediction(bundle,data):
    heading('01 / Live experiment','Authentication laboratory','Choose a source record or enter its four numerical measurements. Photographs are not accepted.')
    with st.container(key='bench'):
        left,right=st.columns([1.1,1],gap='large')
        with left:
            st.subheader('Specimen inputs')
            index=st.selectbox('UCI source row · zero based',list(data.index),index=None,placeholder='Manual entry or choose a record')
            fields=st.columns(2)
            values={}
            for i,c in enumerate(COLS):
                initial='' if index is None else str(data.loc[index,c])
                values[c]=fields[i%2].text_input(NAMES[i],initial,key=f'{index}-{c}',placeholder='Enter value',help=NOTES[i])
            run=st.button('Analyse measurements',icon=':material/center_focus_strong:',type='primary',use_container_width=True)
            if index is not None and st.checkbox('Reveal source class'):
                st.info(f"Original row {index} · class {data.loc[index,'class']}. This label applies to the unedited record.")
        with right:
            st.subheader('Feature profile')
            try:
                row=validate(values)
            except ValueError:
                st.session_state.pop('reading',None)
                if run or any(v.strip() and not valid_number(v) for v in values.values()):
                    st.error('Enter four finite numbers. Use a decimal point and leave out units.')
                html('<div class="guide">'+''.join(f'<div><b>{name}</b><p>{note}</p></div>' for name,note in zip(NAMES,NOTES))+'</div>')
                st.caption('Complete all four fields to compare values with the development ranges.')
                return
            range_chart(row,bundle)
            st.caption('Markers show the current values against development minima and maxima. Values beyond either limit sit at the edge.')
            outside=[c for c in COLS if not bundle['minimum'][c]<=row.at[0,c]<=bundle['maximum'][c]]
            if outside:
                st.warning('Outside development range · '+', '.join(outside)+'. Interpret the vote cautiously.')
    identity=(index,*values.values())
    if st.session_state.get('reading',{}).get('id')!=identity:
        st.session_state.pop('reading',None)
    if run:
        model=bundle['pipeline']
        if list(model.feature_names_in_)!=COLS:
            st.error('Model input names do not match the four measurements.')
            return
        scan=st.empty()
        scan.html('<div class="scan">Comparing neighbours</div>')
        try:
            label=int(model.predict(row)[0])
            score=model.predict_proba(row)[0,label]
            changes={}
            for c in COLS:
                alternative=row.copy()
                alternative[c]=bundle['median'][c]
                changes[c]=score-model.predict_proba(alternative)[0,label]
            st.session_state.reading=dict(id=identity,label=label,score=score,changes=changes)
        except (ValueError,OverflowError,FloatingPointError):
            st.error('The model could not process this combination. Check the magnitude and units of the measurements.')
            return
        finally:
            scan.empty()
    if 'reading' in st.session_state:
        result=st.session_state.reading
        left.markdown('[View classification result ↓](#classification-result)')
        html('<div id="classification-result"></div>')
        with st.container(key='result'):
            a,b=st.columns([.85,1.15],gap='large')
            with a:
                html('<div class="eyebrow">Classification result</div>')
                one,two=st.columns(2)
                one.metric('Predicted class',str(result['label']))
                two.metric('Model score',f"{result['score']:.3f}")
                k=bundle['pipeline']['model'].n_neighbors
                st.write(f"{round(result['score']*k)} of {k} neighbours voted for class {result['label']}.")
                st.caption('The score measures agreement, not calibrated probability. UCI examples can include training records.')
            with b:
                st.subheader('What changed the vote?')
                impact(pd.Series(result['changes']),True)
                st.caption('Original score minus the score after replacing one value with its development median. Positive values support the decision. Zero means the vote stayed the same.')

def valid_number(value):
    try:
        return np.isfinite(float(value))
    except (ValueError,OverflowError):
        return False

def table(df):
    st.dataframe(df,hide_index=True,use_container_width=True)

def diagnostics():
    cm=pd.read_csv(R/'matrix.csv',index_col=0).values
    p=pd.read_csv(R/'predictions.csv')
    fpr,tpr,_=roc_curve(p.actual,p.score_1)
    path=' '.join(f'{48+245*x},{183-162*y}' for x,y in zip(fpr,tpr))
    matrix=''.join(f'<span>{i}</span><b>{cm[i,0]}</b><b>{cm[i,1]}</b>' for i in range(2))
    chart=f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 226" role="img" aria-label="ROC curve based on held-out scores">
        <path d="M48 21H293V183H48ZM48 102H293M170.5 21V183" fill="none" stroke="#30404c"/>
        <path d="M48 183L293 21" stroke="#c9ac70" stroke-dasharray="5 5"/>
        <polyline points="{path}" fill="none" stroke="#58e2b3" stroke-width="3"/>
        <g fill="#b6c7d2" font-size="12" text-anchor="middle">
        <text x="32" y="25">1</text><text x="32" y="106">.5</text><text x="32" y="187">0</text>
        <text x="48" y="201">0</text><text x="170" y="201">.5</text><text x="293" y="201">1</text>
        <text x="170" y="221">False positive rate</text><text transform="translate(12 102) rotate(-90)">True positive rate</text></g></svg>"""
    html(f"""<div class="diag">
        <article><h3>Confusion matrix</h3><p>Rows · observed &nbsp; / &nbsp; columns · predicted</p>
        <div class="matrix"><span></span><span>0</span><span>1</span>{matrix}</div></article>
        <article><h3>ROC curve</h3><p>Class 1 positive · dashed line shows chance</p>
        <img class="roc" src="{uri(chart)}" alt="Held-out ROC, true positive rate against false positive rate">
        </article></div>""")

def intelligence(bundle,comp,m):
    heading('02 / Experiment results','Model intelligence',f"Selected on development macro F1 · {bundle['winner']} · {m['correct']} correct and {m['incorrect']} incorrect on the held-out set.")
    with st.container(key='metrics'):
        for col,k in zip(st.columns(5),['accuracy','precision','recall','f1','auc']):
            col.metric({'auc':'ROC AUC','f1':'F1'}.get(k,k.title()),f'{m[k]:.4f}')
    st.caption('Held-out metrics · precision, recall and F1 use class 1 as positive. A single split cannot establish real-world reliability.')
    sub('01 / Selection','Development comparison')
    labels={'KNN':'K-nearest neighbours','Tree':'Decision tree','Forest':'Random forest'}
    rows=''
    for name,label in labels.items():
        orig=comp.loc[name+' default']
        best=comp.loc[name+' tuned']
        rows+=f'<div><b>{label}</b><span>{orig.accuracy:.2%}</span><strong>{best.accuracy:.2%}</strong><span>{best.gap*100:+.2f} pp</span></div>'
    html('<div class="compare"><div><b>Classifier</b><span>Default</span><span>Tuned</span><span>Gap</span></div>'+rows+'</div>')
    st.caption('Five-fold mean accuracy · gap is tuned training minus validation accuracy in percentage points. SD describes variation across folds.')
    display=comp.reset_index()[['candidate','train','accuracy','gap','accuracy_sd','precision','recall','f1','f1_sd','seconds','complexity']]
    display.columns=['Candidate','Train','CV accuracy','Gap','Accuracy SD','Precision','Recall','Macro F1','F1 SD','Seconds','Complexity']
    table(display.round(5))
    sub('02 / Validation','Individual folds')
    fold=pd.read_csv(R/'folds.csv')
    wide=fold.pivot(index='candidate',columns='fold',values='test_accuracy').reindex(comp.index)
    wide.columns=[f'Fold {i}' for i in wide.columns]
    table(wide.round(5).rename_axis('Candidate').reset_index())
    st.subheader('Hyperparameter search')
    algo=st.selectbox('Search results',list(labels),format_func=labels.get)
    grid=pd.read_csv(R/f'grid_{algo}.csv')
    params=[c for c in grid if c.startswith('param_model__')]
    grid['Inputs']=np.where(grid.param_products=='passthrough','Original','With products')
    st.caption(f'{len(grid)} configurations · ordered by mean validation macro F1. An unrestricted tree depth is shown as None.')
    grid=grid.sort_values('rank_test_f1',kind='stable')[['Inputs']+params+['mean_test_f1','std_test_f1','mean_test_accuracy']]
    grid.columns=['Inputs']+[c.split('__')[-1].replace('_',' ').title() for c in params]+['Macro F1','F1 SD','Accuracy']
    table(grid.round(5).fillna('None'))
    sub('03 / Holdout','Test diagnostics')
    diagnostics()
    st.subheader('Held-out report')
    table(pd.read_csv(R/'report.csv',index_col=0).rename_axis('Class / average').reset_index())
    sub('04 / Interpretation','Global sensitivity')
    a,b=st.columns(2,gap='large')
    with a:
        imp=pd.read_csv(R/'importance.csv').mean().sort_values(ascending=False)
        impact(imp)
        st.caption('Mean drop in validation macro F1 when one feature is shuffled. Larger losses indicate greater reliance. Related features can share information.')
    with b:
        st.subheader('Where did KNN fail?')
        oof=pd.read_csv(R/'oof.csv')
        wrong=oof[oof.KNN!=oof['class']]
        st.write(f"{len(wrong)} out-of-fold mistakes across {len(oof):,} development rows. The same folds informed tuning.")
        for _,r in wrong.iterrows():
            st.write(f"Row {int(r.row)} · observed {int(r['class'])} → predicted {int(r.KNN)} · variance {r.variance:g}")
        st.caption('Unusually low variance for class 0 may help explain row 349. These development errors remain even with a perfect test result.')

def notebook():
    book = json.loads((ROOT/"notebooks/CASH_DNA.ipynb").read_text(encoding="utf8"))
    st.link_button("Open in Google Colab", "https://colab.research.google.com/github/kenzyyy132/CASH-DNA/blob/main/notebooks/CASH_DNA.ipynb")
    short=['Problem','Integrity','Exploration','Preprocessing','Baselines','Grid search','Errors','Model lock','Evaluation','Local XAI','Conclusion']
    html('<nav class="toc" aria-label="Notebook contents">'+''.join(
        f'<a href="#part-{i}"><b>{i+1:02}</b>{name}</a>' for i,name in enumerate(short))+'</nav>')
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
        st.code(source,language="python",line_numbers=True,wrap_lines=True)
        for output in cell["outputs"]:
            data = output.get("data",{})
            if "image/png" in data:
                st.image(base64.b64decode("".join(data["image/png"])))
            elif "text/html" in data:
                st.html('<div class="output">'+''.join(data['text/html'])+'</div>')
            else:
                st.code("".join(output.get("text",data.get("text/plain",[]))),language=None,wrap_lines=True)


def main():
    st.set_page_config(page_title='CASH DNA · Banknote Intelligence Lab',layout='wide',initial_sidebar_state='collapsed')
    page=menu()
    if page=='ML Notebook':
        with st.container(key='paper'):
            notebook()
    else:
        bundle=load_model()
        m=json.loads((R/'metrics.json').read_text())
        comp=pd.read_csv(R/'comparison.csv',index_col='candidate')
        data=pd.read_csv(ROOT/'data/data_banknote_authentication.txt',names=COLS+['class'])
        if page=='Overview':
            overview(data,comp,m)
        elif page=='Live Prediction':
            prediction(bundle,data)
        else:
            intelligence(bundle,comp,m)
    html('<footer class="disclosure">CASH DNA &nbsp; / &nbsp; Educational prototype for extracted features only. UCI does not specify which code means genuine. This tool cannot certify currency.</footer>')

if __name__=='__main__':
    main()
