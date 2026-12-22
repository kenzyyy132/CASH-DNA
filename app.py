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

@st.cache_resource(show_spinner="CASH DNA · Loading the saved KNN pipeline…")
def load_model():
    return joblib.load(R/"model.joblib")

def class_name(code):
    return {0: 'Genuine', 1: 'Forged'}[int(code)]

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

# A running Streamlit worker may still hold the previous comparison table.
import study_views
if not hasattr(study_views, 'MODEL_NAMES'):
    from importlib import reload
    reload(study_views)

from study_views import MEANINGS, distribution, explorer, validation_table, model_study, errors_and_report
from artwork import icon, uri
from branding import VISUALS, cover, footer, masthead, team_panel, visual


NAMES = ['Variance','Skewness','Curtosis','Entropy']
NOTES = ['How spread out the image details are',
         'Whether the values lean more to one side',
         'How common extreme values are (kurtosis)',
         'How unpredictable the image pattern is']
PAGES = {'Overview':'Overview','Dataset Explorer':'Dataset','Live Prediction':'Laboratory','Model Performance':'Intelligence','ML Notebook':'ML Notebook'}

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
    css = css.replace('ENGRAVED_PATTERN',visual('engraving')).replace('FOLDED_NOTE',visual('fold'))
    for i,name in enumerate(['overview','data','lab','model','book'],1):
        src = uri(icon(name).replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" '))
        css += f'.st-key-section label:nth-of-type({i}) p:before {{ mask-image:url("{src}"); }}'
    html('<style>'+css+'</style>')
    with st.container(key='mast'):
        left,right=st.columns([.24,.76],vertical_alignment='center')
        left.html(masthead())
        return right.radio('Workspace',list(PAGES),format_func=PAGES.get,horizontal=True,
                           label_visibility='collapsed',key='section')

def notes_scene():
    # Embed the local illustration once. Each layer has its own path and speed.
    return f"""<div class="flight" aria-hidden="true" style="--paper:url('{visual('specimen')}')">
        <i class="far"></i><i class="high"></i><i class="main-note"></i><i class="near"></i><i class="flyby"></i>
    </div>"""


def go(label, page, key, primary=False):
    st.button(label, key=key, on_click=switch, args=(page,),
              type='primary' if primary else 'secondary',use_container_width=True)


def overview(data, comp, metrics, bundle):
    tuned = comp.loc['KNN tuned']
    model = bundle['pipeline']['model']
    split = pd.read_csv(R/'split.csv')
    sizes = split.partition.value_counts()
    clean = data.loc[split.row]
    with st.container(key='intro'):
        copy, art = st.columns([.50,.50],vertical_alignment='center')
        with copy:
            html("""<div class="eyebrow">CASH <span>DNA</span></div>
            <h1 class="question">EVERY BANKNOTE HAS A <i>FINGERPRINT.</i></h1>
            <p class="lead">Discover the hidden statistical patterns behind banknote classification through explainable machine learning.</p>""")
            with st.container(key='actions'):
                one,two = st.columns(2)
                with one:
                    go('Open laboratory','Live Prediction','start',True)
                with two:
                    go('Explore notebook','ML Notebook','study')
            html('<a class="meet" href="#team">Meet the team ↓</a>')
        art.html(f"""<div class="art" role="img" aria-label="Decorative CASH DNA banknotes">
            <div class="halo"></div><img class="bundles" alt="" src="{visual('bundles')}">{notes_scene()}
            <div class="plate">CASH DNA &nbsp; / &nbsp; SPECIMEN SERIES &nbsp; 01</div></div>""")
    score_strip([('data','UCI records',f'{len(data):,}',f'{len(clean):,} distinct rows'),
                 ('layers','Image features',len(COLS),f'{data["class"].nunique()} target classes'),
                 ('pulse','KNN validation',f'{tuned.accuracy:.2%}','Five-fold average'),
                 ('target','Test accuracy',f'{metrics["accuracy"]:.0%}',f'{metrics["correct"]} of {metrics["correct"]+metrics["incorrect"]} correct')])

    sub('01 / The question','Reading the patterns in cash')
    st.markdown('**Can four numbers capture enough of a banknote’s texture to predict its class?**')
    left,right = st.columns([1.1,1],gap='large')
    with left:
        st.write('A counterfeit can leave a shopkeeper with a loss. Two notes that look alike can have different textures. Could those differences help a reviewer decide which specimens need closer inspection?')
        st.write('We chose this problem because it lets us follow a decision from four measurements to a vote. A wavelet transform picks out image details at different scales. Our Machine Learning coursework gave us a way to test the idea. We cleaned the data, compared three classifiers on the same examples and checked the best one on unseen rows.')
        st.write('**What we can claim** · Class 0 = Genuine, Class 1 = Forged. This teaching tool cannot verify a photograph or certify cash.')
    with right:
        st.subheader('Inside the collection')
        st.markdown('[Volker Lohweg · UCI Banknote Authentication](https://doi.org/10.24432/C55P57) · CC BY 4.0. An industrial camera recorded the images.')
        html(f'<div class="cleanflow"><div>{len(data):,}<small>Original</small></div><b>→</b><div>−{len(data)-len(clean)}<small>Duplicates</small></div><b>→</b><div>{len(clean):,}<small>Distinct</small></div></div>')
        distribution(clean)
        st.write(f'**{sizes.development:,}** for development &nbsp; / &nbsp; **{sizes.test}** reserved for the final test')
    st.caption('Original UCI records · First five rows. The four measurements are the inputs (X). Class is the target (y).')
    st.dataframe(data.head(),hide_index=True,use_container_width=True)
    go('Explore the dataset','Dataset Explorer','data_link')

    sub('02 / Image evidence','Four ways to describe a pattern')
    cards = ''
    for j, (name,note) in enumerate(zip(NAMES,MEANINGS)):
        values = data[COLS[j]]
        counts,_ = np.histogram(values,bins=26)
        bars = ''.join(f'<i style="height:{max(1,int(100*v/counts.max()))}%"></i>' for v in counts)
        title = 'Curtosis (kurtosis)' if j==2 else name
        cards += f"""<article><small>0{j+1} / {name.upper()}</small>
           <img class="motif" alt="Decorative {name} pattern" src="{visual(COLS[j])}"><div class="hist">{bars}</div>
           <div class="limits"><span>{values.min():.2f}</span><span>{values.max():.2f}</span></div>
           <h3>{title}</h3><p>{note}</p><small>Row 0 · {values.iloc[0]:g}</small></article>"""
    html(f'<div class="features">{cards}</div>')
    st.caption('Gold lines are illustrations. Each bar histogram shows the original records from low to high. A tall bar means many examples fall in that range. Heights are scaled separately.')

    sub('03 / Method','From raw data to a decision')
    steps = [('Dataset','Read the UCI rows'),('Cleaning','Remove repeats'),('EDA','Explore patterns'),
             ('Preprocessing','Scale KNN inputs'),('Training','Fit three models'),('Cross-validation','Rotate five folds'),
             ('Tuning','Compare settings'),('Evaluation','Test the winner once'),('Prediction','Count nearby votes'),('XAI','Explain the result')]
    html('<div class="journey">'+''.join(f'<div><small>{i:02}</small><b>{a}</b><p>{b}</p></div>' for i,(a,b) in enumerate(steps,1))+'</div>')
    sub('04 / Development','Which model should we choose?')
    a,b = st.columns(2,gap='large')
    with a:
        validation_table(comp)
    with b:
        st.subheader('Selected · K-nearest neighbours')
        st.write(f"KNN had the highest validation macro F1 ({tuned.f1:.4f}). This score balances precision and recall and gives each class equal weight. We chose the model before opening the final test set.")
        st.write(f"**k = {model.n_neighbors}** · {model.weights} weights · {model.metric} distance (p = {model.p}). StandardScaler puts the four inputs on comparable scales. Each neighbour has one vote.")
        go('Inspect model intelligence','Model Performance','model_link')
    sub('05 / Held-out test','What happened on unseen rows?')
    test_results(metrics)
    sub('06 / Explainable AI','What shaped the decision?')
    a,b = st.columns(2,gap='large')
    with a:
        st.subheader('Overall · permutation importance')
        impact(pd.read_csv(R/'importance.csv').mean().sort_values(ascending=False))
        st.caption('Shuffle one feature and measure the drop in validation macro F1. A longer bar means the model relied more on that feature.')
    with b:
        local = pd.read_csv(R/'local.csv',index_col='row')
        index = local.abs().max(axis=1).idxmax()
        example = pd.read_csv(R/'predictions.csv',index_col='row').loc[index]
        feature = local.loc[index].abs().idxmax()
        score = example.score_1 if example.predicted == 1 else 1-example.score_1
        changed = score-local.loc[index,feature]
        st.subheader(f'One decision · UCI row {index}')
        st.write(f"KNN predicted class {int(example.predicted)} ({class_name(example.predicted)}) with a vote score of {score:.3f}. The recorded class was {int(example.actual)} ({class_name(example.actual)}).")
        st.write(f"Replacing only {feature} with its development median changed the score for that class to {changed:.3f}. This tells us how much that value mattered for this row.")
        st.button('Try this record in the laboratory', on_click=open_example, args=(int(index),),type='primary')


    html(team_panel())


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

def open_example(index):
    st.session_state.example = index
    switch('Live Prediction')


def prediction(bundle,data):
    heading('02 / Live experiment','Authentication laboratory','Choose a UCI row or enter four numbers. The K-nearest neighbours (KNN) model puts the measurements on the same scale and finds the three closest training rows.')
    with st.container(key='bench'):
        left,right=st.columns([1.1,1],gap='large')
        with left:
            st.subheader('Specimen inputs')
            index=st.selectbox('UCI row (starts at 0)',list(data.index),index=st.session_state.get('example'),placeholder='Manual entry or choose a record')
            fields=st.columns(2)
            values={}
            for i,c in enumerate(COLS):
                initial='' if index is None else str(data.loc[index,c])
                values[c]=fields[i%2].text_input(NAMES[i],initial,key=f'{index}-{c}',placeholder='Enter value',help=NOTES[i])
            run=st.button('Analyse measurements',icon=':material/center_focus_strong:',type='primary',use_container_width=True)
            if index is not None and st.checkbox('Reveal source class'):
                st.info(f"Original row {index} · class {data.loc[index,'class']} ({class_name(data.loc[index,'class'])}). This label applies to the unedited record.")
        with right:
            st.subheader('Feature profile')
            html(f'<div class="reader"><img src="{visual("inspection")}" alt="Illustrated inspection lens and fictional note"><div>NUMERICAL INPUT ONLY<br><small>Illustration · No photo scan</small></div></div>')
            try:
                row=validate(values)
            except ValueError:
                st.session_state.pop('reading',None)
                if run or any(v.strip() and not valid_number(v) for v in values.values()):
                    st.error('Enter four finite numbers. Use a decimal point and leave out units.')
                html('<div class="guide">'+''.join(f'<div><b>{name}</b><p>{note}</p></div>' for name,note in zip(NAMES,NOTES))+'</div>')
                st.caption('Enter all four values to see where they fall in the dataset.')
                return
            range_chart(row,bundle)
            st.caption('Each dot shows your value between the lowest and highest development values. Values outside this range sit at the edge.')
            outside=[c for c in COLS if not bundle['minimum'][c]<=row.at[0,c]<=bundle['maximum'][c]]
            if outside:
                st.warning('Outside the range used to build the model · '+', '.join(outside)+'. This prediction may be unreliable.')
    identity=(index,*values.values())
    if st.session_state.get('reading',{}).get('id')!=identity:
        st.session_state.pop('reading',None)
    if run:
        model=bundle['pipeline']
        if list(model.feature_names_in_)!=COLS:
            st.error('Model input names do not match the four measurements.')
            return
        scan=left.empty()
        scan.html(f'<div class="arrival">{notes_scene()}<span>Comparing numbers…</span></div>')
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
        if run:
            scan.html(f"""<div class="arrival">{notes_scene()}
                <span>Class {result['label']} ({'Genuine' if result['label'] == 0 else 'Forged'}) · Score {result['score']:.3f}</span></div>""")
        left.markdown('[View classification result ↓](#classification-result)')
        html('<div id="classification-result"></div>')
        with st.container(key='result'):
            a,b=st.columns([.85,1.15],gap='large')
            with a:
                html('<div class="eyebrow">Classification result</div>')
                one,two=st.columns(2)
                one.metric('Predicted class',f"{result['label']} · {class_name(result['label'])}")
                two.metric('Model score',f"{result['score']:.3f}")
                k=bundle['pipeline']['model'].n_neighbors
                st.write(f"{round(result['score']*k)} of {k} neighbours voted for class {result['label']}.")
                st.caption('The uncalibrated score is the share of votes for this class. Even 1.000 only means all three agreed. Sample rows may include training data.')
            with b:
                st.subheader('What changed the vote?')
                changes = pd.Series(result['changes'])
                st.caption('We replace one value at a time with its middle value (median) and check the votes again.')
                impact(changes, True)
                if changes.abs().max() == 0:
                    st.write('None of these swaps changed the vote. The features can still matter together.')
                else:
                    feature = changes.abs().idxmax()
                    before = round(result['score'] * k)
                    after = round((result['score'] - changes[feature]) * k)
                    st.write(f"Changing {feature} moved the vote for class {result['label']} from {before} to {after} out of {k}.")
                    st.caption('Green means the original value helped this class. Gold means it reduced the score. Zero means no change.')

def valid_number(value):
    try:
        return np.isfinite(float(value))
    except (ValueError,OverflowError):
        return False

def test_results(metrics):
    correct = metrics['correct']
    total = correct + metrics['incorrect']
    cm = pd.read_csv(R/'matrix.csv', index_col=0).values
    html(f"""<div class="diag">
        <article><h3>Confusion matrix</h3><p>Rows show the actual class. Columns show the prediction. 0 = Genuine, 1 = Forged.</p>
        <div class="matrix"><span></span><span>0</span><span>1</span>
        <span>0</span><b>{cm[0,0]}</b><b>{cm[0,1]}</b>
        <span>1</span><b>{cm[1,0]}</b><b>{cm[1,1]}</b></div></article>
        <article><h3>{correct} of {total} correct</h3>
        <p>The green diagonal counts correct answers. The other two boxes count mistakes.</p>
        <p><b>Accuracy</b> · How often was the prediction right?</p>
        <p><b>Precision</b> · Of the rows predicted as 1, how many really were 1?</p>
        <p><b>Recall</b> · Of all actual 1s, how many did KNN find?</p>
        <p><b>F1</b> · A single score that balances precision and recall.</p></article></div>""")
    with st.container(key='metrics'):
        for col, name in zip(st.columns(4), ['accuracy','precision','recall','f1']):
            col.metric(name.title(), f'{metrics[name]:.4f}')
    st.caption('1.0000 means 100% on this test. New banknotes may give different results.')


def comparison(comp):
    models = {
        'KNN': 'K-nearest neighbours uses the votes of the three closest rows.',
        'Tree': 'A decision tree asks one yes/no question at a time.',
        'Forest': 'A random forest combines votes from many trees.'
    }
    cards = ''
    for name, description in models.items():
        row = comp.loc[name + ' tuned']
        title = {'KNN':'KNN', 'Tree':'Decision tree', 'Forest':'Random forest'}[name]
        cards += f"""<article><h3>{title}</h3><p>{description}</p>
            <strong>{row.accuracy:.2%}</strong><div><i style="width:{row.accuracy:.4%}"></i></div>
            <small>Macro F1 &nbsp; {row.f1:.4f}</small></article>"""
    html(f'<div class="models">{cards}</div>')
    st.caption('Bars show average validation accuracy from 0 to 100%. Macro F1 gives the two classes equal weight.')
    st.write('**Why KNN?** It had the highest average macro F1. We chose it before checking the test set.')


def intelligence(comp, metrics):
    heading('03 / Results','Model intelligence','In five-fold cross-validation, each model trains on four parts of the data and predicts the fifth. Each part gets a turn as the validation set.')
    sub('01 / Compare','How did the three models do after tuning?')
    comparison(comp)
    model_study(comp)
    sub('02 / Final test','How well did KNN predict new rows?')
    test_results(metrics)
    errors_and_report()
    sub('03 / Feature importance','Global sensitivity')
    st.write('Which measurements did KNN rely on most? We shuffled one column at a time and measured how much macro F1 fell.')
    importance = pd.read_csv(R/'importance.csv').mean().sort_values(ascending=False)
    impact(importance)
    st.caption(f'{importance.index[0].title()} had the largest effect on average. A single prediction can depend on different features.')


def notebook():
    book = json.loads((ROOT/"notebooks/CASH_DNA_Beginner.ipynb").read_text(encoding="utf8"))
    html(cover())
    st.caption('Read-only · Saved execution numbers, source and outputs. Copy a cell or open the full notebook in Colab. No code runs here.')
    st.link_button("Open in Google Colab", "https://colab.research.google.com/github/kenzyyy132/CASH-DNA/blob/main/notebooks/CASH_DNA_Beginner.ipynb")
    short=['Problem','Cleaning','Explore','Prepare','Defaults','Tuning','Save model','Test','Explain a vote','Prediction','Conclusion']
    study_notes = {
        2: 'Why remove repeats before splitting? Otherwise the same example could appear in both training and testing.',
        3: 'Start with the axes. Histograms show common values. Boxplots flag unusual ones. A scatter plot shows whether two features help separate the classes.',
        4: 'KNN measures distance. Scaling keeps a feature with large numbers from dominating just because of its units. We learn the scale from training rows only.',
        5: 'Compare each model before and after tuning on the same five folds.',
        6: 'GridSearchCV tries combinations of settings. We compare their average scores on the same five validation rounds, keeping test rows aside.',
        7: 'Saving the model and its preprocessing together means new inputs get the same treatment as the training rows.',
        9: 'Change just one input and predict again. A change in votes tells us that this value mattered for this example.'
    }
    html('<nav class="toc" aria-label="Notebook contents">'+''.join(
        f'<a href="#part-{i}"><b>{i+1:02}</b>{name}</a>' for i,name in enumerate(short))+'</nav>')
    number = 0
    for index, cell in enumerate(book["cells"]):
        source = "".join(cell["source"])
        if index == 0:  # The styled cover above presents the same academic credits.
            source = source[source.index("## 1. "):]
        if cell["cell_type"]=="markdown":
            for block in source.split("\n## "):
                if block.startswith('## ') or block.startswith('Conclusion') or (block and block[0].isdigit() and '. ' in block.splitlines()[0]):
                    title,_,body = block.removeprefix("## ").partition("\n")
                    st.header(title,anchor=f"part-{number}")
                    number += 1
                    if number in study_notes:
                        st.caption(study_notes[number])
                    if number == 8:
                        st.info('Reading the ROC curve · As we change the score needed to predict class 1, the curve shows how often we detect forged notes versus how often genuine notes are flagged. AUC measures how well the scores separate the classes. Here, 1.0 means every test 1 scored higher than every test 0.')
                    st.markdown(body)
                else:
                    st.markdown(block)
            continue
        html(f"""<div class="cellno">In [{cell['execution_count']}] &nbsp; · &nbsp; Python</div>""")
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
    st.set_page_config(page_title='CASH DNA · Banknote Intelligence Lab',page_icon=str(VISUALS/'favicon.png'),layout='wide',initial_sidebar_state='collapsed')
    page=menu()
    if page != "Live Prediction":
        st.session_state.pop("example", None)
    with st.container(key=f"view{list(PAGES).index(page)}"):
        content(page)


def content(page):
    if page=='ML Notebook':
        with st.container(key='paper'):
            notebook()
    else:
        bundle=load_model()
        m=json.loads((R/'metrics.json').read_text())
        comp=pd.read_csv(R/'comparison.csv',index_col='candidate')
        comp.index = comp.index.str.strip().str.replace('Decision Tree ', 'Tree ', regex=False).str.replace('Random Forest ', 'Forest ', regex=False)
        data=pd.read_csv(ROOT/'data/data_banknote_authentication.txt',names=COLS+['class'])
        if page=='Overview':
            overview(data,comp,m,bundle)
        elif page=='Dataset Explorer':
            heading('01 / Data lab','Dataset explorer','Trace one source row, compare the two classes or explore relationships between image features.')
            explorer(data,sub)
        elif page=='Live Prediction':
            prediction(bundle,data)
        else:
            intelligence(comp,m)
    html(footer())

if __name__=='__main__':
    main()
