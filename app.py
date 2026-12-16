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


NAMES = ['Variance','Skewness','Curtosis','Entropy']
NOTES = ['How spread out the image details are',
         'Whether the values lean more to one side',
         'How common extreme values are (kurtosis)',
         'How unpredictable the image pattern is']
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

def notes_scene():
    # One original illustration, reused at different distances.
    return f"""<div class="flight" aria-hidden="true" style="--paper:url('{banknote()}')">
        <i class="far"></i><i class="high"></i><i class="main-note"></i><i class="near"></i>
    </div>"""


def overview(data,comp,metrics):
    tuned = comp.loc['KNN tuned']
    with st.container(key='intro'):
        copy,art=st.columns([.51,.49],vertical_alignment='center')
        with copy:
            html("""<div class="eyebrow">Banknote intelligence lab</div>
            <h1 class="question">Can the hidden statistical <i>fingerprint</i> of a banknote reveal its identity?</h1>
            <p class="lead">Try a real UCI record. Four measurements go in, and the three closest examples vote for class 0 or 1.</p>""")
            st.button('Open laboratory',icon=':material/arrow_forward:',type='primary',on_click=switch,args=('Live Prediction',))
        art.html(f"""<div class="art" role="img" aria-label="Decorative CASH DNA banknotes">
        {notes_scene()}<div class="plate">CASH DNA &nbsp; / &nbsp; illustration only</div></div>""")
    score_strip([('data','UCI records',f'{len(data):,}','Banknote specimens'),
                 ('layers','Input features',len(COLS),'Image measurements'),
                 ('pulse','Validation accuracy',f'{tuned.accuracy:.2%}','Average of five rounds'),
                 ('target','Test accuracy',f'{metrics["accuracy"]:.0%}',f'{metrics["correct"]} of {metrics["correct"]+metrics["incorrect"]} correct')])
    sub('01 / Evidence','Reading the patterns in cash')
    st.markdown('Counterfeit detection is a classification problem. The [UCI dataset](https://doi.org/10.24432/C55P57) gives us four measurements from each banknote image. These are our **inputs (X)**. The **target (y)** is the recorded class, 0 or 1. UCI does not say which code means genuine.')
    cards=''
    for j,(name,note) in enumerate(zip(NAMES,NOTES)):
        counts,_=np.histogram(data[COLS[j]],bins=32)
        bars=''.join(f'<i style="height:{max(2,int(100*v/counts.max()))}%"></i>' for v in counts)
        cards+=f'<article><div class="hist">{bars}</div><h3>{name}</h3><p>{note}.</p></article>'
    html(f'<div class="features">{cards}</div>')
    st.caption('Read each histogram from low to high. Taller bars mean more records in that range.')
    sub('02 / Method','From specimen to decision')
    split=pd.read_csv(R/'split.csv')
    sizes=split.partition.value_counts()
    steps=[('Clean',f'{len(data)-len(split)} repeated rows excluded'),('Split',f'{sizes.development:,} development · {sizes.test} test'),
           ('Compare','Check three models over five rounds'),('Test','Check the winner on unseen records')]
    html('<div class="steps">'+''.join(f'<div><small>0{i}</small><b>{a}</b><p>{b}</p></div>' for i,(a,b) in enumerate(steps,1))+'</div>')
    st.write('KNN had the best validation score. It got every test row right, but a new camera or type of banknote could give different results.')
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
    heading('01 / Live experiment','Authentication laboratory','Choose a UCI row or enter four numbers. The K-nearest neighbours (KNN) model puts the measurements on the same scale and finds the three closest training rows.')
    with st.container(key='bench'):
        left,right=st.columns([1.1,1],gap='large')
        with left:
            st.subheader('Specimen inputs')
            index=st.selectbox('UCI row (starts at 0)',list(data.index),index=None,placeholder='Manual entry or choose a record')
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
        scan.html('<div class="scan">Comparing the four numbers…</div>')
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
                <span>Class {result['label']} · Score {result['score']:.3f}</span></div>""")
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
                st.caption('The score is the share of votes for this class. Even 1.000 only means all three agreed. Sample rows may include training data.')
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

def table(df):
    st.dataframe(df,hide_index=True,use_container_width=True)

def test_results(metrics):
    correct = metrics['correct']
    total = correct + metrics['incorrect']
    cm = pd.read_csv(R/'matrix.csv', index_col=0).values
    html(f"""<div class="diag">
        <article><h3>Confusion matrix</h3><p>Rows show the actual class. Columns show the prediction.</p>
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


def details(comp):
    st.write('Default means the starting settings. Tuning means trying different settings to find the best validation score.')
    scores = []
    for name in ['KNN', 'Tree', 'Forest']:
        default = comp.loc[name + ' default']
        tuned = comp.loc[name + ' tuned']
        scores.append([name, f'{default.accuracy:.2%}', f'{tuned.accuracy:.2%}', f'{tuned.gap*100:+.2f}'])
    table(pd.DataFrame(scores, columns=['Model','Default','Tuned','Gap (points)']))
    st.caption('Gap = training accuracy minus validation accuracy after tuning. A large positive gap can mean overfitting, when a model does well on training examples but struggles with new ones.')

    st.subheader('Five rounds of validation')
    folds = pd.read_csv(R/'folds.csv')
    folds = folds[folds.candidate.str.endswith(' tuned')]
    scores = folds.pivot(index='fold', columns='candidate', values='test_accuracy')
    scores = scores[['KNN tuned','Tree tuned','Forest tuned']]
    scores.columns = ['KNN','Tree','Forest']
    table(scores.map(lambda value: f'{value:.2%}').rename_axis('Round').reset_index())

    st.subheader('Settings tried for KNN')
    st.write('GridSearchCV compared settings using the same five rounds. KNN won with three neighbours, equal votes and the original four inputs.')
    grid = pd.read_csv(R/'grid_KNN.csv')
    grid = grid[grid.param_products == 'passthrough'].sort_values('rank_test_f1')
    settings = grid[['param_model__n_neighbors','param_model__weights','mean_test_f1']].copy()
    settings.columns = ['Neighbours','Votes','Macro F1']
    settings['Votes'] = settings['Votes'].replace({'uniform':'Equal','distance':'Closer counts more'})
    table(settings.round(4))
    st.caption('See notebook section 6 for all models and the extra features we tested.')

    st.subheader('Validation mistakes')
    votes = pd.read_csv(R/'oof.csv')
    errors = votes[votes.KNN != votes['class']]
    st.write(f'KNN made {len(errors)} mistakes in {len(votes):,} validation predictions. These rows were separate from the final test set.')
    table(errors[['row','class','KNN']].rename(columns={'row':'Row','class':'Actual','KNN':'Predicted'}))


def intelligence(comp, metrics):
    heading('02 / Results','Model intelligence','In five-fold cross-validation, each model trains on four parts of the data and predicts the fifth. Each part gets a turn as the validation set.')
    sub('01 / Compare','How did the three models do after tuning?')
    comparison(comp)
    with st.expander('Study the results · default vs tuned, five rounds and mistakes'):
        details(comp)
    sub('02 / Final test','How well did KNN predict new rows?')
    test_results(metrics)
    sub('03 / Feature importance','Global sensitivity')
    st.write('Which measurements did KNN rely on most? We shuffled one column at a time and measured how much macro F1 fell.')
    importance = pd.read_csv(R/'importance.csv').mean().sort_values(ascending=False)
    impact(importance)
    st.caption(f'{importance.index[0].title()} had the largest effect on average. A single prediction can depend on different features.')


def notebook():
    book = json.loads((ROOT/"notebooks/CASH_DNA.ipynb").read_text(encoding="utf8"))
    st.link_button("Open in Google Colab", "https://colab.research.google.com/github/kenzyyy132/CASH-DNA/blob/main/notebooks/CASH_DNA.ipynb")
    short=['Problem','Cleaning','Explore','Prepare','Defaults','Tuning','Errors','Save model','Test','Explain a vote','Conclusion']
    study_notes = {
        2: 'Why remove repeats before splitting? Otherwise the same example could appear in both training and testing.',
        3: 'Start with the axes. Histograms show common values. Boxplots flag unusual ones. A scatter plot shows whether two features help separate the classes.',
        4: 'KNN measures distance. Scaling keeps a feature with large numbers from dominating just because of its units. We learn the scale from training rows only.',
        5: 'The simplest comparison always guesses the more common class. The three models need to do better than that.',
        6: 'GridSearchCV tries combinations of settings. We compare their average scores on the same five validation rounds, keeping test rows aside.',
        7: 'Look for rows where the predicted class differs from the recorded class. These are mistakes during validation.',
        8: 'Saving the model and its preprocessing together means new inputs get the same treatment as the training rows.',
        10: 'Change just one input and predict again. A change in votes tells us that this value mattered for this example.'
    }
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
                    if number in study_notes:
                        st.caption(study_notes[number])
                    if number == 9:
                        st.info('Reading the ROC curve · As we change the score needed to predict class 1, the curve shows how often we catch a real 1 versus how often we mistake a 0 for a 1. AUC measures how well the scores separate the classes. Here, 1.0 means every test 1 scored higher than every test 0.')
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
            intelligence(comp,m)
    html('<footer class="disclosure">CASH DNA &nbsp; / &nbsp; Educational use only. The artwork is decorative. UCI does not say which class means genuine. This app cannot certify currency.</footer>')

if __name__=='__main__':
    main()
