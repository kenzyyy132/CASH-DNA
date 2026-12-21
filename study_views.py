"""Read-only displays for the saved UCI experiment."""
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st
from banknote_labels import class_label, LABEL_SOURCE

R = Path(__file__).resolve().parent / 'results'
FEATURES = ['variance', 'skewness', 'curtosis', 'entropy']
MEANINGS = [
    'Spread of the wavelet values. Strong contrasts can widen the spread.',
    'Asymmetry of the values. A few strong bright or dark details can pull one tail out.',
    'How heavy the tails are. Rare, extreme image details can change this value.',
    'Irregularity of the image. Repeating patterns can be more predictable than fine texture.'
]
MINT, GOLD = '#62e9bc', '#edcb86'


def distribution(data):
    counts = data['class'].value_counts().reindex([0, 1], fill_value=0)
    if len(data):
        share = counts[0] / len(data)
        st.html(f"""<div class="balance"><div><b>Genuine (0) · {counts[0]:,}</b>
          <b>Forged (1) · {counts[1]:,}</b></div>
          <div><i style="width:{share:.3%}"></i></div>
          <div><span>{share:.1%}</span><span>{1-share:.1%}</span></div></div>""")


def draw(chart):
    figure = chart.properties(height=240).configure_view(stroke=None).configure_axis(
        gridColor='#233b36', labelColor='#bbd0ca', titleColor='#e2f3ef', titlePadding=10,
        domain=False, tickColor='#395149', labelFontSize=12)
    st.altair_chart(figure, theme=None, use_container_width=True)


def explorer(data, sub):
    split = pd.read_csv(R/'split.csv').set_index('row')
    clean = data.loc[split.index].sort_index()
    dev = data.loc[split.index[split.partition == 'development']]
    test = data.loc[split.index[split.partition == 'test']]
    sub('01 / Source', 'From raw rows to distinct samples')
    st.markdown('The [UCI Banknote Authentication dataset](https://doi.org/10.24432/C55P57) comes from images taken with an industrial camera. Each row holds four measurements and a class label. The row number helps us find a record and never enters the model.')
    audit = []
    for stage, df in [('Original',data),('Cleaned',clean),('Development',dev),('Test',test)]:
        audit.append([stage, *df.shape, df.isna().sum().sum(), df.duplicated().sum()])
    st.dataframe(pd.DataFrame(audit, columns=['Stage','Rows','Columns','Missing','Duplicates']), hide_index=True, use_container_width=True)
    st.caption('Repeated rows were removed before splitting so the same example could not appear on both sides. Unusual measurements were kept because they may carry useful information.')
    sub('02 / Records', 'Find a banknote')
    a,b,c = st.columns([1,1,1.2])
    stages = {'Original':data,'Cleaned':clean,'Development':dev,'Test':test,'Repeated rows':data[data.duplicated()]}
    stage = a.selectbox('Dataset', list(stages))
    label = b.selectbox('Recorded class', ['Both',0,1], format_func=lambda value: value if value == 'Both' else class_label(value))
    search = c.text_input('Find a row or value', placeholder='Try 1164 or -6.3364').strip()
    rows = stages[stage].rename_axis('row').reset_index()
    if label != 'Both':
        rows = rows[rows['class'] == label]
    if search:
        matches = rows['row'].astype(str) == search
        for col in FEATURES:
            matches |= rows[col].astype(str).str.contains(search, regex=False)
        rows = rows[matches]
    if rows.empty:
        st.info('No matching records. Clear the search or try another class.')
    else:
        count = '1 matching row' if len(rows)==1 else f'{len(rows):,} matching rows'
        st.caption(f'{count} · Original row numbers start at zero.')
        distribution(rows)
        st.dataframe(rows, hide_index=True, use_container_width=True, height=min(len(rows)*35+40,290))
        with st.expander('Descriptive statistics for these rows'):
            st.dataframe(rows[FEATURES].describe().T.round(3), use_container_width=True)
    st.subheader('Column guide')
    for name, note in zip(FEATURES+['class'], MEANINGS+['Target to predict: 0 = genuine, 1 = forged (published author correspondence).']):
        st.markdown(f'**{name.title()}** · `{data[name].dtype}` &nbsp; {note}')
    st.caption('These are pre-extracted values. The variance column includes negative values; the exact calculation/normalization is not documented.')
    st.markdown(f'[Label provenance]({LABEL_SOURCE})')
    sub('03 / One variable', 'What is typical?')
    st.write(f'The charts below always use the {len(dev):,} development samples. The final test rows stay separate. Change a feature to explore its pattern.')
    a,b = st.columns(2)
    x = a.selectbox('Feature', FEATURES, format_func=str.title)
    y = b.selectbox('Compare with', [f for f in FEATURES if f != x], format_func=str.title)
    chart = alt.Chart(dev)
    color = alt.Color('class:N', scale=alt.Scale(domain=[0,1],range=[MINT,GOLD]), legend=None)
    a,b = st.columns(2)
    with a:
        st.subheader('Histogram')
        draw(chart.mark_bar(color=MINT,cornerRadiusTopLeft=2,cornerRadiusTopRight=2).encode(
            x=alt.X(x+':Q',bin=alt.Bin(maxbins=25)),y=alt.Y('count()',title='Rows'),tooltip=['count()']))
        st.caption(f'Taller bars mean more rows in that range. The middle {x} value is {dev[x].median():.3f}.')
    with b:
        st.subheader('Count plot')
        draw(chart.mark_bar(size=56,cornerRadiusTopLeft=4,cornerRadiusTopRight=4).encode(
            x=alt.X('class:N',axis=alt.Axis(labelAngle=0)),y=alt.Y('count()',title='Rows'),color=color,tooltip=['class:N','count()']))
        st.caption('Each bar counts one class. Both groups have hundreds of examples, with more genuine (class 0) rows.')
    sub('04 / Two variables', 'Where do the groups overlap?')
    a,b = st.columns(2)
    with a:
        st.subheader('Boxplot')
        draw(chart.mark_boxplot(size=48,median={'color':'#07110f'}).encode(
            x=alt.X('class:N',axis=alt.Axis(labelAngle=0)),y=x+':Q',color=color))
        st.caption('The box covers the middle half of the values. The line marks the median. Isolated points are worth checking.')
    with b:
        st.subheader('Scatter plot')
        draw(chart.mark_circle(size=28,opacity=.62).encode(x=x+':Q',y=y+':Q',color=color,tooltip=[x,y,'class:N']))
        st.caption('One dot per row. Green is genuine (0) and gold is forged (1). Overlap shows why these two values alone can be hard to classify.')
    st.subheader('Average values by class')
    st.dataframe(dev.groupby('class')[FEATURES].mean().round(3),use_container_width=True)
    st.caption('GroupBy puts rows with the same class together. Compare the two means in each column.')
    sub('05 / All four features','Which measurements move together?')
    corr = dev[FEATURES].corr().rename_axis('feature').reset_index().melt('feature',var_name='other',value_name='r')
    base = alt.Chart(corr).encode(x=alt.X('feature:N',sort=FEATURES,title=None,axis=alt.Axis(labelAngle=-25)),
                                  y=alt.Y('other:N',sort=FEATURES,title=None))
    tiles = base.mark_rect().encode(color=alt.Color('r:Q',scale=alt.Scale(domain=[-1,0,1],range=['#89572a','#15242a','#166652']),legend=None))
    draw(tiles + base.mark_text(color='white',fontSize=13).encode(text=alt.Text('r:Q',format='.2f')))
    st.caption('Green means the pair tends to rise together. Gold means one tends to fall as the other rises. Near zero means little straight-line relationship.')
    st.subheader('Should we add features?')
    features = pd.read_csv(R/'features.csv')
    scores = features.pivot(index='model',columns='terms',values='macro_f1')
    scores.columns.name = None
    st.dataframe(scores.rename(columns={'passthrough':'Original four','products':'With pair products'}).round(4),use_container_width=True)
    st.write('We tried multiplying pairs of measurements to capture how they work together. The table compares validation macro F1, which gives both classes equal weight. KNN scored higher with the four original measurements, so we kept them.')

def validation_table(comp):
    names = {'Majority':'Majority class', 'KNN':'KNN', 'Tree':'Decision tree', 'Forest':'Random forest'}
    rows = ''
    for key, name in names.items():
        original = comp.loc[key+' default','accuracy']
        tuned = '—' if key == 'Majority' else f"{comp.loc[key+' tuned','accuracy']:.2%}"
        rows += f'<div><b>{name}</b><span>{original:.2%}</span><strong>{tuned}</strong></div>'
    st.html('<div class="scores"><div><b>Mean accuracy</b><span>Default</span><span>Tuned</span></div>'+rows+'</div>')
    st.caption('Five validation rounds. The baseline always picks the most common training class and has no tuning step.')


def model_study(comp):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    validation_table(comp)
    st.subheader('Training vs validation')
    summary = comp[['train','accuracy','accuracy_sd','gap','f1']].copy()
    summary.columns = ['Train','Validation','Accuracy SD','Gap','Macro F1']
    st.dataframe(summary.round(5),use_container_width=True)
    st.caption('Mean scores across five folds. SD measures how much accuracy varies. Gap is training minus validation accuracy. A large positive gap can signal overfitting.')
    tree = comp.loc['Tree tuned']
    st.write(f"The tuned tree scored {tree.train:.2%} on training rows and {tree.accuracy:.2%} on validation rows. That {tree.gap*100:.2f} percentage point gap is larger than KNN’s. The tree fits its training examples more closely than new examples.")
    st.subheader('Inside the five folds')
    st.write('Each fold takes a turn as the validation group. All models use the same groups.')
    folds = pd.read_csv(R/'folds.csv')
    wide = folds.pivot(index='candidate',columns='fold',values='test_accuracy').reindex(comp.index)
    wide.columns = [f'Round {n}' for n in wide.columns]
    st.dataframe(wide.map(lambda n: f'{n:.2%}'),use_container_width=True)

    st.subheader('GridSearchCV · which settings worked best?')
    st.write('Start with default settings, then compare combinations using the same five folds. We ranked settings by average macro F1.')
    defaults = {'KNN':KNeighborsClassifier, 'Tree':DecisionTreeClassifier, 'Forest':RandomForestClassifier}
    labels = {'KNN':'KNN', 'Tree':'Decision tree', 'Forest':'Random forest'}
    hints = {'KNN':'Neighbours sets how many rows vote. Uniform gives each one an equal vote. Distance gives closer rows more weight.',
             'Tree':'Criterion scores each split. Depth limits the number of questions along a path. A leaf is a final group of rows.',
             'Forest':'Estimators counts the trees. Depth limits each tree. A larger minimum leaf size prevents very small groups.'}
    for key, label in labels.items():
        grid = pd.read_csv(R/f'grid_{key}.csv').sort_values('rank_test_f1',kind='stable')
        params = [c for c in grid.columns if c.startswith('param_model__')]
        # Read library defaults only. No estimator is fitted.
        default = defaults[key]().get_params()
        lines = ''
        for column in params:
            field = column.split('__')[-1]
            best = grid.iloc[0][column]
            if pd.isna(best):
                best = 'None'
            elif isinstance(best,float) and best.is_integer():
                best = int(best)
            lines += f'<div><b>{field}</b><span>{default[field]}</span><strong>{best}</strong></div>'
        inputs = 'Original' if grid.iloc[0].param_products == 'passthrough' else 'Products'
        st.html(f'<div class="scores params"><div><b>{label}</b><span>Default</span><span>Best</span></div>{lines}<div><b>Inputs</b><span>Original</span><strong>{inputs}</strong></div></div>')
        st.caption(hints[key])
    st.caption('None means no fixed depth limit. The Products option adds measurements multiplied in pairs. Only settings varied in the search are listed.')
    key = st.selectbox('Inspect all tested combinations', list(labels), format_func=labels.get)
    grid = pd.read_csv(R/f'grid_{key}.csv').sort_values('rank_test_f1',kind='stable')
    grid['Inputs'] = grid.param_products.map(lambda value:'Original' if value=='passthrough' else 'Products')
    params = [c for c in grid if c.startswith('param_model__')]
    view = grid[['rank_test_f1','Inputs']+params+['mean_test_f1','mean_test_accuracy']].copy()
    view.columns = ['Rank','Inputs']+[c.split('__')[-1] for c in params]+['Macro F1','Accuracy']
    st.dataframe(view.round(5).fillna('None'),hide_index=True,use_container_width=True)


def errors_and_report():
    st.subheader('Classification report')
    report = pd.read_csv(R/'report.csv',index_col=0)
    st.dataframe(report.rename(index={'0':class_label(0),'1':class_label(1)}),use_container_width=True)
    st.caption('Support counts test rows. Macro averages give each class the same weight. Weighted averages account for class size.')
    st.subheader('Did KNN ever make mistakes?')
    votes = pd.read_csv(R/'oof.csv')
    wrong = votes[votes.KNN != votes['class']]
    st.write(f"Yes. KNN made {len(wrong)} mistakes in {len(votes):,} validation predictions. These rows were separate from the final test set.")
    for _, row in wrong.iterrows():
        st.write(f"**Row {int(row.row)}** · actual {class_label(row['class'])}, predicted {class_label(row.KNN)} · variance {row.variance:.4f}, skewness {row.skewness:.4f}")
    st.write('Both KNN validation mistakes were false positives: genuine examples flagged as forged. A missed forged example would be a false negative.')
    st.caption('These examples show that a perfect test result does not guarantee every future vote will be right. Validation also helped choose the settings.')

    st.subheader('How reliable was neighbour agreement?')
    reliability_path = R/'validation_vote_reliability.csv'
    if reliability_path.exists():
        reliability = pd.read_csv(reliability_path)
        st.dataframe(reliability, hide_index=True, use_container_width=True)
        st.caption('Development out-of-fold diagnostic, using the same tuning folds: 5 split votes and 1,073 unanimous votes. Two unanimous votes were wrong. Small groups and reused folds do not establish calibrated probabilities.')
