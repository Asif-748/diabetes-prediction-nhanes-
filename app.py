import streamlit as st
import pandas as pd
import joblib, json
from pathlib import Path
base = Path(__file__).parent
st.set_page_config(page_title='NHANES Diabetes Classifier')
st.title('Diabetes classification demonstration')
st.caption('Educational model trained on NHANES 2021–2023. Not for clinical decisions.')
@st.cache_resource
def load():
    return joblib.load(base/'diabetes_model.pkl'), json.loads((base/'model_config.json').read_text())
model, config = load()
values = {}
with st.form('inputs'):
    for col in config['features']:
        label = col.replace('_',' ').capitalize()
        if col in config['categorical']:
            value = st.selectbox(label,['Unknown']+config['categorical'][col])
            values[col] = float('nan') if value=='Unknown' else value
        else:
            spec = config['numeric'][col]
            known = st.checkbox('Enter '+label,value=False,key=col+'_known')
            value = st.number_input(label,min_value=spec['min'],max_value=spec['max'],value=spec['default'],key=col)
            values[col] = value if known else float('nan')
    submitted = st.form_submit_button('Classify')
if submitted:
    if sum(pd.notna(v) for v in values.values()) < 5:
        st.warning('Enter at least five known measurements for this demonstration.')
    else:
        x = pd.DataFrame([values],columns=config['features'])
        for col in config['categorical']:
            x[col] = x[col].astype(object)
        x['pulse_pressure'] = x['avg_systolic_bp_mmhg']-x['avg_diastolic_bp_mmhg']
        x['non_hdl'] = x['total_cholesterol_mg_dl']-x['hdl_cholesterol_mg_dl']
        score = float(model.predict_proba(x)[0,1])
        st.metric('Uncalibrated model score',f'{score:.3f}')
        st.write('Model classification:', 'Diabetes class' if score>=config['threshold'] else 'Non-diabetes class')
        st.caption('Missing inputs are imputed. This result does not establish or exclude diabetes.')
