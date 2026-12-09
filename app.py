import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Diabetes Screening Demo', layout='wide')
base = Path(__file__).parent

@st.cache_resource
def load_model():
    return joblib.load(base / 'diabetes_model.pkl'), json.loads((base / 'model_config.json').read_text())

model, config = load_model()
features = config['features']
values = {name: float('nan') for name in features}
labels = {'age_years':'Age (years)', 'sex':'Sex', 'height_cm':'Height (cm)', 'weight_kg':'Weight (kg)', 'bmi_kg_m2':'BMI (kg/m²)', 'waist_circumference_cm':'Waist (cm)', 'avg_systolic_bp_mmhg':'Systolic BP (mmHg)', 'avg_diastolic_bp_mmhg':'Diastolic BP (mmHg)', 'avg_pulse_bpm':'Pulse (bpm)', 'total_cholesterol_mg_dl':'Total cholesterol (mg/dL)', 'hdl_cholesterol_mg_dl':'HDL cholesterol (mg/dL)', 'meets_activity_guidelines':'Meets activity guidelines', 'sedentary_minutes_day':'Sitting time (minutes/day)', 'sleep_hours_weekday':'Weekday sleep (hours)', 'sleep_hours_weekend':'Weekend sleep (hours)', 'phq9_score':'PHQ-9 score', 'family_income_poverty_ratio':'Family income-to-poverty ratio'}

def label(name):
    return labels.get(name, name.replace('_mg_dl',' (mg/dL)').replace('_u_l',' (U/L)').replace('_',' ').capitalize())

def field(name):
    if name not in features:
        return
    if name in config['categorical']:
        v = st.selectbox(label(name), [None] + config['categorical'][name], format_func=lambda x: 'Not known' if x is None else str(x).capitalize(), key=name)
    elif name == 'meets_activity_guidelines':
        v = st.selectbox(label(name), [None, 1.0, 0.0], format_func=lambda x: 'Not known' if x is None else ('Yes' if x else 'No'), key=name)
    else:
        spec = config['numeric'][name]
        v = st.number_input(label(name), min_value=float(spec['min']), max_value=float(spec['max']), value=None, placeholder='Enter value', key=name)
    values[name] = float('nan') if v is None else v

def fields(names, count=3):
    cols = st.columns(count)
    for i, name in enumerate([n for n in names if n in features]):
        with cols[i % count]:
            field(name)

def known(name):
    return pd.notna(values.get(name, float('nan')))

def difference(a,b):
    return values[a]-values[b] if known(a) and known(b) else float('nan')

def make_row(data):
    x = pd.DataFrame([data], columns=features)
    for col in config['categorical']:
        x[col] = x[col].astype(object)
    x['pulse_pressure'] = x['avg_systolic_bp_mmhg'] - x['avg_diastolic_bp_mmhg']
    x['non_hdl'] = x['total_cholesterol_mg_dl'] - x['hdl_cholesterol_mg_dl']
    return x

st.title('Diabetes Classification')
st.caption('NHANES 2021–2023 | Educational machine learning demonstration')
st.write('Enter the measurements you know. Leave unavailable values blank; the trained pipeline handles missing inputs.')
left, right = st.columns([3,2], gap='large')
main = ['age_years','sex','height_cm','weight_kg','waist_circumference_cm','avg_systolic_bp_mmhg','avg_diastolic_bp_mmhg','avg_pulse_bpm']
lab = ['total_cholesterol_mg_dl','hdl_cholesterol_mg_dl','alt_u_l','ast_u_l','ggt_u_l','uric_acid_mg_dl','creatinine_mg_dl','albumin_g_dl','white_blood_cell_count_1000_ul','hemoglobin_g_dl','platelet_count_1000_ul']
with left:
    st.subheader('Basic measurements')
    fields(main)
    if known('height_cm') and known('weight_kg') and values['height_cm'] > 0:
        values['bmi_kg_m2'] = values['weight_kg'] / (values['height_cm']/100)**2
        st.caption(f"Calculated BMI: {values['bmi_kg_m2']:.1f} kg/m²")
    else:
        field('bmi_kg_m2')
    with st.expander('Laboratory results (optional)'):
        fields(lab)
    with st.expander('Lifestyle and other information (optional)'):
        fields([n for n in features if n not in main + lab + ['bmi_kg_m2']])
    entered = sum(pd.notna(v) for v in values.values())
    st.caption(f'{entered} of {len(features)} model inputs available (including calculated BMI).')
    submitted = st.button('Classify', type='primary', use_container_width=True)
with right:
    st.subheader('Calculated indicators')
    for name, value, unit in [('BMI',values.get('bmi_kg_m2',float('nan')),'kg/m²'),('Pulse pressure',difference('avg_systolic_bp_mmhg','avg_diastolic_bp_mmhg'),'mmHg'),('Non-HDL cholesterol',difference('total_cholesterol_mg_dl','hdl_cholesterol_mg_dl'),'mg/dL')]:
        st.metric(name, f'{value:.1f} {unit}' if pd.notna(value) else '—')
    st.subheader('Model result')
    if submitted:
        if entered < 5:
            st.warning('Provide at least five known model inputs.')
        elif known('avg_systolic_bp_mmhg') and known('avg_diastolic_bp_mmhg') and values['avg_systolic_bp_mmhg'] <= values['avg_diastolic_bp_mmhg']:
            st.warning('Systolic pressure must exceed diastolic pressure. Check your entries.')
        else:
            x = make_row(values)
            score = float(model.predict_proba(x)[0,1])
            threshold = config['threshold']
            st.metric('Model score (uncalibrated)',f'{score:.1%}')
            st.progress(score)
            st.write('**Classification:**', 'Diabetes class' if score >= threshold else 'Non-diabetes class')
            st.caption(f'Decision threshold: {threshold:.1%}. Not a clinical probability.')
            if entered < len(features):
                st.warning('Some inputs are missing. Performance with incomplete inputs has not been validated separately.')
            changes = []
            for name in features:
                if known(name):
                    altered = values.copy()
                    altered[name] = float('nan')
                    other = float(model.predict_proba(make_row(altered))[0,1])
                    changes.append({'Input':label(name),'Score change (pp)':100*(score-other)})
            table = pd.DataFrame(changes).set_index('Input')
            table = table.loc[table['Score change (pp)'].abs().sort_values(ascending=False).index].head(6)
            st.write('**Individual input sensitivity**')
            st.bar_chart(table)
            st.caption('Score with the entered value minus score when that input is missing. Positive values increase the score relative to imputation. This is not SHAP or a causal explanation.')
    else:
        st.info('Enter your measurements and select Classify.')
with st.expander('About the model and global feature importance'):
    st.write('Model:', config['model'])
    importance_path = base / 'feature_importance.csv'
    if importance_path.exists():
        imp = pd.read_csv(importance_path).head(10)
        imp['feature'] = imp['feature'].map(label)
        st.bar_chart(imp.set_index('feature')['importance'])
        st.caption('Permutation importance: decrease in average precision when a feature is shuffled.')
    else:
        st.caption('Global permutation importance is available in the training notebook. Export feature_importance.csv to display it here.')
st.divider()
st.caption('For education only. This application cannot diagnose or rule out diabetes. Consult a qualified healthcare professional for medical assessment.')
