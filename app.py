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
