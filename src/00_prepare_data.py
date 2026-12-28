"""Load the de-identified survey export and rename columns to analysis codes."""
import pandas as pd, os
os.makedirs('results', exist_ok=True); os.makedirs('figures/frames', exist_ok=True)
d = pd.read_csv('data/mounjaro_survey_deidentified.csv')
d.columns = ['date', 'age', 'sex', 'heard', 'src', 'pre_nodr', 'pre_role', 'pre_sm', 'pre_ind', 'pre_age', 'pre_se', 'pre_sel',
             'pre_ad', 'pre_first', 'vidrate', 'clear', 'attn', 'changed', 'more', 'post_nodr', 'advice', 'post_role', 'post_sm',
             'post_ind', 'post_age', 'post_se', 'post_sel', 'post_ad', 'post_first', 'comment']
d['ts'] = pd.to_datetime(d['date'])
print('Participants:', len(d))
d.to_pickle('results/d.pkl')
