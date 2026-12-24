# local prediction for the csat ann project
# keep the models folder next to this file, then run: python predict.py

# import libraries
import re
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

# load saved preprocessing objects
prep = joblib.load('models/prep.joblib')

# load the three networks for each model
model_a = [tf.keras.models.load_model(f'models/ann_A_{i}.keras') for i in range(3)]
model_b = [tf.keras.models.load_model(f'models/ann_B_{i}.keras') for i in range(3)]

# load sample contacts
df = pd.read_csv('models/sample_rows.csv')
df['remark'] = df['remark'].fillna('').str.lower().str.strip()

# one-hot encode the category columns
cat_data = df[prep['cats']].fillna('Missing')
cat_encoded = prep['ohe'].transform(cat_data).toarray()

# fill, cap, log and scale the number columns
nums = df[prep['num_cols']].fillna(prep['medians'])
nums = np.log1p(nums.clip(lower=0, upper=prep['caps'], axis=1))
nums_scaled = prep['scaler'].transform(nums)

# join all table inputs
X = np.hstack([cat_encoded, nums_scaled, df[prep['flag_cols']].values]).astype('float32')

# convert city and agent names to ids
ids = []
for col, mapping in prep['id_maps'].items():
    col_ids = df[col].fillna('Missing').map(mapping).fillna(0)
    ids.append(col_ids.astype('int32').values.reshape(-1, 1))

# convert remarks to 30 word ids
words = []
for text in df['remark']:
    row = [prep['vocab'].get(w, 1) for w in re.findall(r"[a-z']+", text)][:30]
    words.append(row + [0] * (30 - len(row)))
words = np.array(words, dtype='int32')

has_remark = (df['remark'] != '').values.astype('float32').reshape(-1, 1)

# average the three networks
pred_a = np.mean([m.predict([X] + ids, verbose=0) for m in model_a], axis=0)
pred_b = np.mean([m.predict([X] + ids + [words, has_remark], verbose=0) for m in model_b], axis=0)

# use model b only when the customer wrote a remark
pred = np.where(has_remark == 1, pred_b, pred_a)

# save and show results
result = pd.DataFrame({
    'predicted_score': pred.argmax(axis=1) + 1,
    'low_score_risk': pred[:, :2].sum(axis=1).round(3),
    'model_used': np.where(has_remark[:, 0] == 1, 'B', 'A')
})
result.to_csv('predictions.csv', index=False)
print(result)