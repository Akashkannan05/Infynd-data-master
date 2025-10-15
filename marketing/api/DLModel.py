import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

df = pd.read_csv("cleaned_email_markating.csv")

df['open_rate'] = df['open_count'] / df['delivered_count']
df['ctr'] = df['Click_count'] / df['delivered_count']
df['unsubscribe_rate'] = df['unsub_count'] / df['delivered_count']
df['click_to_open'] = df['Click_count'] / df['open_count']

categorical_cols = ['ProjectName','CampaignName','industry','job_title','country']
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le


numeric_cols = ['delivered_count','open_count','Click_count','unsub_count']
scaler = MinMaxScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

feature_cols = categorical_cols + numeric_cols
X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
y = torch.tensor(df['open_rate'].values, dtype=torch.float32).unsqueeze(1)

class OpenRatePredictor(nn.Module):
    def __init__(self, input_dim):
        super(OpenRatePredictor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)


model = OpenRatePredictor(X.shape[1])
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

for epoch in range(10):
    for xb, yb in loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()


from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
nlp_model = AutoModel.from_pretrained("distilbert-base-uncased")


from transformers import AutoTokenizer, AutoModel

tokenizer.save_pretrained("nlp_model_tokenizer")
nlp_model.save_pretrained("nlp_model")