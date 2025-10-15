import pandas as pd
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser, FormParser
from django.http import HttpResponse
import io
import joblib
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
import torch
import os
from transformers import AutoTokenizer, AutoModel, pipeline
from pathlib import Path
from .serializers import FileUploadSerializer
from .utlis import clean_dataset
from sklearn.cluster import KMeans
from io import StringIO


ad = joblib.load("/Users/kpaa/Desktop/MarketingSolutionAPI/ad.joblib")
model = ad['model']
scaler = ad['scaler']           
encoder = ad['encoder']         
numeric_cols = ad['numerical_cols']
categorical_cols = ad['categorical_cols']
encoded_cols = ad['encoded_cols']
y_scaler = ad['y_scaler']       

class FileCleanAPIView(APIView):
    parser_classes = [MultiPartParser, FormParser]

    def post(self, request, *args, **kwargs):
        file = request.FILES.get("file")
        if not file:
            return Response({"error": "No file uploaded."}, status=status.HTTP_400_BAD_REQUEST)

       
        try:
            if file.name.endswith(".csv"):
                df = pd.read_csv(file)
            elif file.name.endswith((".xls", ".xlsx")):
                df = pd.read_excel(file)
            else:
                return Response({"error": "Unsupported file type."}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as e:
            return Response({"error": f"Failed to read file: {str(e)}"}, status=status.HTTP_400_BAD_REQUEST)


        df.columns = (
            df.columns.str.strip()
                      .str.lower()
                      .str.replace(" ", "_")
                      .str.replace(r"[^a-zA-Z0-9_]", "", regex=True)
        )

        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].astype(str).str.strip()

        df.fillna({
            col: df[col].mode()[0] if not df[col].mode().empty else "Unknown"
            for col in df.select_dtypes(include=["object"]).columns
        }, inplace=True)

        df.fillna({
            col: df[col].mean() if df[col].dtype in ['float64', 'int64'] else 0
            for col in df.select_dtypes(include=["float64", "int64"]).columns
        }, inplace=True)


        df.drop_duplicates(inplace=True)

        df.reset_index(drop=True, inplace=True)

        buffer = io.StringIO()
        df.to_csv(buffer, index=False)
        buffer.seek(0)

        response = HttpResponse(buffer, content_type="text/csv")
        response["Content-Disposition"] = f'attachment; filename="cleaned_{file.name.split(".")[0]}.csv"'
        return response


class perdictEngagementScore(APIView):

    def post(self,request):
        data=request.data
        df=pd.DataFrame([data])
        missing_numeric = [c for c in numeric_cols if c not in df.columns]
        missing_categorical = [c for c in categorical_cols if c not in df.columns]
        if missing_numeric or missing_categorical:
            return Response({
                "error": "Missing required columns",
                "missing_numeric": missing_numeric,
                "missing_categorical": missing_categorical
            }, status=400)

        X_numeric = df[numeric_cols].fillna(df[numeric_cols].mean())
        X_numeric_scaled = scaler.transform(X_numeric)

        X_cat = df[categorical_cols].fillna("missing")
        X_encoded = encoder.transform(X_cat)
        X_encoded_df = pd.DataFrame(X_encoded, columns=encoded_cols, index=df.index)


        X_final = np.hstack([X_numeric_scaled, X_encoded_df.values])


        y_pred_scaled = model.predict(X_final)
        y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()


        df["prediction"] = y_pred
        return Response(df.to_dict(orient="records"))


from textblob import TextBlob
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk


nltk.download('vader_lexicon')


df = pd.read_csv("/Users/kpaa/Desktop/MarketingSolutionAPI/marketing/api/cleaned_email_markating.csv")


df["open_rate"] = (df["open_count"] / df["delivered_count"]) * 100
df["ctr"] = (df["Click_count"] / df["delivered_count"]) * 100
df["unsubscribe_rate"] = (df["unsub_count"] / df["delivered_count"]) * 100

sid = SentimentIntensityAnalyzer()

def analyze_subject_line(subject_line):
   
    polarity = TextBlob(subject_line).sentiment.polarity
    

    vader_score = sid.polarity_scores(subject_line)['pos']
    
    
    score_percent = ((polarity + 1)/2 * 50) + (vader_score * 50)  
    score_percent = min(max(score_percent, 0), 100)
    
    if score_percent > 80:
        feedback = "This is a strong and engaging subject line!"
    elif score_percent > 60:
        feedback = "This subject line is okay but could use more personalization or urgency."
    else:
        feedback = "This subject line might not grab much attention. Try making it more action-driven."
    
    return round(score_percent, 2), feedback

def get_data_insight(query):
    q = query.lower()

    if "ctr" in q and "best" in q:
        row = df.loc[df["ctr"].idxmax()]
        return f"The campaign '{row['CampaignName']}' had the highest CTR of {row['ctr']:.2f}%."

    elif "open rate" in q and "best" in q:
        row = df.loc[df["open_rate"].idxmax()]
        return f"The best open rate was {row['open_rate']:.2f}% in campaign '{row['CampaignName']}'."

    elif "unsubscribe" in q or "unsubscribed" in q:
        total_unsubs = df["unsub_count"].sum()
        return f"A total of {int(total_unsubs)} people unsubscribed across all campaigns."

    elif "july" in q:
        july_data = df[df["send_month"].str.lower() == "july"]
        if not july_data.empty:
            avg_open = july_data["open_rate"].mean()
            avg_ctr = july_data["ctr"].mean()
            return f"In July, the average open rate was {avg_open:.2f}% and CTR was {avg_ctr:.2f}%."
        else:
            return "No data available for July."

    elif "industry" in q:
        industry_stats = df.groupby("industry")["ctr"].mean().sort_values(ascending=False).head(3)
        reply = "Top performing industries by CTR:\n"
        for ind, ctr in industry_stats.items():
            reply += f"- {ind}: {ctr:.2f}% CTR\n"
        return reply.strip()

    else:
        return None

class ChatAPIView(APIView):
    def post(self, request):
        message = request.data.get("message", "").strip()

        if not message:
            return Response({"reply": "Please enter a message."}, status=status.HTTP_400_BAD_REQUEST)

   
        if "subject" in message.lower() or "line" in message.lower():
            score, feedback = analyze_subject_line(message)
            return Response({"reply": f"{feedback} (Predicted engagement: {score:.1f}%)"})


        insight = get_data_insight(message)
        if insight:
            return Response({"reply": insight})


        response = f"I'm your marketing assistant. I see your question: '{message}'. I recommend reviewing campaign metrics and testing subject lines for best engagement."
        return Response({"reply": response})
    

class CleanCSVAPIView(APIView):
    def post(self, request):
        serializer = FileUploadSerializer(data=request.data)
        if serializer.is_valid():
            file = serializer.validated_data['file']
            cleaned_csv = clean_dataset(file)

            response = HttpResponse(cleaned_csv, content_type='text/csv')
            response['Content-Disposition'] = 'attachment; filename=cleaned_dataset.csv'
            return response
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
    
class GenericCustomerSegmentationView(APIView):
    parser_classes = [MultiPartParser]

    def post(self, request):
        file_obj = request.FILES.get('file')
        if not file_obj:
            return Response({"error": "No file uploaded"}, status=400)

        try:
            df = pd.read_csv(file_obj)
        except Exception as e:
            return Response({"error": f"Invalid CSV file: {str(e)}"}, status=400)

       
        df = df.drop_duplicates()
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(0)
            else:
                df[col] = df[col].fillna('Unknown')

        numeric_features = df.select_dtypes(include=np.number).columns.tolist()
        categorical_features = df.select_dtypes(exclude=np.number).columns.tolist()

        if len(numeric_features) == 0:
            return Response({"error": "No numeric columns found for segmentation."}, status=400)

     
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

        X = preprocessor.fit_transform(df)

    
        n_clusters = min(4, len(df))  
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        df['segment'] = kmeans.fit_predict(X)

    
        segment_summary = {}
        for seg in sorted(df['segment'].unique()):
            segment_data = df[df['segment'] == seg]
            summary = {
                'count': len(segment_data)
            }
    
            for col in numeric_features:
                summary[f'avg_{col}'] = round(segment_data[col].mean(), 2)

           
            if 'open_count' in numeric_features and 'Click_count' in numeric_features:
                open_rate = segment_data['open_count'].sum() / max(segment_data.get('delivered_count', pd.Series([1])).sum(), 1)
                click_rate = segment_data['Click_count'].sum() / max(segment_data.get('delivered_count', pd.Series([1])).sum(), 1)
                if open_rate < 0.2 and click_rate < 0.1:
                    label = 'Low engagement'
                elif open_rate > 0.6 and click_rate > 0.3:
                    label = 'Highly active'
                elif open_rate < 0.4 and click_rate < 0.2:
                    label = 'Sporadic behavior'
                else:
                    label = 'Loyal but passive'
                summary['label'] = label
            else:
                summary['label'] = 'Segment'

            segment_summary[f'Segment {seg}'] = summary

        # # --- Return segmented CSV ---
        # csv_buffer = StringIO()
        # df.to_csv(csv_buffer, index=False)
        # csv_buffer.seek(0)

        # return Response(
        #     {
        #         "segments": segment_summary,
        #         "segmented_csv": csv_buffer.getvalue()
        #     },
        #     status=status.HTTP_200_OK
        # )
        return Response(
            segment_summary,status=status.HTTP_200_OK
        )
    

class SalesPrediction(APIView):
    def post(self,request):
        data=request.data
        model=joblib.load("/Users/kpaa/Desktop/MarketingSolutionAPI/marketing/api/sales_prediction.joblib")["model"]
        input=pd.DataFrame([data])
        output=model.predict(input)[0]
        return Response({"sales":output},status=status.HTTP_200_OK)
