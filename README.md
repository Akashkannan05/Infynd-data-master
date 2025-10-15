# Marketing Engagement Analysis API

A powerful tool to analyze and improve marketing campaign engagement using machine learning and NLP-based insights. This API allows marketers to upload campaign data, predict engagement, and generate actionable recommendations.

## Features

- Upload and process marketing campaign datasets (CSV).  
- Analyze campaign engagement metrics like open rate, click-through rate, and conversion rate.  
- Predict campaign engagement using machine learning models.  
- Perform customer segmentation based on campaign behavior.  
- Generate insights and recommendations to improve marketing performance.  
- NLP-based querying on marketing datasets using T5-small LLM.  
- REST API endpoints for seamless integration with frontend applications.  
- Robust handling of missing or invalid CSV files.  

## Tech Stack

- **Backend:** Django, Django REST Framework (DRF)  
- **Machine Learning:** scikit-learn (Gradient Boosting, preprocessing)  
- **Deep Learning / NLP:** PyTorch, Hugging Face Transformers (T5-small)  
- **Data Processing:** Pandas, NumPy  
- **API Testing:** Postman  
- **Deployment:** cPanel / MilesWeb Alpha Cloud (Python App)  
- **Storage / File Handling:** Django file storage, joblib for model persistence  

## Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/marketing-engagement-api.git
cd marketing
```

2. Create a virtual environment and activate it:

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run migrations:
```bash
python manage.py migrate
```

5. Start the server:
```bash
python manage.py runserver
```

## Usage
- Use Postman or any API client to test endpoints.
- Upload CSV files to /api/upload/ for analysis.
- Query insights using /api/insights/ endpoint.
- Predict engagement using /api/predict/ endpoint.

## Future Improvements
- Add interactive dashboard for visual insights.
- Integrate with email marketing platforms for real-time campaign tracking.
- Support multi language queries in NLP module.


> GitHub Link:https://github.com/Akashkannan05/Infynd-data-master.git