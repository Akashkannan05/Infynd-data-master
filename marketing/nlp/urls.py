# urls.py
from django.urls import path
from .views import UploadCSVView, AskModelView

urlpatterns = [
    path('upload_csv/', UploadCSVView.as_view(), name='upload-csv'),
    path('ask/', AskModelView.as_view(), name='ask-model'),
]
