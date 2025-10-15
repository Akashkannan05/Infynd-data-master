from django.urls import path,include
from . import views

urlpatterns = [
    path('predict/',views.perdictEngagementScore.as_view(),name="predict"),
    path('nlp/',views.ChatAPIView.as_view(),name="chatbot"),
    path("clean-csv/",views.CleanCSVAPIView.as_view(),name="clean csv"),
    path('segment/',views.GenericCustomerSegmentationView.as_view(),name="customer segmentation"),
    path('sales/',views.SalesPrediction.as_view(),name="Sales prediction")
]       