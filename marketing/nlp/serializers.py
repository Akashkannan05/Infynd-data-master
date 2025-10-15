from rest_framework import serializers
from .models import UploadedCSV

class CSVUploadSerializer(serializers.ModelSerializer):
    class Meta:
        model = UploadedCSV
        fields = ('file',)
