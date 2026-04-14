# models.py

from django.db import models

class HousePrediction(models.Model):
    location = models.CharField(max_length=100)
    area = models.FloatField()
    bedrooms = models.IntegerField()
    predicted_price = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.location