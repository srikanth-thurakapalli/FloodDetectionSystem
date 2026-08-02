from django.db import models


class Prediction(models.Model):

    city = models.CharField(max_length=100)

    latitude = models.FloatField()

    longitude = models.FloatField()

    temperature = models.FloatField()

    rainfall = models.FloatField()

    wind_speed = models.FloatField()

    pressure = models.FloatField()

    humidity = models.FloatField()   

    prediction = models.CharField(max_length=50)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.city