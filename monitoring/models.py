from django.db import models


class Customer(models.Model):
    customer_id = models.CharField(max_length=50, unique=True)
    name = models.CharField(max_length=255)
    meter_number = models.CharField(max_length=100, unique=True)
    location = models.CharField(max_length=255, blank=True)

    def __str__(self) -> str:
        return f"{self.name} ({self.customer_id})"


class ConsumptionRecord(models.Model):
    customer = models.ForeignKey(Customer, on_delete=models.CASCADE, related_name="consumption_records")
    timestamp = models.DateTimeField()
    consumption_kwh = models.FloatField()
    is_theft_predicted = models.BooleanField(default=False)
    theft_probability = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-timestamp"]

