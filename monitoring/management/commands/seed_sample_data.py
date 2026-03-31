from __future__ import annotations

import random
from datetime import datetime, timedelta

from django.core.management.base import BaseCommand
from django.utils import timezone

from monitoring.models import ConsumptionRecord, Customer


class Command(BaseCommand):
    help = "Create sample customers and consumption records for demo purposes."

    def handle(self, *args, **options):
        if Customer.objects.exists():
            self.stdout.write(self.style.WARNING("Customers already exist, skipping sample seed."))
            return

        now = timezone.now()

        sample_customers = [
            {"customer_id": "CUST001", "name": "Alice Power", "meter_number": "MTR-1001", "location": "Downtown"},
            {"customer_id": "CUST002", "name": "Bob Grid", "meter_number": "MTR-1002", "location": "West Side"},
            {"customer_id": "CUST003", "name": "Carol Energy", "meter_number": "MTR-1003", "location": "Industrial Park"},
        ]

        customers = []
        for data in sample_customers:
            customer = Customer.objects.create(**data)
            customers.append(customer)

        days_back = 30
        for customer in customers:
            base_usage = random.uniform(8.0, 25.0)
            for i in range(days_back):
                ts = now - timedelta(days=i)
                fluctuation = random.uniform(-3.0, 3.0)
                consumption = max(0.5, base_usage + fluctuation)

                is_theft = False
                theft_prob = 0.0
                if random.random() < 0.15:
                    multiplier = random.uniform(1.8, 2.8)
                    consumption *= multiplier
                    is_theft = True
                    theft_prob = random.uniform(0.7, 0.98)

                ConsumptionRecord.objects.create(
                    customer=customer,
                    timestamp=ts,
                    consumption_kwh=consumption,
                    is_theft_predicted=is_theft,
                    theft_probability=theft_prob,
                )

        self.stdout.write(self.style.SUCCESS("Sample customers and consumption records created."))

