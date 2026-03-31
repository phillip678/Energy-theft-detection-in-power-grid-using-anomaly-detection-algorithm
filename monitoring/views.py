from __future__ import annotations

from datetime import datetime, timedelta

from django.db import models
from django.db.models import Avg, Count, Sum
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render

from ml_core import training
from ml_core.service import predict_hybrid
from .models import ConsumptionRecord, Customer
from .forms import PredictionForm


def dashboard(request):
    total_consumption = ConsumptionRecord.objects.aggregate(total=Sum("consumption_kwh"))["total"] or 0.0
    suspected_theft_count = ConsumptionRecord.objects.filter(is_theft_predicted=True).count()
    total_records = ConsumptionRecord.objects.count()

    avg_consumption = (
        ConsumptionRecord.objects.aggregate(avg=Avg("consumption_kwh"))["avg"] or 0.0
    )
    theft_rate = (suspected_theft_count / total_records * 100.0) if total_records else 0.0

    last_30_days = datetime.utcnow() - timedelta(days=30)
    recent_records = (
        ConsumptionRecord.objects.filter(timestamp__gte=last_30_days)
        .values("timestamp")
        .order_by("timestamp")
    )

    customers = Customer.objects.annotate(
        total_usage=Sum("consumption_records__consumption_kwh"),
        theft_count=Count("consumption_records", filter=models.Q(consumption_records__is_theft_predicted=True)),
    ).order_by("-total_usage")[:10]

    recent_suspicions = (
        ConsumptionRecord.objects.filter(is_theft_predicted=True)
        .select_related("customer")
        .order_by("-timestamp")[:10]
    )

    context = {
        "total_consumption": total_consumption,
        "suspected_theft_count": suspected_theft_count,
        "avg_consumption": avg_consumption,
        "theft_rate": theft_rate,
        "customers": customers,
        "recent_suspicions": recent_suspicions,
    }
    return render(request, "monitoring/dashboard.html", context)


def customer_detail(request, pk: int):
    customer = get_object_or_404(Customer, pk=pk)
    records = customer.consumption_records.all().order_by("timestamp")
    return render(
        request,
        "monitoring/customer_detail.html",
        {
            "customer": customer,
            "records": records,
        },
    )


def predict_view(request):
    if request.method == "POST":
        form = PredictionForm(request.POST)
        if form.is_valid():
            customer, _ = Customer.objects.get_or_create(
                customer_id=form.cleaned_data["customer_id"],
                defaults={
                    "name": form.cleaned_data["customer_name"],
                    "meter_number": form.cleaned_data["meter_number"],
                },
            )

            feature_row = {
                "avg_daily_kwh": form.cleaned_data["avg_daily_kwh"],
                "max_daily_kwh": form.cleaned_data["max_daily_kwh"],
                "min_daily_kwh": form.cleaned_data["min_daily_kwh"],
                "std_daily_kwh": form.cleaned_data["std_daily_kwh"],
                "weekend_avg_kwh": form.cleaned_data["weekend_avg_kwh"],
                "night_avg_kwh": form.cleaned_data["night_avg_kwh"],
                "day_avg_kwh": form.cleaned_data["day_avg_kwh"],
            }

            result = predict_hybrid(feature_row)

            record = ConsumptionRecord.objects.create(
                customer=customer,
                timestamp=form.cleaned_data["timestamp"],
                consumption_kwh=form.cleaned_data["avg_daily_kwh"],
                is_theft_predicted=bool(result["is_theft"]),
                theft_probability=result["probability_theft"],
            )

            return render(
                request,
                "monitoring/prediction_result.html",
                {
                    "customer": customer,
                    "record": record,
                    "result": result,
                },
            )
    else:
        form = PredictionForm()

    return render(request, "monitoring/predict.html", {"form": form})


def usage_summary_api(request):
    last_30_days = datetime.utcnow() - timedelta(days=30)
    records = (
        ConsumptionRecord.objects.filter(timestamp__gte=last_30_days)
        .order_by("timestamp")
        .values("timestamp", "consumption_kwh", "is_theft_predicted")
    )

    data = {
        "labels": [r["timestamp"].isoformat() for r in records],
        "consumption": [float(r["consumption_kwh"]) for r in records],
        "is_theft": [bool(r["is_theft_predicted"]) for r in records],
    }
    return JsonResponse(data)


def model_metrics(request):
    """
    Display comparison metrics between CNN, classical models and the hybrid ensemble
    if training has been run and metrics.json exists.
    """
    from pathlib import Path
    from django.conf import settings
    import json

    metrics_path = Path(settings.MODEL_DIR) / "metrics.json"
    metrics = None
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

    return render(
        request,
        "monitoring/model_metrics.html",
        {
            "metrics": metrics,
        },
    )

