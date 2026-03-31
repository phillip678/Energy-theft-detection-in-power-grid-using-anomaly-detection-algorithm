from django.urls import path

from . import views

app_name = "monitoring"

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("customers/<int:pk>/", views.customer_detail, name="customer_detail"),
    path("predict/", views.predict_view, name="predict"),
    path("model-metrics/", views.model_metrics, name="model_metrics"),
    path("api/usage-summary/", views.usage_summary_api, name="usage_summary_api"),
]

