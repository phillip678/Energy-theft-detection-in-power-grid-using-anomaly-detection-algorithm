from django import forms


class PredictionForm(forms.Form):
    customer_id = forms.CharField(max_length=50)
    customer_name = forms.CharField(max_length=255)
    meter_number = forms.CharField(max_length=100)
    timestamp = forms.DateTimeField(
        help_text="Format: YYYY-MM-DD HH:MM",
        input_formats=["%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M"],
    )

    avg_daily_kwh = forms.FloatField(min_value=0)
    max_daily_kwh = forms.FloatField(min_value=0)
    min_daily_kwh = forms.FloatField(min_value=0)
    std_daily_kwh = forms.FloatField(min_value=0)
    weekend_avg_kwh = forms.FloatField(min_value=0)
    night_avg_kwh = forms.FloatField(min_value=0)
    day_avg_kwh = forms.FloatField(min_value=0)

