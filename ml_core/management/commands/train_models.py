from django.core.management.base import BaseCommand

from ml_core.training import run_full_training_pipeline


class Command(BaseCommand):
    help = "Train CNN + classical ML models for energy theft detection and compare with existing techniques."

    def handle(self, *args, **options):
        self.stdout.write(self.style.MIGRATE_HEADING("Starting training pipeline..."))
        metrics = run_full_training_pipeline()
        self.stdout.write(self.style.SUCCESS("Training completed. Test metrics:"))
        for name, vals in metrics.items():
            self.stdout.write(self.style.SUCCESS(f"- {name}: {vals}"))

