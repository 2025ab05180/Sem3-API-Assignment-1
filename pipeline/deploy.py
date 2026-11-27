"""Create the Prefect deployment with a 2 minute schedule and start serving it.

    prefect cloud login          # once, with your Prefect Cloud API key
    python -m pipeline.deploy

Keep this process running - it registers the deployment in Prefect Cloud and
picks up the scheduled runs. Ctrl+C stops it (the schedule gets paused).
"""

from pipeline.config import DEPLOYMENT_NAME, SCHEDULE_CRON
from pipeline.flow import telco_churn_pipeline

if __name__ == "__main__":
    telco_churn_pipeline.serve(
        name=DEPLOYMENT_NAME,
        cron=SCHEDULE_CRON,
        tags=["group-107", "telco-churn", "dataops"],
        description="Runs pre-processing + EDA on the Telco churn dataset every 2 minutes.",
        version="1.0",
        limit=1,  # one run at a time - a late run waits instead of overlapping
    )
