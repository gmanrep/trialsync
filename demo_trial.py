import argparse

from rich.console import Console
from rich.panel import Panel

from trialsync_agent.tools import run_trialsync_sop_batch

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrialSync headless clinical trial lifecycle demo")
    parser.add_argument(
        "--patients",
        default="Maria Santos,James Park,Aisha Okafor",
        help="Comma-separated patient names",
    )
    args = parser.parse_args()

    question = (
        "Run TrialSync headless enrollment workflow for these patients: "
        f"{args.patients}. Perform matching and enrollment decisions only."
    )

    console.print(Panel(question, title="TrialSync Request", border_style="cyan"))
    answer = run_trialsync_sop_batch.invoke({"patient_names": args.patients})
    console.print(Panel(str(answer), title="TrialSync Result", border_style="green"))


if __name__ == "__main__":
    main()
