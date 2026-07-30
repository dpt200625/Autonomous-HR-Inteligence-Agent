from __future__ import annotations

from pathlib import Path
import re
import textwrap

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas

from .config import settings
from .database import insert_policy_records, reset_tables, seed_database

POLICY_CONTENT = {
    "Code of Conduct": (
        "Employees must act with integrity, respect colleagues, avoid conflicts of interest, "
        "protect company assets, and report suspected misconduct to People Operations. "
        "Retaliation against anyone who raises a good-faith concern is prohibited."
    ),
    "Remote Work Policy": (
        "Eligible employees may work remotely up to two days per week with manager approval. "
        "Employees must remain available during core business hours, use approved secure devices, "
        "and attend required on-site meetings."
    ),
    "Paid Time Off Policy": (
        "Full-time employees receive 20 paid time off days per calendar year. Requests should be "
        "submitted at least two weeks in advance when practical. Up to five unused days may carry "
        "over to the following year, subject to local law."
    ),
    "Performance Review Guidelines": (
        "Formal performance reviews occur twice per year. Managers and employees set measurable "
        "goals, discuss progress and development needs, and document outcomes. Employees may add "
        "written comments or request a calibration review."
    ),
    "Equal Employment Opportunity Policy": (
        "Employment decisions are based on qualifications and business needs without unlawful "
        "discrimination. Employees may report concerns confidentially to People Operations, and "
        "retaliation is prohibited."
    ),
    "Employee Wellness and Benefits": (
        "Eligible employees receive health coverage, an employee assistance program, wellness "
        "resources, and an annual learning allowance. Benefit enrollment details are provided "
        "during onboarding and the annual enrollment period."
    ),
    "Learning and Development Policy": (
        "Employees may create a development plan with their manager and request approved courses, "
        "mentoring, or conferences. Learning should align with role expectations and business goals."
    ),
    "Data Privacy & Confidentiality Policy": (
        "Employees must access personal and confidential data only for authorized business purposes, "
        "use approved storage and sharing tools, and report suspected data exposure immediately."
    ),
    "Onboarding and Offboarding Procedures": (
        "New hires complete identity, security, policy, and role training during onboarding. "
        "Departing employees return company property, transfer work, and lose system access by "
        "the end of their final working day."
    ),
}


def render_policy_pdf(title: str, summary: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(output_path), pagesize=letter)
    _, height = letter

    canvas.setFont("Helvetica-Bold", 24)
    canvas.drawString(72, height - 96, title)
    canvas.setFont("Helvetica", 12)
    canvas.drawString(72, height - 130, f"Generated: {output_path.name}")
    canvas.drawString(72, height - 150, "Version: 1.0")

    body_y = height - 190
    canvas.setFont("Helvetica", 11)
    for line in textwrap.wrap(summary, width=88):
        canvas.drawString(72, body_y, line)
        body_y -= 18

    canvas.showPage()
    canvas.save()


def generate_hr_policy_pdfs(
    count: int = len(POLICY_CONTENT),
    output_dir: Path | str = "src/data/policies",
) -> list[Path]:
    if count < 1 or count > len(POLICY_CONTENT):
        raise ValueError(f"count must be between 1 and {len(POLICY_CONTENT)}")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    policy_paths: list[Path] = []
    for index, (title, summary) in enumerate(list(POLICY_CONTENT.items())[:count], start=1):
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
        output_path = destination / f"{index:02d}_{slug}.pdf"
        render_policy_pdf(title, summary, output_path)
        policy_paths.append(output_path)
    return policy_paths


def main() -> None:
    destination = Path(settings.db_path).parent / "policies"
    print(f"Generating HR policy PDFs in {destination}")
    policies = generate_hr_policy_pdfs(output_dir=destination)

    print("Creating SQLite schema and seeding HR data...")
    reset_tables()
    seed_database(num_employees=60, num_candidates=25, num_positions=12)
    insert_policy_records(policies)

    print(f"Generated {len(policies)} PDFs and seeded {settings.db_path}")
    print("Policy files:")
    for path in policies:
        print(f" - {path}")


if __name__ == "__main__":
    main()
