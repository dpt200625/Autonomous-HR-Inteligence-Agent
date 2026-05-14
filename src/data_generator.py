from __future__ import annotations

from pathlib import Path
from random import choice

from faker import Faker
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas

from .config import settings
from .database import create_tables, insert_policy_records, seed_database

POLICY_TEMPLATES = [
    "Code of Conduct",
    "Remote Work Policy",
    "Paid Time Off Policy",
    "Performance Review Guidelines",
    "Equal Employment Opportunity Policy",
    "Employee Wellness and Benefits",
    "Learning and Development Policy",
    "Data Privacy & Confidentiality Policy",
    "Onboarding and Offboarding Procedures",
]

SUMMARY_TEMPLATES = [
    "This policy describes the organization’s commitments, expectations, and escalation paths for the stated topic.",
    "The document explains roles, responsibilities, and governance for people operations and compliance.",
    "This policy helps employees understand rules, benefits, and how to stay aligned with company values.",
    "The policy provides practical guidance, enforcement criteria, and review cycles.",
]


def render_policy_pdf(title: str, summary: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(output_path), pagesize=letter)
    width, height = letter

    canvas.setFont("Helvetica-Bold", 24)
    canvas.drawString(72, height - 96, title)

    canvas.setFont("Helvetica", 12)
    canvas.drawString(72, height - 130, f"Generated: {output_path.name}")
    canvas.drawString(72, height - 150, "Version: 1.0")

    body_y = height - 190
    canvas.setFont("Helvetica", 11)
    lines = summary.split(". ")
    for line in lines:
        if not line.strip():
            continue
        canvas.drawString(72, body_y, line.strip())
        body_y -= 18

    canvas.showPage()
    canvas.save()


def generate_hr_policy_pdfs(count: int = 7, output_dir: Path | str = "src/data/policies") -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    faker = Faker()

    policy_paths: list[Path] = []
    for idx in range(1, count + 1):
        title = choice(POLICY_TEMPLATES)
        summary = f"{choice(SUMMARY_TEMPLATES)} {faker.paragraph(nb_sentences=3)}"
        filename = f"{idx:02d}_{title.lower().replace(' ', '_')}.pdf"
        output_path = output_dir / filename
        render_policy_pdf(title, summary, output_path)
        policy_paths.append(output_path)

    return policy_paths


def main():
    destination = Path(settings.db_path).parent / "policies"
    print(f"Generating HR policy PDFs in {destination}")
    policies = generate_hr_policy_pdfs(count=7, output_dir=destination)

    print("Creating SQLite schema and seeding HR data...")
    create_tables()
    seed_database(num_employees=40, num_candidates=20)
    insert_policy_records(policies)

    print(f"Generated {len(policies)} PDFs and seeded {settings.db_path}")
    print("Policy files:")
    for path in policies:
        print(f" - {path}")


if __name__ == "__main__":
    main()
