from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_docling import DoclingLoader
from langchain_ollama import ChatOllama

RESUME_FOLDER = Path(r"C:/Users/draje/PycharmProjects/Resume parser/resumes")
CSV_FILE = Path("Resume_Details.csv")
CACHE_FILE = Path("resume_cache.json")
OLLAMA_MODEL = "qwen3"
SUPPORTED_EXTENSIONS = {".doc", ".docx", ".pdf"}
CSV_HEADERS = [
    "File Name", "Name", "YOE", "Email", "Phone", "LinkedIn",
    "Skills", "Education Details", "Companies Worked", "Status",
    "Processing Time Seconds",
]


class EducationItem(BaseModel):
    degree: str = Field(default="", description="Degree exactly as written.")
    specialization: str = Field(default="", description="Specialization exactly as written.")
    college_name: str = Field(default="", description="College or university exactly as written.")
    end_date: str = Field(default="", description="Graduation date or year exactly as written.")
    percentage_or_gpa: str = Field(default="", description="Percentage, GPA, CGPA, or grade.")


class EmploymentItem(BaseModel):
    company_name: str = Field(
        default="",
        description="Employer name only. Do not use project, customer, client, product, or application names.",
    )
    designation: str = Field(default="", description="Job title at this employer.")
    start_day: int = Field(default=0, ge=0, le=31)
    start_month: int = Field(default=0, ge=0, le=12)
    start_year: int = Field(default=0, ge=0)
    end_day: int = Field(default=0, ge=0, le=31)
    end_month: int = Field(default=0, ge=0, le=12)
    end_year: int = Field(default=0, ge=0)
    current: bool = Field(
        default=False,
        description="True only when the resume explicitly says Present, Current, Till Date, or equivalent.",
    )


class ResumeInfo(BaseModel):
    name: str = Field(default="", description="Candidate full name from the resume header.")
    email: str = Field(default="", description="Candidate email exactly as written.")
    phone: str = Field(default="", description="Candidate primary phone exactly as written.")
    linked_in: str = Field(default="", description="Candidate LinkedIn URL exactly as written.")
    skills: List[str] = Field(
        default_factory=list,
        description="Deduplicated technical skills explicitly mentioned in the resume.",
    )
    education_details: List[EducationItem] = Field(default_factory=list)
    companies_worked: List[EmploymentItem] = Field(
        default_factory=list,
        description="All employers from employment history, consolidated without project/customer entries.",
    )


BASE_SYSTEM_PROMPT = """
You are a strict resume information extraction engine.

Read the ENTIRE resume before producing the result.

Pay special attention to:
- Header and contact information
- Professional Summary
- Employment History
- Employer
- Work Experience
- Professional Experience
- Career History
- Technical Skills
- Education

Mandatory rules:
1. Extract only factual information explicitly present in the resume.
2. Never invent, infer, guess, or auto-complete missing values.
3. Never use placeholder values such as Rohit, John Doe, Jane Doe,
   rohit@example.com, example@gmail.com, test@example.com, or 1234567890.
4. If information is unavailable, return empty string, 0, false, or empty list.
5. Candidate name must come from the resume header or identity section.
6. Email and phone must belong to the candidate.
7. Extract employers, not project names, clients, customers, products, or applications.
8. Prefer Employer, Employment History, Work Experience, Professional Experience,
   and Career History sections for employment details.
9. Consolidate duplicate mentions of the same employer into one record.
10. Use the clearest and most complete employment dates found anywhere in the resume.
11. Extract month and year only when explicitly written.
12. If only a year is written, use month 0.
13. Set current=true only when the resume explicitly says Present, Current,
    Till Date, or equivalent.
14. For a current job, set end_day=0, end_month=0, and end_year=0.
15. Do not calculate total years of experience.
16. Return only the structured result required by the schema.
"""

RETRY_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT + """
The previous extraction failed validation. Re-read the entire resume carefully.
Do not use example values, do not skip employment sections, and do not treat
project customers as employers.
"""


def build_messages(file_name: str, resume_text: str, retry: bool = False) -> List:
    return [
        SystemMessage(content=RETRY_SYSTEM_PROMPT if retry else BASE_SYSTEM_PROMPT),
        HumanMessage(content=f"Resume file name: {file_name}\n\nResume text:\n{resume_text}"),
    ]


def load_resume_text(file_path: Path) -> str:
    extension = file_path.suffix.lower()

    if extension in {".doc", ".docx"}:
        loader = DoclingLoader(file_path=str(file_path))
        documents = loader.load()
        full_text = "\n".join(doc.page_content for doc in documents if doc.page_content)
    elif extension == ".pdf":
        loader = PyPDFLoader(str(file_path))
        pages = loader.load()
        full_text = "\n".join(page.page_content for page in pages if page.page_content)
    else:
        raise ValueError(f"Unsupported file type: {extension}")

    full_text = full_text.strip()
    if not full_text:
        raise ValueError("No readable text was extracted from the resume.")
    return full_text


def normalize_text(value: str) -> str:
    return " ".join((value or "").split()).strip()


def clean_skills(skills: List[str]) -> List[str]:
    result, seen = [], set()
    for skill in skills:
        value = normalize_text(skill)
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def clean_education(items: List[EducationItem]) -> List[EducationItem]:
    result, seen = [], set()
    for item in items:
        item.degree = normalize_text(item.degree)
        item.specialization = normalize_text(item.specialization)
        item.college_name = normalize_text(item.college_name)
        item.end_date = normalize_text(item.end_date)
        item.percentage_or_gpa = normalize_text(item.percentage_or_gpa)
        key = (
            item.degree.casefold(), item.specialization.casefold(),
            item.college_name.casefold(), item.end_date.casefold(),
        )
        if key in seen or not any([
            item.degree, item.specialization, item.college_name,
            item.end_date, item.percentage_or_gpa,
        ]):
            continue
        seen.add(key)
        result.append(item)
    return result


def clean_employment(items: List[EmploymentItem]) -> List[EmploymentItem]:
    result, seen = [], set()
    for job in items:
        job.company_name = normalize_text(job.company_name)
        job.designation = normalize_text(job.designation)
        if not job.company_name:
            continue
        key = (
            job.company_name.casefold(), job.start_month, job.start_year,
            job.end_month, job.end_year, job.current,
        )
        if key not in seen:
            seen.add(key)
            result.append(job)
    return result


PLACEHOLDER_NAMES = {"rohit", "john doe", "jane doe", "candidate name", "name"}
PLACEHOLDER_EMAILS = {
    "rohit@example.com", "john@example.com", "john.doe@example.com",
    "jane@example.com", "example@gmail.com", "test@example.com",
}


def validate_resume(resume: ResumeInfo) -> List[str]:
    errors = []
    resume.name = normalize_text(resume.name)
    resume.email = normalize_text(resume.email)
    resume.phone = normalize_text(resume.phone)
    resume.linked_in = normalize_text(resume.linked_in)
    resume.skills = clean_skills(resume.skills)
    resume.education_details = clean_education(resume.education_details)
    resume.companies_worked = clean_employment(resume.companies_worked)

    if not resume.name:
        errors.append("Candidate name is missing.")
    if resume.name.casefold() in PLACEHOLDER_NAMES:
        errors.append(f"Placeholder name returned: {resume.name}")
    if resume.email.casefold() in PLACEHOLDER_EMAILS or resume.email.casefold().endswith("@example.com"):
        errors.append(f"Placeholder email returned: {resume.email}")
    if not resume.companies_worked:
        errors.append("Employment history is empty.")
    elif not any(job.start_year > 0 for job in resume.companies_worked):
        errors.append("Companies were extracted without usable start dates.")

    return errors


def calculate_yoe(companies: List[EmploymentItem]) -> str:
    today = datetime.today()
    periods = []

    for company in companies:
        start_year = int(company.start_year or 0)
        start_month = int(company.start_month or 1)

        if company.current:
            end_year, end_month = today.year, today.month
        else:
            end_year = int(company.end_year or 0)
            end_month = int(company.end_month or 12)

        if start_year <= 0 or end_year <= 0:
            continue
        if not 1 <= start_month <= 12 or not 1 <= end_month <= 12:
            continue

        start_index = start_year * 12 + start_month
        end_index = end_year * 12 + end_month
        if end_index >= start_index:
            periods.append((start_index, end_index))

    if not periods:
        return "0.00"

    periods.sort(key=lambda item: item[0])
    merged = []
    for start_index, end_index in periods:
        if not merged or start_index > merged[-1][1] + 1:
            merged.append([start_index, end_index])
        else:
            merged[-1][1] = max(merged[-1][1], end_index)

    total_months = sum(end - start + 1 for start, end in merged)
    return f"{total_months // 12}.{total_months % 12:02d}"


def calculate_file_hash(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_cache() -> dict:
    if not CACHE_FILE.exists():
        return {}
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_cache(cache: dict) -> None:
    CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def initialize_csv() -> None:
    if CSV_FILE.exists():
        return
    with CSV_FILE.open("w", newline="", encoding="utf-8-sig") as csv_file:
        csv.writer(csv_file).writerow(CSV_HEADERS)


def append_success_row(file_path: Path, resume: ResumeInfo, yoe: str, processing_time: float) -> None:
    with CSV_FILE.open("a", newline="", encoding="utf-8-sig") as csv_file:
        csv.writer(csv_file).writerow([
            file_path.name,
            resume.name,
            yoe,
            resume.email,
            resume.phone,
            resume.linked_in,
            ", ".join(resume.skills),
            json.dumps([item.model_dump() for item in resume.education_details], ensure_ascii=False),
            json.dumps([item.model_dump() for item in resume.companies_worked], ensure_ascii=False),
            "Success",
            round(processing_time, 2),
        ])


def append_failure_row(file_path: Path, error_message: str, processing_time: float) -> None:
    with CSV_FILE.open("a", newline="", encoding="utf-8-sig") as csv_file:
        csv.writer(csv_file).writerow([
            file_path.name, "", "", "", "", "", "", "", "",
            f"Failed - {error_message}", round(processing_time, 2),
        ])


model = ChatOllama(model=OLLAMA_MODEL, temperature=0)
agent = create_agent(model=model, response_format=ResumeInfo)


def invoke_agent(file_path: Path, resume_text: str, retry: bool = False) -> ResumeInfo:
    result = agent.invoke({
        "messages": build_messages(file_path.name, resume_text, retry)
    })
    resume = result.get("structured_response")
    if resume is None:
        raise ValueError("The model did not return structured_response.")
    return resume


def extract_resume(file_path: Path, resume_text: str) -> ResumeInfo:
    print("Calling Ollama...")
    resume = invoke_agent(file_path, resume_text, retry=False)
    errors = validate_resume(resume)

    if not errors:
        return resume

    print("Validation failed:")
    for error in errors:
        print(f"  - {error}")

    print("Retrying once with stricter instructions...")
    resume = invoke_agent(file_path, resume_text, retry=False)
    errors = validate_resume(resume)

    if errors:
        raise ValueError("Validation failed after retry: " + " | ".join(errors))

    return resume


def main() -> None:
    initialize_csv()

    if not RESUME_FOLDER.exists():
        raise FileNotFoundError(f"Resume folder not found: {RESUME_FOLDER}")

    resume_files = sorted(
        path for path in RESUME_FOLDER.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    cache = load_cache()
    print(f"Found {len(resume_files)} resumes.")

    success_count = 0
    failure_count = 0
    skipped_count = 0

    for file_path in resume_files:
        print("\n" + "=" * 70)
        print(f"Processing: {file_path.name}")
        start_time = time.perf_counter()

        try:
            file_hash = calculate_file_hash(file_path)
            if cache.get(file_path.name) == file_hash:
                skipped_count += 1
                print("Skipped: file already processed and unchanged.")
                continue

            print("Extracting resume text...")
            resume_text = load_resume_text(file_path)
            resume = extract_resume(file_path, resume_text)
            yoe = calculate_yoe(resume.companies_worked)
            processing_time = time.perf_counter() - start_time

            print(f"Name: {resume.name}")
            print(f"Email: {resume.email}")
            print(f"Companies: {len(resume.companies_worked)}")
            print(f"YOE: {yoe}")

            append_success_row(file_path, resume, yoe, processing_time)
            cache[file_path.name] = file_hash
            save_cache(cache)
            success_count += 1
            print(f"Completed in {processing_time:.2f} seconds.")

        except Exception as error:
            processing_time = time.perf_counter() - start_time
            failure_count += 1
            print(f"Failed: {error}")
            append_failure_row(file_path, str(error), processing_time)

    print("\n" + "=" * 70)
    print("Resume parsing completed.")
    print(f"Successful: {success_count}")
    print(f"Failed: {failure_count}")
    print(f"Skipped: {skipped_count}")
    print(f"CSV saved to: {CSV_FILE.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()