import datetime
from pathlib import Path
from typing import List, Dict

import pandas as pd

from pydantic import BaseModel, Field, model_validator

from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_docling import DoclingLoader
from langchain_community.document_loaders import PyPDFLoader
from datetime import datetime

current_date_str = datetime.now().strftime("%B %Y")  # e.g., "July 2026"
class ResumeInfo(BaseModel):
    """Resume Details"""

    name: str = Field(description="Candidate Name")

    email: str = Field(description="Email Address")

    linked_in: str = Field(description="LinkedIn Profile")

    phone: str = Field(description="Phone Number")

    skills: List[str] = Field(
        description="List of skills"
    )

    education_details: Dict = Field(
        description="""
        {
            education1:{
                college_name:"",
                degree:"",
                end_date:""
            }
        }
        """
    )

    companies_worked: Dict = Field(
        description="""
    Extract every company's employment timeline.

    Rules:
    1. Extract the month and year only when explicitly present in the resume.
    2. Do not invent January for a missing start month.
    3. Do not invent December for a missing end month.
    4. If only a year is present, set the corresponding month to 0.
    5. For current employment:
       current = true
       end_month = 0
       end_year = 0.
    6. Do not calculate total experience.

    Example:
    {
        "Company Name": {
            "designation": "Software Engineer",
            "start_month": 6,
            "start_year": 2021,
            "end_month": 3,
            "end_year": 2024,
            "current": false
        }
    }
    """
    )


from datetime import datetime
from typing import Dict, List, Tuple


def calculate_yoe(companies: Dict) -> str:
    """
    Calculate total years of experience without double-counting
    overlapping employment periods.

    Returns:
        Years.Months (Example: 8.07)
    """

    today = datetime.today()
    employment_periods: List[Tuple[int, int]] = []

    for company_name, data in companies.items():

        try:

            start_month = int(data.get("start_month", 0))
            start_year = int(data.get("start_year", 0))
            is_current = bool(data.get("current", False))

            # If start month is missing, assume January
            if start_month == 0:
                start_month = 1

            if is_current:

                end_month = today.month
                end_year = today.year

            else:

                end_month = int(data.get("end_month", 0))
                end_year = int(data.get("end_year", 0))

                # If end month is missing, assume December
                if end_month == 0:
                    end_month = 12

            # Validate values
            if (
                start_year <= 0
                or end_year <= 0
                or start_month not in range(1, 13)
                or end_month not in range(1, 13)
            ):
                print(
                    f"Skipping {company_name}: Invalid dates "
                    f"{start_month}/{start_year} - {end_month}/{end_year}"
                )
                continue

            # Convert to comparable month numbers
            start_index = start_year * 12 + start_month
            end_index = end_year * 12 + end_month

            if end_index < start_index:
                print(
                    f"Skipping {company_name}: End date before start date."
                )
                continue

            employment_periods.append(
                (start_index, end_index)
            )

        except Exception as error:

            print(
                f"Unable to process {company_name}: {error}"
            )

    if not employment_periods:
        return "0.00"

    # Sort employment periods
    employment_periods.sort(key=lambda x: x[0])

    # Merge overlapping periods
    merged_periods: List[List[int]] = []

    for start_index, end_index in employment_periods:

        if not merged_periods:

            merged_periods.append(
                [start_index, end_index]
            )

            continue

        previous_start, previous_end = merged_periods[-1]

        if start_index <= previous_end + 1:

            merged_periods[-1][1] = max(
                previous_end,
                end_index
            )

        else:

            merged_periods.append(
                [start_index, end_index]
            )

    # Calculate total months
    total_months = 0

    for start_index, end_index in merged_periods:

        total_months += (
            end_index - start_index + 1
        )

    years = total_months // 12
    months = total_months % 12

    return f"{years}.{months:02d}"

# -----------------------------------------------------------
# Prompt
# -----------------------------------------------------------

def get_prompt(resume_text):

    return [

        SystemMessage(
            content="""
You are an expert Resume Extraction Agent.

Extract only factual information from the resume.

If information is unavailable,
return empty string.

Do not hallucinate.

Return strictly according to the schema.
"""
        ),

        HumanMessage(content=resume_text)

    ]


# -----------------------------------------------------------
# Load Ollama
# -----------------------------------------------------------

model = ChatOllama(
    model="qwen3",
    temperature=0
)

agent = create_agent(
    model=model,
    response_format=ResumeInfo
)

loader = PyPDFLoader(str('C:/Users/draje/PycharmProjects/Resume parser/nandyala_sandeep_resume.pdf'))

pages = loader.load()

full_text = "\n".join(
    page.page_content
    for page in pages
)
print(full_text)
result = agent.invoke(

    {
        "messages": get_prompt(full_text)
    }

)

resume = result["structured_response"]

print("Extracted companies:")
print(resume.companies_worked)

yoe = calculate_yoe(
    resume.companies_worked
)

print(f"Calculated YOE: {yoe}")
print(resume)
print(yoe)

