import pandas as pd
import numpy as np
from google import genai
from google.genai import types
from typing import Optional, List
from pydantic import BaseModel, Field
from dotenv import load_dotenv


load_dotenv()
df = pd.read_json("data/companies.jsonl", lines=True)

class CriteriiDeCautare(BaseModel):
    countries_or_cities: Optional[List[str]] = Field(
        default=None,
        description="Coduri de tara ISO 3166-1 alpha-2 în litere mici (ex: 'ro', 'de', 'fr', 'es', 'pt', 'be'). Daca userul mentioneaza o regiune ex Europa converteste in codurile aferente tarii/tarilor respective."
    )
    employee_count_min: Optional[int] = Field(
        default=None,
        description="Numar minim de angajati (ex: 'more than 1,000 employees' -> 1000)"
    )
    employee_count_max: Optional[int] = Field(
        default=None,
        description="Numar maxim de angajati (ex: 'under 500 employees' -> 500)"
    )
    revenue_min: Optional[int] = Field(
        default=None,
        description="Venit minim în USD/EUR (ex: 'over 10M revenue' -> 10000000)"
    )
    year_founded_min: Optional[int] = Field(
        default=None,
        description="Anul minim de infiintare (ex: 'founded after 2015' -> 2015)"
    )
    is_public: Optional[bool] = Field(
        default=None,
        description="true daca cauta companii listate la bursa ('public'), False dacă sunt private, altfel None"
    )
    semantic_query: str = Field(
        description="Cealalta parte din query obtinuta prin eliminarea sintaxei descriptive precum an, model de bussines, oras sau numar de angajati"
    )

client = genai.Client()

def extrage_criterii(query_user: str) -> CriteriiDeCautare :
    response = client.models.generate_content(
        model = "gemini-3.5-flash-lite",
        contents=query_user,
        config=types.GenerateContentConfig(
            system_instruction = (
                "Esti un parser de interogari pentru o baza de date de companii. "
                "Extrage filterele structurate exacte din cererea utilizatorului si lasa in 'semantic_query' doar descrierea activitatii/industriei."
            ),
            response_mime_type="application/json",
            response_schema=CriteriiDeCautare,
            temperature=0.0
            )
        )
    return response.parsed

q = "Renewable energy equipment manufacturers in Scandinavia"
criterii = extrage_criterii(q)
print("Query1 :", criterii.model_dump())
print(len(df))

def filtru_companii_preliminar(df: pd.DataFrame, criterii: CriteriiDeCautare) -> pd.DataFrame:
    mask = pd.Series(True,index=df.index)
    if criterii.employee_count_min is not None:
        mask &= df["employee_count"] >= criterii.employee_count_min

    if criterii.employee_count_max is not None:
        mask &= df["employee_count"] <= criterii.employee_count_max

    if criterii.revenue_min is not None:
        mask &= df["revenue"] >= criterii.revenue_min

    if criterii.is_public is not None:
        mask &= df["is_public"] == criterii.is_public

    if criterii.countries_or_cities:
        coduri_tari = [c for c in criterii.countries_or_cities]
        cod_tara = df["address"].str["country_code"]
        mask &= cod_tara.isin(coduri_tari)   
    return df[mask]

df = filtru_companii_preliminar(df,criterii)
print(len(df))
