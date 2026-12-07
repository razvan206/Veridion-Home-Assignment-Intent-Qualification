import pandas as pd
import ast
import json
import numpy as np
from google import genai
from google.genai import types
from typing import Optional, List
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util, CrossEncoder


load_dotenv()
df = pd.read_json("data/companies.jsonl", lines=True)

class CriteriiDeCautare(BaseModel):
    countries: Optional[List[str]] = Field(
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
        description="Cealalta parte din query obtinuta prin eliminarea sintaxei descriptive precum an, model de bussines, oras sau numar de angajati + 3 cuvinte similare"
    )

client = genai.Client()

def extrage_criterii(query_user: str) -> CriteriiDeCautare :
    response = client.models.generate_content(
        model = "gemini-3.5-flash-lite",
        contents=query_user,
        config=types.GenerateContentConfig(
            system_instruction = (
                "Esti un parser de interogari pentru o baza de date de companii. "
                "Extrage filterele structurate exacte din cererea utilizatorului si lasa in 'semantic_query' doar descrierea activitatii/industriei fara adjective geografie precum nord sud est europa/america etc. FOLOSESTE DOAR ENGLEZA "
                "In semantic_query vreau sa rescrii termenul ramas din query cu DOAR 3 termeni conexi industriei(CONCRETI SI SPECIFICI) "
            ),
            response_mime_type="application/json",
            response_schema=CriteriiDeCautare,
            temperature=0.0
            )
        )
    return response.parsed


def normalize_field(val):
    if isinstance(val, dict):
        return val
    if pd.isna(val) or val is None:
        return None
    if isinstance(val, str):
        val_clean = val.strip()
        if not val_clean:
            return None
        try:
            return ast.literal_eval(val_clean)
        except (ValueError, SyntaxError):
            return val
    return val

df["address"]=df["address"].apply(normalize_field)
df["primary_naics"] = df["primary_naics"].apply(normalize_field)
q = "Companies that manufacture or supply critical components for electric vehicle battery production"
criterii = extrage_criterii(q)
print("Query :", criterii.model_dump())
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

    if criterii.year_founded_min is not None:
        mask &= df["year_founded"] >= criterii.year_founded_min

    if criterii.countries:
        coduri_tari = [c for c in criterii.countries]
        cod_tara = df["address"].str["country_code"]
        mask &= cod_tara.isin(coduri_tari)   
    return df[mask]

df = filtru_companii_preliminar(df,criterii)
print(len(df))
print(df["operational_name"])
#operational_name, primary_naics, secondary_naics, description, bussines_model, core_offerings, tarket_markets

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="mps")

def build_doc(row):
    list_doc = []
    if pd.notna(row["operational_name"]) and str(row["operational_name"]).strip():
        list_doc.append("operational_name: " + str(row["operational_name"]).strip() + " - ")
    if isinstance(row["business_model"],list) and row["business_model"]:
        list_doc.append("business_model: "  + str(row["business_model"]).strip() + " - ")
    if isinstance(row["core_offerings"],list) and row["core_offerings"]:
        list_doc.append("core_offerings: " + str(row["core_offerings"]).strip() + " - ")
    if isinstance(row["primary_naics"], dict) and row["primary_naics"].get("label"):
        list_doc.append("primary_naics: " + str(row["primary_naics"].get("label")).strip() + " - ")
    if pd.notna(row["description"]) and str(row["description"]).strip():
        list_doc.append("description: " + str(row["description"]).strip())
    return "".join(list_doc)

lista_top_documente = df.apply(build_doc, axis=1)
df["lista_top_documente"] = lista_top_documente

lista_top_documente = df["lista_top_documente"].tolist()

doc_embedding = model.encode(
    lista_top_documente, convert_to_tensor=True, show_progress_bar=False
)
query_embedding = model.encode(
    criterii.semantic_query, convert_to_tensor=True, show_progress_bar=False
)

scoruri = util.cos_sim(query_embedding, doc_embedding)[0]

df["similarity_score"] = scoruri.cpu().numpy()
df = df.sort_values(by="similarity_score",ascending=False)

df = df.head(30)
lista_top_documente_v2 = df["lista_top_documente"].tolist()

print(df["operational_name"])

perechi_cross_encoder = [
    (criterii.semantic_query, text) for text in lista_top_documente_v2
]

cross_encoder = CrossEncoder("BAAI/bge-reranker-base", device="mps")

scoruri_cross_encoder = cross_encoder.predict(perechi_cross_encoder)
df["scoruri_cross_encoder"]=scoruri_cross_encoder
df=df.sort_values(by="scoruri_cross_encoder",ascending=False)
print(df.iloc[0])