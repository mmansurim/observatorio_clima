import json
import math
import re
import sqlite3
import time
import unicodedata
from datetime import date, datetime, timedelta
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from bs4 import BeautifulSoup
from lightgbm import LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# CONFIGURAÇÃO DA PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="Observatório do Clima — (2016–Hoje + 3 Anos)",
    page_icon="🌦️",
    layout="wide",
)

DB_PATH = "clima_ciiagro.db"
DATA_INICIO_PADRAO = date(2016, 1, 1)

CIIAGRO_FORM_URL = "http://www.ciiagro.org.br/atemporal"
CIIAGRO_ACTION_URL = "http://www.ciiagro.org.br/atemporal/executar"
CIIAGRO_EMA_URL = "https://www.ciiagro.org.br/ema/index.php"

# Catálogo oficial de estações CIIAGRO (estacao_id, nome_exibicao)
ESTACOES_CIIAGRO_LISTA = [
    ("5", "Adamantina"), ("383", "Adolfo"), ("227", "Águas de Lindóia"), ("217", "Águas de São Pedro"),
    ("314", "Agudos"), ("334", "Altair"), ("225", "Altinópolis"), ("93", "Alto Taquari"),
    ("228", "Americana"), ("9", "Amparo"), ("197", "Analândia"), ("98", "Andradina"),
    ("251", "Anhembi"), ("158", "Aparecida d´Oeste"), ("117", "Apiaí"), ("10", "Araçatuba"),
    ("359", "Arandu"), ("315", "Araraquara"), ("254", "Araras"), ("316", "Arealva"),
    ("201", "Artur Nogueira"), ("374", "Arujá"), ("11", "Assis"), ("7", "Atibaia"),
    ("12", "Auriflama"), ("84", "Avaré"), ("322", "Bariri"), ("293", "Barra do Chapéu"),
    ("294", "Barra do Turvo"), ("6", "Barra do Una"), ("189", "Barretos"), ("226", "Batatais"),
    ("92", "Bauru - Água Parada"), ("73", "Bebedouro"), ("325", "Biritiba Mirim (ID 325)"),
    ("373", "Biritiba Mirim (ID 373)"), ("317", "Boa Esperança do Sul"), ("106", "Bofete"),
    ("13", "Bom Jesus dos Perdões"), ("99", "Borborema"), ("263", "Botucatu"), ("14", "Bragança Paulista"),
    ("135", "Brodowski"), ("313", "Brotas"), ("144", "Buritama"), ("312", "Cabrália Paulista"),
    ("218", "Cabreúva"), ("241", "Caconde"), ("120", "Cajati"), ("8", "Cajuru"),
    ("3", "Campinas"), ("381", "Campinas - Campo Grande"), ("323", "Campinas - P Taquaral"),
    ("119", "Campo Limpo Paulista"), ("146", "Campos do Jordão"), ("310", "Campos Novos Paulista"),
    ("15", "Cananéia"), ("16", "Cândido Mota"), ("17", "Capão Bonito"), ("194", "Capivari"),
    ("18", "Caraguatatuba"), ("187", "Caraguatatuba-Massaguaçú"), ("170", "Cardoso"),
    ("125", "Casa Branca"), ("123", "Cássia dos Coqueiros"), ("53", "Catanduva"),
    ("302", "Cerquilho - ETEC"), ("256", "Charqueada"), ("19", "Colina"), ("191", "Colômbia"),
    ("40", "Cordeirópolis"), ("215", "Corumbataí"), ("200", "Cosmópolis"), ("94", "Costa Rica"),
    ("153", "Cristais Paulista"), ("382", "Cunha"), ("20", "Descalvado"), ("152", "Dirce Reis"),
    ("136", "Divinolândia"), ("232", "Dois Córregos"), ("21", "Dracena"), ("154", "Duartina"),
    ("155", "Echaporã"), ("161", "Edeia"), ("295", "Eldorado"), ("261", "Elias Fausto"),
    ("213", "Engenheiro Coelho"), ("22", "Espírito Santo do Pinhal"), ("301", "Estação teste GHM"),
    ("156", "Estrela d´Oeste"), ("23", "Extrema"), ("24", "Fernandópolis"), ("157", "Florínea"),
    ("185", "Franca"), ("110", "Gália"), ("174", "Garça"), ("179", "General Salgado"),
    ("97", "Guaíra"), ("308", "Guapiara"), ("190", "Guaraci"), ("259", "Guariba"),
    ("335", "Guarulhos"), ("105", "Herculândia"), ("204", "Holambra"), ("231", "Hortolândia"),
    ("336", "Ibirarema"), ("318", "Ibitinga"), ("337", "Ibiúna"), ("104", "Iepê"),
    ("182", "Igarapava"), ("296", "Iguape"), ("297", "Ilha Comprida"), ("338", "Ilha Solteira"),
    ("25", "Ilhabela"), ("115", "Ilhabela Norte"), ("26", "Indaiatuba"), ("171", "Indiaporã"),
    ("27", "Ipaussu"), ("209", "Ipeúna"), ("118", "Iporanga"), ("214", "Iracemápolis"),
    ("28", "Itaberá"), ("358", "Itaí"), ("116", "Itaóca"), ("29", "Itapetininga"),
    ("264", "Itapeva"), ("206", "Itapira"), ("298", "Itapirapuã Paulista"), ("188", "Itararé"),
    ("31", "Itariri"), ("32", "Itatiba"), ("246", "Itirapina"), ("229", "Itu"),
    ("303", "Itu - FATEC"), ("247", "Itupeva"), ("184", "Ituverava"), ("30", "Jaborandi"),
    ("339", "Jaboticabal"), ("33", "Jacupiranga"), ("34", "Jaguariúna"), ("35", "Jales"),
    ("248", "Jarinu"), ("111", "Jaú"), ("235", "Jeriquara"), ("252", "Joanópolis"),
    ("340", "José Bonifácio"), ("37", "Jundiaí"), ("38", "Jundiaí - ETEC"), ("107", "Juquiá"),
    ("39", "Juquitiba"), ("364", "Laranjal Paulista"), ("240", "Limeira"), ("341", "Lins"),
    ("304", "Mairinque - ETEC"), ("253", "Mairiporã"), ("41", "Manduri"), ("342", "Maracaí"),
    ("42", "Marília"), ("343", "Matão"), ("233", "Miguelópolis"), ("43", "Miracatu"),
    ("344", "Mirandópolis"), ("168", "Mirante do Paranapanema"), ("44", "Mirassol"), ("45", "Mococa"),
    ("370", "Mogi das Cruzes - Biritiba"), ("371", "Mogi das Cruzes - COBAL"),
    ("369", "Mogi das Cruzes - Cocuera"), ("372", "Mogi das Cruzes - Jundiapeba"),
    ("198", "Mogi Guaçu"), ("196", "Mogi Mirim"), ("257", "Mombuca"), ("46", "Monte Alegre do Sul"),
    ("47", "Monte Aprazível"), ("48", "Monte Azul Paulista"), ("230", "Monte Mor"),
    ("265", "Monte Verde"), ("345", "Morrinhos"), ("95", "Morro Vermelho"), ("207", "Morungaba"),
    ("4", "Nazaré Paulista"), ("151", "Nhandeara"), ("180", "Nova Alvorada do Sul"),
    ("177", "Nova Granada"), ("50", "Nova Odessa"), ("234", "Nuporanga"), ("178", "Olímpia"),
    ("320", "Osvaldo Cruz"), ("162", "Ourinhos"), ("51", "Palmital"), ("311", "Paraguaçu Paulista"),
    ("52", "Paranapanema"), ("100", "Pardinho"), ("54", "Pariquera-Açu"), ("299", "Pariquera-Açu 2"),
    ("224", "Patrocínio Paulista"), ("199", "Paulínia"), ("55", "Paulo de Faria"),
    ("319", "Pederneiras"), ("141", "Pedra Bela"), ("167", "Pedregulho"), ("203", "Pedreira"),
    ("163", "Pedrinhas Paulista"), ("300", "Pedro de Toledo"), ("346", "Penápolis"),
    ("363", "Pereiras"), ("96", "Perolândia"), ("56", "Peruíbe"), ("347", "Piacatu"),
    ("348", "Piedade"), ("305", "Piedade - ETEC"), ("108", "Pindamonhangaba"), ("57", "Pindorama"),
    ("260", "Pinhalzinho"), ("58", "Piracaia"), ("59", "Piracicaba"),
    ("219", "Piracicaba - Vila Califórnia"), ("60", "Piraju"), ("101", "Piratininga"),
    ("361", "Porto Feliz"), ("169", "Presidente Epitácio"), ("61", "Presidente Prudente"),
    ("62", "Promissão"), ("349", "Quatá"), ("258", "Rafard"), ("309", "Rancharia"),
    ("63", "Registro"), ("109", "Registro Unesp"), ("64", "Ribeira"), ("65", "Ribeirão Preto"),
    ("181", "Rio Brilhante"), ("262", "Rio Claro"), ("121", "Rio Claro (GO)"),
    ("220", "Rio das Pedras"), ("166", "Riversul"), ("368", "Salesópolis - CA"),
    ("367", "Salesópolis - NS Remédios"), ("221", "Saltinho"), ("222", "Salto"),
    ("202", "Santa Bárbara d´Oeste"), ("350", "Santa Cruz das Palmeiras"),
    ("103", "Santa Cruz do Rio Pardo"), ("351", "Santa Cruz do Rio Pardo -"),
    ("67", "Santa Fé do Sul"), ("255", "Santa Gertrudes"), ("216", "Santa Maria da Serra"),
    ("159", "Santa Salete"), ("210", "Santo Antônio de Posse"), ("68", "Santos"),
    ("69", "São João da Boa Vista"), ("183", "São Joaquim da Barra"), ("70", "São José do Rio Pardo"),
    ("71", "São José do Rio Preto"), ("72", "São Lourenço da Serra"), ("102", "São Manuel"),
    ("307", "São Miguel Arcanjo"), ("352", "São Paulo"), ("74", "São Pedro"),
    ("75", "São Pedro do Turvo"), ("112", "São Roque"), ("76", "São Sebastião - Maresias"),
    ("140", "São Sebastião da Grama"), ("77", "São Simão"), ("267", "Sapucaí Mirim"),
    ("357", "Sarapuí"), ("78", "Sarutaiá"), ("160", "Serra Grande"), ("212", "Serra Negra"),
    ("79", "Sertãozinho"), ("80", "Sete Barras"), ("208", "Socorro"), ("353", "Sorocaba"),
    ("81", "Sumaré"), ("365", "Suzano - Sete Cruzes"), ("366", "Suzano - Tijuco Preto"),
    ("321", "Tabatinga"), ("124", "Tambau"), ("82", "Tapiraí"), ("83", "Taquarituba"),
    ("164", "Tarumã"), ("113", "Tatuí"), ("306", "Tatuí - FATEC"), ("355", "Taubaté"),
    ("165", "Tejupá"), ("36", "Teodoro Sampaio"), ("49", "Terra Roxa"), ("375", "Teste11"),
    ("362", "teste300"), ("114", "Tietê"), ("266", "Toledo"), ("239", "Torrinha"),
    ("249", "Tuiuti"), ("85", "Tupã"), ("86", "Tupi Paulista"), ("356", "Ubarana"),
    ("87", "Ubatuba"), ("186", "Ubatuba - Rio Escuro"), ("223", "Ubatuba - Ubatumirim"),
    ("205", "Valinhos"), ("88", "Valparaíso"), ("89", "Vargem"), ("90", "Vargem Grande do Sul"),
    ("250", "Várzea Paulista"), ("195", "Vinhedo"), ("66", "Viradouro"), ("91", "Votuporanga"),
]

MAPA_ESTACOES_NOME_PARA_ID: Dict[str, str] = {nome: eid for eid, nome in ESTACOES_CIIAGRO_LISTA}
MAPA_ESTACOES_ID_PARA_NOME: Dict[str, str] = {eid: nome for eid, nome in ESTACOES_CIIAGRO_LISTA}


def _normalizar_texto(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", (texto or "").strip().lower())
        if unicodedata.category(c) != "Mn"
    )


ESTACOES_CIIAGRO_CONHECIDAS: Dict[str, str] = {
    _normalizar_texto(nome): eid for eid, nome in ESTACOES_CIIAGRO_LISTA
}


# ==============================================================================
# CAMADA DE BANCO DE DADOS (SQLITE)
# ==============================================================================
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dados_meteorologicos (
                cidade TEXT NOT NULL,
                data TEXT NOT NULL,
                t_min REAL,
                t_med REAL,
                t_max REAL,
                umidade REAL,
                precipitacao REAL,
                origem_provedor TEXT,
                fonte TEXT,
                atualizado_em TEXT,
                PRIMARY KEY (cidade, data)
            )
        """)
        cols_existentes = [
            row[1] for row in conn.execute("PRAGMA table_info(dados_meteorologicos)").fetchall()
        ]
        if "origem_provedor" not in cols_existentes:
            conn.execute("ALTER TABLE dados_meteorologicos ADD COLUMN origem_provedor TEXT")
            conn.execute("""
                UPDATE dados_meteorologicos
                SET origem_provedor = COALESCE(fonte, 'CIIAGRO')
                WHERE origem_provedor IS NULL
            """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cidades_config (
                cidade TEXT PRIMARY KEY,
                uf TEXT DEFAULT 'SP',
                latitude REAL,
                longitude REAL,
                codigo_ciiagro TEXT,
                ultima_coleta TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS estacoes_ciiagro_geo (
                estacao_id TEXT PRIMARY KEY,
                cidade TEXT NOT NULL,
                titulo_ema TEXT,
                latitude REAL,
                longitude REAL,
                altitude REAL,
                fonte TEXT,
                atualizado_em TEXT
            )
        """)
        conn.commit()


def obter_ultima_data_db(cidade: str) -> Optional[date]:
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "SELECT MAX(data) FROM dados_meteorologicos WHERE cidade = ?",
            (cidade.strip().upper(),),
        )
        row = cur.fetchone()
        if row and row[0]:
            return datetime.strptime(row[0], "%Y-%m-%d").date()
    return None


def obter_datas_existentes_db(cidade: str) -> set[date]:
    """Retorna o conjunto de todas as datas já armazenadas no banco para a cidade."""
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT data
            FROM dados_meteorologicos
            WHERE cidade = ?
              AND t_max IS NOT NULL
              AND t_min IS NOT NULL
              AND precipitacao IS NOT NULL
            """,
            (cidade.strip().upper(),),
        ).fetchall()
    datas = set()
    for (d_str,) in rows:
        try:
            datas.add(datetime.strptime(str(d_str)[:10], "%Y-%m-%d").date())
        except Exception:
            pass
    return datas


def obter_codigo_ciiagro_salvo(cidade: str) -> Optional[str]:
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "SELECT codigo_ciiagro FROM cidades_config WHERE cidade = ?",
            (cidade.strip().upper(),),
        )
        row = cur.fetchone()
        if row and row[0]:
            return str(row[0]).strip()
    return None


def salvar_codigo_ciiagro_config(cidade: str, codigo_ciiagro: str):
    cidade_norm = cidade.strip().upper()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO cidades_config (cidade, codigo_ciiagro)
            VALUES (?, ?)
            ON CONFLICT(cidade) DO UPDATE SET codigo_ciiagro = excluded.codigo_ciiagro
        """, (cidade_norm, str(codigo_ciiagro).strip()))
        conn.commit()


def salvar_dados_db(cidade: str, df: pd.DataFrame, fonte: str, codigo_ciiagro: Optional[str] = None):
    if df.empty:
        return
    cidade_norm = cidade.strip().upper()
    agora = datetime.now().isoformat(timespec="seconds")

    registros = []
    for _, r in df.iterrows():
        origem_linha = (
            str(r["origem_provedor"])
            if "origem_provedor" in df.columns and pd.notna(r["origem_provedor"])
            else "CIIAGRO"
        )
        fonte_linha = (
            str(r["fonte"])
            if "fonte" in df.columns and pd.notna(r["fonte"])
            else fonte
        )
        registros.append((
            cidade_norm,
            pd.to_datetime(r["data"]).strftime("%Y-%m-%d"),
            None if pd.isna(r["t_min"]) else float(r["t_min"]),
            None if pd.isna(r["t_med"]) else float(r["t_med"]),
            None if pd.isna(r["t_max"]) else float(r["t_max"]),
            None if pd.isna(r["umidade"]) else float(r["umidade"]),
            None if pd.isna(r["precipitacao"]) else float(r["precipitacao"]),
            origem_linha,
            fonte_linha,
            agora,
        ))

    with sqlite3.connect(DB_PATH) as conn:
        conn.executemany("""
            INSERT INTO dados_meteorologicos
            (cidade, data, t_min, t_med, t_max, umidade, precipitacao, origem_provedor, fonte, atualizado_em)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cidade, data) DO UPDATE SET
                t_min = excluded.t_min,
                t_med = excluded.t_med,
                t_max = excluded.t_max,
                umidade = excluded.umidade,
                precipitacao = excluded.precipitacao,
                origem_provedor = excluded.origem_provedor,
                fonte = excluded.fonte,
                atualizado_em = excluded.atualizado_em
        """, registros)
        conn.execute("""
            INSERT INTO cidades_config (cidade, codigo_ciiagro, ultima_coleta)
            VALUES (?, ?, ?)
            ON CONFLICT(cidade) DO UPDATE SET
                codigo_ciiagro = COALESCE(excluded.codigo_ciiagro, cidades_config.codigo_ciiagro),
                ultima_coleta = excluded.ultima_coleta
        """, (cidade_norm, codigo_ciiagro, agora))
        conn.commit()


def limpar_todos_registros_cidade(cidade: str) -> int:
    """Remove todos os registros da cidade no banco para reconstrução limpa."""
    cidade_norm = cidade.strip().upper()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "DELETE FROM dados_meteorologicos WHERE cidade = ?",
            (cidade_norm,),
        )
        conn.commit()
        return cur.rowcount


COORDENADAS_APOIO_BR: Dict[str, Tuple[float, float]] = {
    "batatais": (-20.8903, -47.5886),
    "ribeirao preto": (-21.1775, -47.8103),
    "franca": (-20.5386, -47.4008),
    "sao paulo": (-23.5505, -46.6333),
    "campinas": (-22.9099, -47.0626),
    "piracicaba": (-22.7253, -47.6492),
    "botucatu": (-22.8858, -48.4450),
    "jaboticabal": (-21.2547, -48.3222),
    "araraquara": (-21.7845, -48.1786),
    "barretos": (-20.5572, -48.5678),
    "sorocaba": (-23.5015, -47.4526),
    "sao jose do rio preto": (-20.8197, -49.3794),
}


def obter_coordenadas_cidade_api(cidade: str, estado: str = "São Paulo") -> Optional[Tuple[float, float]]:
    """Consulta API de geocodificação para obter latitude/longitude da cidade."""
    cid_norm = _normalizar_texto(cidade)
    est_norm = _normalizar_texto(estado)

    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": cidade.strip(), "count": 10, "language": "pt", "format": "json"},
            timeout=12,
        )
        resp.raise_for_status()
        results = resp.json().get("results", []) or []
        for item in results:
            if item.get("country_code") == "BR":
                admin1_norm = _normalizar_texto(item.get("admin1") or "")
                if not est_norm or est_norm in admin1_norm:
                    return float(item["latitude"]), float(item["longitude"])
        for item in results:
            if item.get("country_code") == "BR":
                return float(item["latitude"]), float(item["longitude"])
    except Exception:
        pass

    try:
        nom_resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={
                "city": cidade.strip(),
                "state": estado.strip(),
                "country": "Brazil",
                "format": "json",
                "limit": 1,
            },
            headers={"User-Agent": "ObservatorioClimaCIIAGRO/1.0"},
            timeout=12,
        )
        nom_resp.raise_for_status()
        nom_data = nom_resp.json()
        if nom_data:
            return float(nom_data[0]["lat"]), float(nom_data[0]["lon"])
    except Exception:
        pass

    if cid_norm in COORDENADAS_APOIO_BR:
        return COORDENADAS_APOIO_BR[cid_norm]
    return None


def obter_coordenadas_estacao_ciiagro_ema(
    estacao_id: str,
    cidade: str,
    forcar_atualizacao: bool = False,
) -> Optional[dict]:
    """
    Lê exclusivamente do banco SQLite (tabela `estacoes_ciiagro_geo`) a latitude,
    longitude e altitude já cadastradas para a estação selecionada.
    """
    est_id_str = str(estacao_id).strip()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT estacao_id, cidade, titulo_ema, latitude, longitude, altitude, fonte
            FROM estacoes_ciiagro_geo
            WHERE estacao_id = ?
              AND latitude IS NOT NULL
              AND longitude IS NOT NULL
            """,
            (est_id_str,),
        ).fetchone()
        if row:
            return {
                "lat": float(row[3]),
                "lon": float(row[4]),
                "alt": float(row[5]) if row[5] is not None else None,
                "titulo_ema": row[2] or row[1] or cidade,
                "fonte_coord": f"Tabela SQLite `estacoes_ciiagro_geo` ({row[6] or 'SQLite'})",
            }
    return None


def obter_coordenadas_complemento_sqlite(
    cidade: str,
    estacao_id: str = "",
    estado: str = "São Paulo",
) -> Optional[Tuple[float, float, str]]:
    """
    Busca latitude e longitude no banco SQLite para a cidade/estação selecionada:
    1) Tabela `estacoes_ciiagro_geo` (por `estacao_id` ou nome da cidade)
    2) Tabela `cidades_config` (por nome da cidade)
    3) Fallback por `obter_coordenadas_cidade_api` caso o SQLite ainda não tenha coordenadas.
    Retorna `(lat, lon, origem_coord)`.
    """
    cidade_norm = cidade.strip().upper()
    est_id_str = str(estacao_id).strip()

    with sqlite3.connect(DB_PATH) as conn:
        if est_id_str:
            row_geo = conn.execute(
                """
                SELECT latitude, longitude
                FROM estacoes_ciiagro_geo
                WHERE estacao_id = ?
                  AND latitude IS NOT NULL
                  AND longitude IS NOT NULL
                """,
                (est_id_str,),
            ).fetchone()
            if row_geo:
                return float(row_geo[0]), float(row_geo[1]), f"SQLite estacoes_ciiagro_geo (ID {est_id_str})"

        row_cid_geo = conn.execute(
            """
            SELECT latitude, longitude
            FROM estacoes_ciiagro_geo
            WHERE UPPER(TRIM(cidade)) = ?
              AND latitude IS NOT NULL
              AND longitude IS NOT NULL
            """,
            (cidade_norm,),
        ).fetchone()
        if row_cid_geo:
            return float(row_cid_geo[0]), float(row_cid_geo[1]), f"SQLite estacoes_ciiagro_geo ({cidade_norm})"

        row_cfg = conn.execute(
            """
            SELECT latitude, longitude
            FROM cidades_config
            WHERE cidade = ?
              AND latitude IS NOT NULL
              AND longitude IS NOT NULL
            """,
            (cidade_norm,),
        ).fetchone()
        if row_cfg:
            return float(row_cfg[0]), float(row_cfg[1]), f"SQLite cidades_config ({cidade_norm})"

    coords_api = obter_coordenadas_cidade_api(cidade, estado)
    if coords_api:
        return coords_api[0], coords_api[1], "Geocodificação/Apoio"
    return None


def coletar_complemento_open_meteo(
    lat: float,
    lon: float,
    data_ini: date,
    data_fim: date,
    origem_coord: str = "SQLite",
) -> pd.DataFrame:
    """
    Busca na Open-Meteo (Archive API para histórico e Forecast API para dias recentes)
    os dados diários faltantes (`t_max`, `t_min`, `t_med`, `umidade`, `precipitacao`)
    entre `data_ini` e `data_fim` usando a `lat` e `lon` obtidas do SQLite.
    """
    if data_ini > data_fim:
        return pd.DataFrame()

    hoje = date.today()
    variaveis_daily = [
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "relative_humidity_2m_mean",
        "precipitation_sum",
    ]
    dfs = []

    fim_archive = min(data_fim, hoje - timedelta(days=5))
    if data_ini <= fim_archive:
        try:
            r_arch = requests.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": data_ini.strftime("%Y-%m-%d"),
                    "end_date": fim_archive.strftime("%Y-%m-%d"),
                    "daily": variaveis_daily,
                    "timezone": "America/Sao_Paulo",
                },
                timeout=30,
            )
            r_arch.raise_for_status()
            d_arch = r_arch.json().get("daily", {}) or {}
            if "time" in d_arch:
                t_max_s = pd.to_numeric(d_arch.get("temperature_2m_max", []), errors="coerce")
                t_min_s = pd.to_numeric(d_arch.get("temperature_2m_min", []), errors="coerce")
                t_med_s = pd.to_numeric(d_arch.get("temperature_2m_mean", []), errors="coerce")
                t_med_s = pd.Series(t_med_s).fillna(((pd.Series(t_max_s) + pd.Series(t_min_s)) / 2.0)).round(2)
                chuva_s = pd.to_numeric(d_arch.get("precipitation_sum", []), errors="coerce")
                chuva_s = pd.Series(chuva_s).clip(lower=0.0).fillna(0.0).round(1)
                umid_s = pd.to_numeric(d_arch.get("relative_humidity_2m_mean", []), errors="coerce")
                umid_s = pd.Series(umid_s).round(1)

                dfs.append(pd.DataFrame({
                    "data": pd.to_datetime(d_arch["time"]),
                    "t_max": pd.Series(t_max_s).round(1),
                    "t_min": pd.Series(t_min_s).round(1),
                    "t_med": t_med_s,
                    "umidade": umid_s,
                    "precipitacao": chuva_s,
                }))
        except Exception:
            pass

    ini_recente = max(data_ini, hoje - timedelta(days=6))
    if ini_recente <= data_fim:
        try:
            dias_passados = max(1, (hoje - ini_recente).days + 1)
            r_rec = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "past_days": min(dias_passados, 16),
                    "forecast_days": 1,
                    "daily": variaveis_daily,
                    "timezone": "America/Sao_Paulo",
                },
                timeout=25,
            )
            r_rec.raise_for_status()
            d_rec = r_rec.json().get("daily", {}) or {}
            if "time" in d_rec:
                t_max_r = pd.to_numeric(d_rec.get("temperature_2m_max", []), errors="coerce")
                t_min_r = pd.to_numeric(d_rec.get("temperature_2m_min", []), errors="coerce")
                t_med_r = pd.to_numeric(d_rec.get("temperature_2m_mean", []), errors="coerce")
                t_med_r = pd.Series(t_med_r).fillna(((pd.Series(t_max_r) + pd.Series(t_min_r)) / 2.0)).round(2)
                chuva_r = pd.to_numeric(d_rec.get("precipitation_sum", []), errors="coerce")
                chuva_r = pd.Series(chuva_r).clip(lower=0.0).fillna(0.0).round(1)
                umid_r = pd.to_numeric(d_rec.get("relative_humidity_2m_mean", []), errors="coerce")
                umid_r = pd.Series(umid_r).round(1)

                df_r = pd.DataFrame({
                    "data": pd.to_datetime(d_rec["time"]),
                    "t_max": pd.Series(t_max_r).round(1),
                    "t_min": pd.Series(t_min_r).round(1),
                    "t_med": t_med_r,
                    "umidade": umid_r,
                    "precipitacao": chuva_r,
                })
                df_r = df_r[
                    (df_r["data"].dt.date >= ini_recente)
                    & (df_r["data"].dt.date <= data_fim)
                ]
                dfs.append(df_r)
        except Exception:
            pass

    if not dfs:
        return pd.DataFrame()

    df_om = (
        pd.concat(dfs, ignore_index=True)
        .dropna(subset=["data"])
        .drop_duplicates(subset=["data"], keep="last")
        .sort_values("data")
        .reset_index(drop=True)
    )
    df_om = df_om[(df_om["data"].dt.date >= data_ini) & (df_om["data"].dt.date <= data_fim)].copy()
    if df_om.empty:
        return pd.DataFrame()

    df_om["origem_provedor"] = "OPEN-METEO"
    df_om["fonte"] = f"Open-Meteo ({lat:.4f}, {lon:.4f} — {origem_coord})"
    return df_om


def buscar_umidade_api_open_meteo(
    cidade: str,
    estado: str,
    data_ini: date,
    data_fim: date,
    estacao_id: str = "",
) -> pd.DataFrame:
    """
    Busca exclusivamente a umidade relativa média diária (%) via API pública
    Open-Meteo (Archive API para histórico e Forecast API para dias recentes),
    priorizando latitude/longitude do SQLite. Retorna DataFrame com ['data', 'umidade'].
    """
    coords_sq = obter_coordenadas_complemento_sqlite(cidade=cidade, estacao_id=estacao_id, estado=estado)
    if not coords_sq or data_ini > data_fim:
        return pd.DataFrame(columns=["data", "umidade"])

    lat, lon, _ = coords_sq
    hoje = date.today()
    dfs = []

    fim_archive = min(data_fim, hoje - timedelta(days=5))
    if data_ini <= fim_archive:
        try:
            r_arch = requests.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": data_ini.strftime("%Y-%m-%d"),
                    "end_date": fim_archive.strftime("%Y-%m-%d"),
                    "daily": ["relative_humidity_2m_mean"],
                    "timezone": "America/Sao_Paulo",
                },
                timeout=30,
            )
            r_arch.raise_for_status()
            d_arch = r_arch.json().get("daily", {}) or {}
            if "time" in d_arch and "relative_humidity_2m_mean" in d_arch:
                dfs.append(pd.DataFrame({
                    "data": pd.to_datetime(d_arch["time"]),
                    "umidade": pd.to_numeric(d_arch["relative_humidity_2m_mean"], errors="coerce"),
                }))
        except Exception:
            pass

    ini_recente = max(data_ini, hoje - timedelta(days=6))
    if ini_recente <= data_fim:
        try:
            dias_passados = max(1, (hoje - ini_recente).days + 1)
            r_rec = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "past_days": min(dias_passados, 14),
                    "forecast_days": 1,
                    "daily": ["relative_humidity_2m_mean"],
                    "timezone": "America/Sao_Paulo",
                },
                timeout=20,
            )
            r_rec.raise_for_status()
            d_rec = r_rec.json().get("daily", {}) or {}
            if "time" in d_rec and "relative_humidity_2m_mean" in d_rec:
                df_r = pd.DataFrame({
                    "data": pd.to_datetime(d_rec["time"]),
                    "umidade": pd.to_numeric(d_rec["relative_humidity_2m_mean"], errors="coerce"),
                })
                df_r = df_r[
                    (df_r["data"].dt.date >= ini_recente)
                    & (df_r["data"].dt.date <= data_fim)
                ]
                dfs.append(df_r)
        except Exception:
            pass

    if not dfs:
        return pd.DataFrame(columns=["data", "umidade"])

    df_umid = (
        pd.concat(dfs, ignore_index=True)
        .dropna(subset=["data"])
        .drop_duplicates(subset=["data"], keep="last")
        .sort_values("data")
        .reset_index(drop=True)
    )
    df_umid["umidade"] = df_umid["umidade"].round(1)
    return df_umid[["data", "umidade"]]


def sincronizar_umidade_api_banco_db(
    cidade: str,
    estado: str = "São Paulo",
    estacao_id: str = "",
) -> int:
    """
    Busca na API externa os valores de umidade relativa (%) para as datas
    armazenadas no SQLite da cidade com umidade ausente e atualiza o banco.
    """
    cidade_norm = cidade.strip().upper()
    with sqlite3.connect(DB_PATH) as conn:
        df_datas = pd.read_sql_query(
            """
            SELECT data, umidade
            FROM dados_meteorologicos
            WHERE cidade = ?
            ORDER BY data ASC
            """,
            conn,
            params=(cidade_norm,),
        )
        if df_datas.empty:
            return 0

        faltantes = df_datas[df_datas["umidade"].isna()]
        if faltantes.empty:
            return 0

        d_ini = datetime.strptime(str(faltantes["data"].min())[:10], "%Y-%m-%d").date()
        d_fim = datetime.strptime(str(faltantes["data"].max())[:10], "%Y-%m-%d").date()

        df_api_umid = buscar_umidade_api_open_meteo(cidade, estado, d_ini, d_fim, estacao_id=estacao_id)
        if df_api_umid.empty:
            return 0

        mapa_umid = {
            pd.to_datetime(r["data"]).strftime("%Y-%m-%d"): (
                None if pd.isna(r["umidade"]) else float(r["umidade"])
            )
            for _, r in df_api_umid.iterrows()
        }

        updates = []
        for _, row in faltantes.iterrows():
            d_key = str(row["data"])[:10]
            if d_key in mapa_umid and mapa_umid[d_key] is not None:
                updates.append((mapa_umid[d_key], cidade_norm, d_key))

        if updates:
            conn.executemany(
                """
                UPDATE dados_meteorologicos
                SET umidade = ?
                WHERE cidade = ? AND data = ?
                """,
                updates,
            )
            conn.commit()
        return len(updates)


def carregar_dados_db(cidade: str) -> pd.DataFrame:
    cidade_norm = cidade.strip().upper()
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            """
            SELECT data, t_min, t_med, t_max, umidade, precipitacao, origem_provedor, fonte
            FROM dados_meteorologicos
            WHERE cidade = ?
            ORDER BY data ASC
            """,
            conn,
            params=(cidade_norm,),
        )
    if not df.empty:
        df["data"] = pd.to_datetime(df["data"])
    return df


def carregar_dados_brutos_banco_db(cidade: str) -> pd.DataFrame:
    """Retorna exatamente todas as colunas armazenadas no SQLite para a cidade selecionada."""
    cidade_norm = cidade.strip().upper()
    with sqlite3.connect(DB_PATH) as conn:
        df_db = pd.read_sql_query(
            """
            SELECT cidade, data, t_min, t_med, t_max, umidade, precipitacao, origem_provedor, fonte, atualizado_em
            FROM dados_meteorologicos
            WHERE cidade = ?
            ORDER BY data DESC
            """,
            conn,
            params=(cidade_norm,),
        )
    return df_db


# ==============================================================================
# TRATAMENTO DE OUTLIERS DE TEMPERATURA ANTES DA INSERÇÃO NO BANCO
# ==============================================================================
def tratar_outliers_temperatura(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Detecta e corrige valores anômalos/outliers em t_max, t_min e t_med antes da
    gravação no SQLite para evitar distorções nos indicadores e nas previsões LightGBM.
    """
    if df.empty:
        return df, 0

    df_clean = df.sort_values("data").copy().reset_index(drop=True)
    df_clean["t_max"] = pd.to_numeric(df_clean["t_max"], errors="coerce")
    df_clean["t_min"] = pd.to_numeric(df_clean["t_min"], errors="coerce")
    if "t_med" in df_clean.columns:
        df_clean["t_med"] = pd.to_numeric(df_clean["t_med"], errors="coerce")
    else:
        df_clean["t_med"] = np.nan

    outliers_corrigidos = 0

    mask_invertido = (
        df_clean["t_min"].notna()
        & df_clean["t_max"].notna()
        & (df_clean["t_min"] > df_clean["t_max"])
        & (df_clean["t_min"].between(-5.0, 46.0))
        & (df_clean["t_max"].between(-5.0, 46.0))
    )
    if mask_invertido.any():
        outliers_corrigidos += int(mask_invertido.sum())
        tmax_tmp = df_clean.loc[mask_invertido, "t_min"].copy()
        tmin_tmp = df_clean.loc[mask_invertido, "t_max"].copy()
        df_clean.loc[mask_invertido, "t_max"] = tmax_tmp
        df_clean.loc[mask_invertido, "t_min"] = tmin_tmp

    mask_fisico_max = df_clean["t_max"].notna() & (~df_clean["t_max"].between(5.0, 46.0))
    mask_fisico_min = df_clean["t_min"].notna() & (~df_clean["t_min"].between(-5.0, 35.0))
    mask_amp = (
        df_clean["t_max"].notna()
        & df_clean["t_min"].notna()
        & ((df_clean["t_max"] - df_clean["t_min"]) > 28.0)
    )

    outliers_corrigidos += int((mask_fisico_max | mask_fisico_min | mask_amp).sum())
    df_clean.loc[mask_fisico_max | mask_amp, "t_max"] = np.nan
    df_clean.loc[mask_fisico_min | mask_amp, "t_min"] = np.nan

    meses = pd.to_datetime(df_clean["data"]).dt.month
    for col in ["t_max", "t_min"]:
        s = df_clean[col].copy()
        mask_out_col = pd.Series(False, index=df_clean.index)

        for m in range(1, 13):
            idx_m = meses == m
            vals = s[idx_m].dropna()
            if len(vals) >= 30:
                q1, q3 = np.percentile(vals, [25, 75])
                iqr = max(2.5, q3 - q1)
                lim_inf = q1 - 4.0 * iqr
                lim_sup = q3 + 4.0 * iqr
                mask_out_col |= idx_m & s.notna() & ((s < lim_inf) | (s > lim_sup))

        med_mov7 = s.rolling(7, center=True, min_periods=4).median()
        mask_salto = s.notna() & med_mov7.notna() & ((s - med_mov7).abs() > 16.0)
        mask_out_col |= mask_salto

        if mask_out_col.any():
            outliers_corrigidos += int(mask_out_col.sum())
            df_clean.loc[mask_out_col, col] = np.nan

    for col in ["t_max", "t_min"]:
        df_clean[col] = (
            df_clean[col]
            .interpolate(method="linear", limit=5, limit_direction="both")
            .bfill()
            .ffill()
            .round(1)
        )

    mask_pos = df_clean["t_min"] > df_clean["t_max"]
    if mask_pos.any():
        media_par = ((df_clean.loc[mask_pos, "t_min"] + df_clean.loc[mask_pos, "t_max"]) / 2.0).round(1)
        df_clean.loc[mask_pos, "t_min"] = media_par - 1.0
        df_clean.loc[mask_pos, "t_max"] = media_par + 1.0

    t_med_calc = ((df_clean["t_max"] + df_clean["t_min"]) / 2.0).round(2)
    mask_tmed_inv = (
        df_clean["t_med"].isna()
        | (df_clean["t_med"] < df_clean["t_min"])
        | (df_clean["t_med"] > df_clean["t_max"])
    )
    df_clean.loc[mask_tmed_inv, "t_med"] = t_med_calc.loc[mask_tmed_inv]
    df_clean["t_med"] = df_clean["t_med"].round(2)

    return df_clean, outliers_corrigidos


# ==============================================================================
# COLETOR CIIAGRO (http://www.ciiagro.org.br/atemporal) + COMPLEMENTO OPEN-METEO
# ==============================================================================
def _extrair_catalogo_estacoes_html(html: str) -> Tuple[Dict[str, str], Dict[str, dict]]:
    soup = BeautifulSoup(html, "html.parser")
    mapa_cidades: Dict[str, str] = {}

    for sel in soup.find_all("select"):
        for opt in sel.find_all("option"):
            val = (opt.get("value") or "").strip()
            txt = opt.get_text(" ", strip=True)
            if val.isdigit() and txt:
                mapa_cidades[_normalizar_texto(txt)] = val
                nome_base = re.split(r"[-/(]", txt)[0].strip()
                if nome_base:
                    mapa_cidades.setdefault(_normalizar_texto(nome_base), val)

    periodos_estacoes: Dict[str, dict] = {}
    match_p = re.search(r"var\s+p\s*=\s*(\{.*?\});", html, flags=re.DOTALL)
    if match_p:
        try:
            raw_json = match_p.group(1).replace(r"\/", "/")
            periodos_estacoes = json.loads(raw_json)
        except Exception:
            periodos_estacoes = {}

    return mapa_cidades, periodos_estacoes


def consultar_catalogo_ciiagro() -> Tuple[Dict[str, str], Dict[str, dict]]:
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Referer": CIIAGRO_FORM_URL,
    })
    resp = session.get(CIIAGRO_FORM_URL, timeout=30)
    resp.raise_for_status()
    return _extrair_catalogo_estacoes_html(resp.text)


def resolver_estacao_ciiagro(
    cidade: str,
    estacao_id_manual: str = "",
    mapa_cidades: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    if estacao_id_manual and estacao_id_manual.strip().isdigit():
        return estacao_id_manual.strip()

    salvo = obter_codigo_ciiagro_salvo(cidade)
    if salvo and salvo.isdigit():
        return salvo

    cid_norm = _normalizar_texto(cidade)
    if mapa_cidades:
        if cid_norm in mapa_cidades:
            return mapa_cidades[cid_norm]
        for nome_opt, est_id in mapa_cidades.items():
            if cid_norm and (cid_norm in nome_opt or nome_opt in cid_norm):
                return est_id

    if cid_norm in ESTACOES_CIIAGRO_CONHECIDAS:
        return ESTACOES_CIIAGRO_CONHECIDAS[cid_norm]

    return None


def gerar_janelas_ano_a_ano(data_inicio: date, data_fim: date):
    atual = data_inicio
    while atual <= data_fim:
        fim_ano = date(atual.year, 12, 31)
        fim_janela = min(fim_ano, data_fim)
        yield atual, fim_janela
        atual = date(atual.year + 1, 1, 1)


def _extrair_tabela_meteorologica_ciiagro(html: str) -> pd.DataFrame:
    soup = BeautifulSoup(html, "html.parser")
    tabela = soup.select_one("section table.table") or soup.find("table", class_="table")
    if not tabela:
        return pd.DataFrame(columns=["data", "t_max", "t_min", "t_med", "umidade", "precipitacao"])

    cabecalhos = [th.get_text(strip=True) for th in tabela.select("thead th")]
    linhas = []
    for tr in tabela.select("tbody tr"):
        celulas = [td.get_text(strip=True) for td in tr.find_all("td")]
        if len(celulas) >= 4:
            linhas.append(celulas[:len(cabecalhos)] if len(cabecalhos) >= 4 else celulas[:4])

    if not linhas:
        return pd.DataFrame(columns=["data", "t_max", "t_min", "t_med", "umidade", "precipitacao"])

    cols_default = ["Data", "Temperatura Máxima (°C)", "Temperatura Mínima (°C)", "Precipitação (mm)"]
    df = pd.DataFrame(
        linhas,
        columns=cabecalhos if len(cabecalhos) == len(linhas[0]) else cols_default[:len(linhas[0])],
    )

    mapa = {}
    for c in df.columns:
        cl = _normalizar_texto(str(c))
        if "data" in cl:
            mapa[c] = "data"
        elif "max" in cl:
            mapa[c] = "t_max"
        elif "min" in cl:
            mapa[c] = "t_min"
        elif "med" in cl:
            mapa[c] = "t_med"
        elif "umid" in cl:
            mapa[c] = "umidade"
        elif "precip" in cl or "chuva" in cl:
            mapa[c] = "precipitacao"

    df = df.rename(columns=mapa)
    if "data" not in df.columns:
        df = df.rename(columns={df.columns[0]: "data"})
    if "t_max" not in df.columns and len(df.columns) > 1:
        df = df.rename(columns={df.columns[1]: "t_max"})
    if "t_min" not in df.columns and len(df.columns) > 2:
        df = df.rename(columns={df.columns[2]: "t_min"})
    if "precipitacao" not in df.columns and len(df.columns) > 3:
        df = df.rename(columns={df.columns[3]: "precipitacao"})

    data_str = df["data"].astype(str).str.strip().str.split().str[0]
    is_iso = data_str.str.match(r"^\d{4}-\d{2}-\d{2}$")
    datas_parse = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    if is_iso.any():
        datas_parse.loc[is_iso] = pd.to_datetime(data_str.loc[is_iso], format="%Y-%m-%d", errors="coerce")
    if (~is_iso).any():
        datas_parse.loc[~is_iso] = pd.to_datetime(data_str.loc[~is_iso], dayfirst=True, errors="coerce")
    df["data"] = datas_parse
    df = df.dropna(subset=["data"])

    for col in ["t_max", "t_min", "t_med", "umidade", "precipitacao"]:
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", ".", regex=False).str.strip(),
                errors="coerce",
            )

    df.loc[df["precipitacao"] < 0, "precipitacao"] = 0.0
    df["precipitacao"] = df["precipitacao"].fillna(0.0).round(1)

    return df[["data", "t_max", "t_min", "t_med", "umidade", "precipitacao"]].copy()


def coletar_dados_ciiagro_exclusivo(
    estacao_id: str,
    data_ini: date,
    data_fim: date,
    periodos_estacoes: Optional[Dict[str, dict]] = None,
    datas_existentes: Optional[set[date]] = None,
    pausa_seg: float = 0.6,
) -> pd.DataFrame:
    data_ini_efetiva = data_ini
    data_fim_efetiva = data_fim

    if periodos_estacoes and str(estacao_id) in periodos_estacoes:
        info_est = periodos_estacoes[str(estacao_id)]
        try:
            ini_site = datetime.strptime(info_est["ini"], "%d/%m/%Y").date()
            fim_site = datetime.strptime(info_est["fim"], "%d/%m/%Y").date()
            data_ini_efetiva = max(data_ini_efetiva, ini_site)
            data_fim_efetiva = min(data_fim_efetiva, fim_site)
        except Exception:
            pass

    if data_ini_efetiva > data_fim_efetiva:
        return pd.DataFrame()

    existentes = datas_existentes or set()

    janelas_faltantes = []
    for ini_j, fim_j in gerar_janelas_ano_a_ano(data_ini_efetiva, data_fim_efetiva):
        total_dias_janela = (fim_j - ini_j).days + 1
        dias_no_banco = sum(1 for d in existentes if ini_j <= d <= fim_j)
        if dias_no_banco < total_dias_janela:
            faltantes_na_janela = [
                ini_j + timedelta(days=offset)
                for offset in range(total_dias_janela)
                if (ini_j + timedelta(days=offset)) not in existentes
            ]
            if faltantes_na_janela:
                janelas_faltantes.append((min(faltantes_na_janela), max(faltantes_na_janela)))

    if not janelas_faltantes:
        return pd.DataFrame()

    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Referer": CIIAGRO_FORM_URL,
    })
    session.get(CIIAGRO_FORM_URL, timeout=30)

    frames = []
    for ini_j, fim_j in janelas_faltantes:
        payload = {
            "estacao_id": str(estacao_id),
            "inicio": ini_j.strftime("%d/%m/%Y"),
            "fim": fim_j.strftime("%d/%m/%Y"),
        }
        resp = session.post(CIIAGRO_ACTION_URL, data=payload, timeout=30)
        resp.raise_for_status()

        df_ano = _extrair_tabela_meteorologica_ciiagro(resp.text)
        if not df_ano.empty and existentes:
            df_ano = df_ano[~df_ano["data"].dt.date.isin(existentes)].copy()
        if not df_ano.empty:
            frames.append(df_ano)
        time.sleep(pausa_seg)

    if not frames:
        return pd.DataFrame()

    df_final = pd.concat(frames, ignore_index=True)
    df_final = df_final.drop_duplicates(subset=["data"]).sort_values("data").reset_index(drop=True)
    df_final["origem_provedor"] = "CIIAGRO"
    df_final["fonte"] = f"CIIAGRO Atemporal (Estação ID {estacao_id})"
    return df_final


def _complementar_faltantes_open_meteo_ate_hoje(
    cidade: str,
    estado: str,
    estacao_id: str,
    datas_atuais_db: set[date],
    data_inicio_ref: date = DATA_INICIO_PADRAO,
) -> Tuple[int, Optional[date], Optional[str]]:
    """
    Identifica datas faltantes entre `data_inicio_ref` e `date.today()` (especialmente
    quando a estação CIIAGRO não possui dados até hoje) e busca esses dias na
    Open-Meteo usando latitude e longitude do SQLite.
    """
    hoje = date.today()
    if data_inicio_ref > hoje:
        return 0, None, None

    faltantes_ate_hoje = [
        data_inicio_ref + timedelta(days=i)
        for i in range((hoje - data_inicio_ref).days + 1)
        if (data_inicio_ref + timedelta(days=i)) not in datas_atuais_db
    ]
    if not faltantes_ate_hoje:
        return 0, None, None

    coords_sq = obter_coordenadas_complemento_sqlite(
        cidade=cidade,
        estacao_id=estacao_id,
        estado=estado,
    )
    if not coords_sq:
        return 0, None, None

    lat, lon, origem_coord = coords_sq
    d_ini_om = min(faltantes_ate_hoje)
    d_fim_om = max(faltantes_ate_hoje)

    df_om = coletar_complemento_open_meteo(
        lat=lat,
        lon=lon,
        data_ini=d_ini_om,
        data_fim=d_fim_om,
        origem_coord=origem_coord,
    )
    if df_om.empty:
        return 0, None, origem_coord

    df_om = df_om[
        df_om["data"].dt.date.isin(set(faltantes_ate_hoje))
        & (df_om["data"].dt.date <= hoje)
    ].copy()
    if df_om.empty:
        return 0, None, origem_coord

    df_om_tratado, _ = tratar_outliers_temperatura(df_om)
    salvar_dados_db(
        cidade=cidade,
        df=df_om_tratado,
        fonte=f"Open-Meteo ({lat:.4f}, {lon:.4f} — {origem_coord})",
        codigo_ciiagro=estacao_id,
    )
    return len(df_om_tratado), df_om_tratado["data"].max().date(), origem_coord


def sincronizar_dados_cidade(
    cidade: str,
    estado: str = "São Paulo",
    estacao_id_manual: str = "",
    forcar_completo: bool = False,
) -> str:
    """
    Sincroniza dados das estações da CIIAGRO desde 01/01/2016 até a data mais
    recente disponível e, caso a estação não tenha dados até hoje, busca os dias
    faltantes na Open-Meteo utilizando latitude e longitude do SQLite.
    """
    hoje = date.today()

    if forcar_completo:
        limpar_todos_registros_cidade(cidade)
        datas_existentes: set[date] = set()
    else:
        datas_existentes = obter_datas_existentes_db(cidade)

    mapa_cidades: Dict[str, str] = {}
    periodos_estacoes: Dict[str, dict] = {}
    catalogo_ok = False

    try:
        mapa_cidades, periodos_estacoes = consultar_catalogo_ciiagro()
        catalogo_ok = True
    except Exception as e_cat:
        if not (
            estacao_id_manual
            or obter_codigo_ciiagro_salvo(cidade)
            or _normalizar_texto(cidade) in ESTACOES_CIIAGRO_CONHECIDAS
        ):
            raise ConnectionError(f"Não foi possível conectar ao portal CIIAGRO ({CIIAGRO_FORM_URL}): {e_cat}")

    estacao_id = resolver_estacao_ciiagro(
        cidade=cidade,
        estacao_id_manual=estacao_id_manual,
        mapa_cidades=mapa_cidades,
    )
    if not estacao_id:
        raise ValueError(
            f"Estação da CIIAGRO não localizada para '{cidade}'. "
            "Informe o ID da estação CIIAGRO na barra lateral (ex.: 226 para Batatais)."
        )

    salvar_codigo_ciiagro_config(cidade, estacao_id)

    data_ini_alvo = DATA_INICIO_PADRAO
    data_fim_ciiagro = hoje
    if periodos_estacoes and str(estacao_id) in periodos_estacoes:
        info_est = periodos_estacoes[str(estacao_id)]
        try:
            ini_site = datetime.strptime(info_est["ini"], "%d/%m/%Y").date()
            fim_site = datetime.strptime(info_est["fim"], "%d/%m/%Y").date()
            data_ini_alvo = max(data_ini_alvo, ini_site)
            data_fim_ciiagro = min(hoje, fim_site)
        except Exception:
            pass

    novos_ciiagro = 0
    qtd_outliers = 0
    ultima_ciiagro: Optional[date] = None

    if catalogo_ok and data_ini_alvo <= data_fim_ciiagro:
        dias_faltantes_ciiagro = [
            data_ini_alvo + timedelta(days=i)
            for i in range((data_fim_ciiagro - data_ini_alvo).days + 1)
            if (data_ini_alvo + timedelta(days=i)) not in datas_existentes
        ]
        if dias_faltantes_ciiagro:
            df_ciiagro = coletar_dados_ciiagro_exclusivo(
                estacao_id=estacao_id,
                data_ini=min(dias_faltantes_ciiagro),
                data_fim=max(dias_faltantes_ciiagro),
                periodos_estacoes=periodos_estacoes,
                datas_existentes=datas_existentes,
            )
            if not df_ciiagro.empty:
                df_ciiagro = df_ciiagro[df_ciiagro["data"].dt.date <= hoje].copy()
                if datas_existentes:
                    df_ciiagro = df_ciiagro[~df_ciiagro["data"].dt.date.isin(datas_existentes)].copy()

                if not df_ciiagro.empty:
                    df_tratado, qtd_outliers = tratar_outliers_temperatura(df_ciiagro)

                    d_ini_u = df_tratado["data"].min().date()
                    d_fim_u = df_tratado["data"].max().date()
                    df_umid_api = buscar_umidade_api_open_meteo(
                        cidade, estado, d_ini_u, d_fim_u, estacao_id=estacao_id
                    )
                    if not df_umid_api.empty:
                        df_tratado["data_key"] = df_tratado["data"].dt.strftime("%Y-%m-%d")
                        df_umid_api["data_key"] = df_umid_api["data"].dt.strftime("%Y-%m-%d")
                        mapa_u = dict(zip(df_umid_api["data_key"], df_umid_api["umidade"]))
                        df_tratado["umidade"] = df_tratado["data_key"].map(mapa_u)
                        df_tratado = df_tratado.drop(columns=["data_key"])

                    salvar_dados_db(
                        cidade=cidade,
                        df=df_tratado,
                        fonte=f"CIIAGRO Atemporal (Estação ID {estacao_id})",
                        codigo_ciiagro=estacao_id,
                    )
                    novos_ciiagro = len(df_tratado)
                    ultima_ciiagro = df_tratado["data"].max().date()
                    datas_existentes.update(df_tratado["data"].dt.date.tolist())

    # Complementa com Open-Meteo os dias faltantes até hoje (quando a estação CIIAGRO não alcança hoje)
    novos_om, ultima_om, origem_coord_om = _complementar_faltantes_open_meteo_ate_hoje(
        cidade=cidade,
        estado=estado,
        estacao_id=estacao_id,
        datas_atuais_db=datas_existentes,
        data_inicio_ref=DATA_INICIO_PADRAO,
    )

    sincronizar_umidade_api_banco_db(cidade, estado, estacao_id=estacao_id)

    partes_msg = []
    if novos_ciiagro > 0:
        msg_out = f" (outliers corrigidos: {qtd_outliers})" if qtd_outliers > 0 else ""
        partes_msg.append(
            f"CIIAGRO (ID {estacao_id}): +{novos_ciiagro} dia(s) até {ultima_ciiagro.strftime('%d/%m/%Y')}{msg_out}"
        )
    if novos_om > 0:
        partes_msg.append(
            f"Open-Meteo: +{novos_om} dia(s) faltantes até {ultima_om.strftime('%d/%m/%Y')} via {origem_coord_om}"
        )

    if not partes_msg:
        ultima_db = max(datas_existentes) if datas_existentes else hoje
        return (
            f"Base de {cidade.upper()} (Estação CIIAGRO ID {estacao_id}) já está sincronizada "
            f"no SQLite até {ultima_db.strftime('%d/%m/%Y')}."
        )

    return " | ".join(partes_msg) + "."


# ==============================================================================
# FUNÇÕES AUXILIARES DE MÉDIA ANUAL COMPLETA E ÍNDICES BIOCLIMÁTICOS
# ==============================================================================
def calcular_chuva_media_anual_completa(df_base: pd.DataFrame, min_dias_ano: int = 350) -> Tuple[float, int]:
    if df_base.empty:
        return 0.0, 0

    df_tmp = df_base.copy()
    if "ano" not in df_tmp.columns:
        df_tmp["ano"] = pd.to_datetime(df_tmp["data"]).dt.year

    resumo_anos = df_tmp.groupby("ano", as_index=False).agg(
        dias=("data", "count"),
        chuva_total=("precipitacao", "sum"),
    )
    anos_completos = resumo_anos[resumo_anos["dias"] >= min_dias_ano]

    if not anos_completos.empty:
        return float(anos_completos["chuva_total"].mean()), int(len(anos_completos))

    total_dias = max(1, len(df_tmp))
    media_anualizada = float(df_tmp["precipitacao"].sum()) / (total_dias / 365.25)
    return media_anualizada, 0


def calcular_indices_bioclimaticos(
    t_med_14d: np.ndarray,
    umidade_14d: np.ndarray,
    chuva_14d: np.ndarray,
    t_max: np.ndarray,
    umidade: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    fator_temp = np.clip(1.0 - np.abs(t_med_14d - 26.0) / 10.0, 0.0, 1.0)
    fator_umid = np.clip((umidade_14d - 50.0) / 40.0, 0.0, 1.0)
    fator_chuva = np.clip(chuva_14d / 80.0, 0.0, 1.0)
    indice_bio = (0.4 * fator_temp + 0.35 * fator_umid + 0.25 * fator_chuva) * 100.0

    indice_estresse_seco = (
        np.clip((t_max - 25.0) / 15.0, 0.0, 1.0)
        * np.clip((80.0 - umidade) / 50.0, 0.0, 1.0)
        * 100.0
    )

    return np.round(indice_bio, 1), np.round(indice_estresse_seco, 1)


def renderizar_explicacao_e_legenda_indices():
    with st.expander("📖 Guia Didático & Legenda dos Índices (Favorabilidade Bioclimática e Estresse Térmico-Hídrico Seco)", expanded=True):
        c_exp1, c_exp2 = st.columns(2)

        with c_exp1:
            st.markdown("### 🌿 O que é o Índice de Favorabilidade Bioclimática (0–100)?")
            st.markdown("""É um indicador composto que mede o quanto as condições recentes do ambiente (**janela móvel de 14 dias**) estão propícias para o desenvolvimento biológico de **vetores (como mosquitos), pragas agrícolas e fungos**.

**Como é calculado:**
- **Temperatura média (14 dias — peso 40%):** atinge o máximo próximo de **26 °C** (faixa térmica ótima para reprodução e metabolismo acelerado) e reduz-se abaixo de 16 °C ou acima de 36 °C.
- **Umidade relativa média (14 dias — peso 35%):** começa a pontuar acima de **50%** e atinge o máximo a partir de **90%**.
- **Chuva acumulada (14 dias — peso 25%):** cresce proporcionalmente até **80 mm** acumulados nas últimas duas semanas (disponibilidade de água/criadouros).""")

            legenda_bio = pd.DataFrame([
                {"Faixa (0–100)": "0 a 24", "Classificação": "🔵 Muito Baixa", "Significado Prático": "Ambiente frio e/ou seco; baixa atividade biológica de vetores e fungos."},
                {"Faixa (0–100)": "25 a 49", "Classificação": "🟢 Baixa / Controlada", "Significado Prático": "Condições subótimas; desenvolvimento lento e risco reduzido."},
                {"Faixa (0–100)": "50 a 69", "Classificação": "🟡 Moderada (Atenção)", "Significado Prático": "Transição favorável; recomenda-se monitoramento preventivo."},
                {"Faixa (0–100)": "70 a 84", "Classificação": "🟠 Alta (Alerta)", "Significado Prático": "Calor, umidade e chuva combinados aceleram ciclos biológicos e proliferação."},
                {"Faixa (0–100)": "85 a 100", "Classificação": "🔴 Muito Alta (Crítica)", "Significado Prático": "Condição ótima simultânea de temperatura (~26 °C), alta umidade e chuva recente."},
            ])
            st.dataframe(legenda_bio, hide_index=True, use_container_width=True)

        with c_exp2:
            st.markdown("### 🔥 O que é o Índice de Estresse Térmico e Hídrico Seco (0–100)?")
            st.markdown("""É um indicador diário de **severidade atmosférica seca**, que identifica dias em que o **calor intenso** ocorre simultaneamente com **ar muito seco**, elevando rapidamente a evapotranspiração e a perda de água.

**Como é calculado:**
- **Componente térmico:** ativa-se quando a temperatura máxima ultrapassa **25 °C** e atinge o teto em **40 °C**.
- **Componente de secura:** ativa-se quando a umidade relativa cai abaixo de **80%** e atinge o teto em **30%**.
- **Efeito multiplicativo:** o índice só sobe de forma expressiva quando **ambos** ocorrem juntos (dias quentes *e* secos ao mesmo tempo).""")

            legenda_estresse = pd.DataFrame([
                {"Faixa (0–100)": "0 a 9", "Classificação": "🟢 Confortável / Sem Estresse", "Significado Prático": "Temperatura amena (<25 °C) ou umidade elevada (>80%); baixa demanda evaporativa."},
                {"Faixa (0–100)": "10 a 29", "Classificação": "🟡 Estresse Leve", "Significado Prático": "Tarde moderadamente quente com queda leve de umidade; atenção básica à irrigação."},
                {"Faixa (0–100)": "30 a 54", "Classificação": "🟠 Estresse Moderado", "Significado Prático": "Calor significativo com ar seco; maior perda de água do solo e desconforto térmico."},
                {"Faixa (0–100)": "55 a 79", "Classificação": "🔴 Estresse Alto", "Significado Prático": "Calor forte (>33 °C) associado a baixa umidade (<45%); risco elevado para lavouras e saúde."},
                {"Faixa (0–100)": "80 a 100", "Classificação": "🟣 Estresse Extremo", "Significado Prático": "Ondas de calor intenso com ar muito seco; alto risco de déficit hídrico severo e queimadas."},
            ])
            st.dataframe(legenda_estresse, hide_index=True, use_container_width=True)


# ==============================================================================
# ENGENHARIA DE FEATURES CLIMÁTICAS
# ==============================================================================
def enriquecer_features_climaticas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("data").copy()
    df["ano"] = df["data"].dt.year
    df["mes"] = df["data"].dt.month
    df["dia_ano"] = df["data"].dt.dayofyear
    df["ano_mes"] = df["data"].dt.to_period("M").astype(str)

    if df["t_med"].isna().any():
        df["t_med"] = df["t_med"].fillna(((df["t_max"] + df["t_min"]) / 2.0).round(2))
    df["umidade"] = pd.to_numeric(df["umidade"], errors="coerce")

    df["amplitude_termica"] = df["t_max"] - df["t_min"]
    df["graus_dia_base10"] = np.maximum(0, df["t_med"] - 10.0)

    clim_doy = (
        df.groupby("dia_ano")[["t_min", "t_med", "t_max", "umidade", "precipitacao"]]
        .transform("mean")
    )
    df["anomalia_t_med"] = df["t_med"] - clim_doy["t_med"]
    df["anomalia_t_max"] = df["t_max"] - clim_doy["t_max"]
    df["anomalia_t_min"] = df["t_min"] - clim_doy["t_min"]
    df["anomalia_umidade"] = df["umidade"] - clim_doy["umidade"]

    p90_tmax = df["t_max"].quantile(0.90)
    p10_tmin = df["t_min"].quantile(0.10)
    p95_chuva = (
        df[df["precipitacao"] > 1.0]["precipitacao"].quantile(0.95)
        if (df["precipitacao"] > 1.0).any()
        else 30.0
    )

    df["dia_quente_extremo"] = df["t_max"] >= p90_tmax
    df["dia_frio_extremo"] = df["t_min"] <= p10_tmin
    df["chuva_intensa"] = df["precipitacao"] >= p95_chuva
    df["dia_seco"] = df["precipitacao"].fillna(0) < 1.0

    grupos_chuva = (~df["dia_seco"]).cumsum()
    df["dias_secos_consecutivos"] = df["dia_seco"].groupby(grupos_chuva).cumsum()

    for lag in [7, 14, 21, 30]:
        df[f"t_med_ma{lag}"] = df["t_med"].rolling(lag, min_periods=1).mean()
        df[f"umidade_ma{lag}"] = df["umidade"].rolling(lag, min_periods=1).mean()
        df[f"chuva_acum_{lag}d"] = df["precipitacao"].rolling(lag, min_periods=1).sum()

    indice_bio, indice_estresse_seco = calcular_indices_bioclimaticos(
        t_med_14d=df["t_med_ma14"].values,
        umidade_14d=df["umidade_ma14"].values,
        chuva_14d=df["chuva_acum_14d"].values,
        t_max=df["t_max"].values,
        umidade=df["umidade"].values,
    )
    df["indice_favorabilidade_bio"] = indice_bio
    df["indice_estresse_seco"] = indice_estresse_seco

    return df


def classificar_regimes_climaticos(df: pd.DataFrame) -> pd.DataFrame:
    mensal = (
        df.groupby("ano_mes", as_index=False)
        .agg(
            t_min=("t_min", "mean"),
            t_med=("t_med", "mean"),
            t_max=("t_max", "mean"),
            umidade=("umidade", "mean"),
            precipitacao=("precipitacao", "sum"),
        )
        .dropna()
    )
    if len(mensal) < 8:
        mensal["regime"] = "Dados insuficientes"
        return mensal

    features = ["t_med", "umidade", "precipitacao"]
    X = StandardScaler().fit_transform(mensal[features])
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    mensal["cluster"] = km.fit_predict(X)

    resumo = mensal.groupby("cluster")[features].mean()
    med_t = resumo["t_med"].median()
    med_u = resumo["umidade"].median()

    nomes = {}
    for cid, row in resumo.iterrows():
        temp_lbl = "Quente" if row["t_med"] >= med_t else "Ameno/Frio"
        umid_lbl = "Úmido/Chuvoso" if row["umidade"] >= med_u else "Seco"
        nomes[cid] = f"{temp_lbl} e {umid_lbl}"

    mensal["regime"] = mensal["cluster"].map(nomes)
    return mensal


# ==============================================================================
# MODELAGEM DE PREVISÃO COM LIGHTGBM
# ==============================================================================
def gerar_previsao_lightgbm(
    df: pd.DataFrame,
    anos_horizonte: int = 3,
    fator_chuva: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_treino = (
        df.dropna(subset=["t_min", "t_med", "t_max", "umidade", "precipitacao"])
        .sort_values("data")
        .copy()
    )
    data_base = df_treino["data"].min()
    t_max_hist = int((df_treino["data"].max() - data_base).days)

    def criar_features(datas: pd.Series, t_ref_max: int) -> pd.DataFrame:
        t_dias = (datas - data_base).dt.days.values
        t_clip = np.minimum(t_dias, t_ref_max)
        doy = datas.dt.dayofyear.values
        ang1 = 2 * np.pi * doy / 365.25
        ang2 = 4 * np.pi * doy / 365.25
        return pd.DataFrame({
            "t_clip": t_clip,
            "doy": doy,
            "mes": datas.dt.month.values,
            "sin1": np.sin(ang1),
            "cos1": np.cos(ang1),
            "sin2": np.sin(ang2),
            "cos2": np.cos(ang2),
        })

    X_hist = criar_features(df_treino["data"], t_max_hist)
    ultima_data = df_treino["data"].max()
    dias_futuros = int(round(anos_horizonte * 365.25))
    datas_fut = pd.date_range(
        start=ultima_data + timedelta(days=1),
        periods=dias_futuros,
        freq="D",
    )
    X_fut = criar_features(pd.Series(datas_fut), t_max_hist)
    t_fut_dias = (pd.Series(datas_fut) - data_base).dt.days.values

    prev_diaria = pd.DataFrame({"data": datas_fut})
    rng = np.random.default_rng(42)
    x_norm = (df_treino["data"] - data_base).dt.days.values.astype(float)

    for col in ["t_min", "t_med", "t_max", "umidade"]:
        y = df_treino[col].values
        coef_linear = np.polyfit(x_norm, y, 1)
        tendencia_hist = coef_linear[0] * 0.5 * x_norm
        tendencia_fut = coef_linear[0] * 0.5 * t_fut_dias.astype(float)
        y_sem_tend = y - tendencia_hist

        modelo_lgb = LGBMRegressor(
            n_estimators=200,
            learning_rate=0.04,
            num_leaves=23,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.9,
            random_state=42,
            verbose=-1,
        )
        modelo_lgb.fit(X_hist, y_sem_tend)

        pred_hist = modelo_lgb.predict(X_hist) + tendencia_hist
        residuos = y - pred_hist
        q10, q90 = np.percentile(residuos, [10, 90])
        pred_fut = modelo_lgb.predict(X_fut) + tendencia_fut

        if col == "umidade":
            pred_fut = np.clip(pred_fut, 15.0, 100.0)
            prev_diaria[col] = np.round(pred_fut, 1)
            prev_diaria[f"{col}_p10"] = np.round(np.clip(pred_fut + q10, 10.0, 100.0), 1)
            prev_diaria[f"{col}_p90"] = np.round(np.clip(pred_fut + q90, 10.0, 100.0), 1)
        else:
            prev_diaria[col] = np.round(pred_fut, 2)
            prev_diaria[f"{col}_p10"] = np.round(pred_fut + q10, 2)
            prev_diaria[f"{col}_p90"] = np.round(pred_fut + q90, 2)

    prev_diaria["t_min"] = np.minimum(prev_diaria["t_min"], prev_diaria["t_med"] - 0.5)
    prev_diaria["t_max"] = np.maximum(prev_diaria["t_max"], prev_diaria["t_med"] + 0.5)

    chuva_hist = df_treino["precipitacao"].fillna(0.0).values
    lgb_chuva = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=25,
        subsample=0.8,
        subsample_freq=1,
        random_state=42,
        verbose=-1,
    )
    lgb_chuva.fit(X_hist, chuva_hist)
    intensidade_base = np.maximum(0.0, lgb_chuva.predict(X_fut))

    media_anual_hist, _ = calcular_chuva_media_anual_completa(df_treino)

    prev_diaria["ano"] = prev_diaria["data"].dt.year
    prev_diaria["ano_mes"] = prev_diaria["data"].dt.to_period("M").astype(str)

    chuva_diaria_calibrada = np.zeros(len(prev_diaria))
    for _, idx in prev_diaria.groupby("ano").groups.items():
        idx_arr = np.asarray(list(idx))
        fracao_ano = len(idx_arr) / 365.25
        meta_bloco = media_anual_hist * fator_chuva * fracao_ano * rng.uniform(0.93, 1.07)

        pesos = intensidade_base[idx_arr] + 0.05
        prob_dia = np.clip(pesos / np.max(pesos) * 0.45, 0.03, 0.65)
        chove_hoje = rng.random(len(idx_arr)) < prob_dia
        if not np.any(chove_hoje):
            chove_hoje[np.argmax(pesos)] = True

        pesos_ativos = np.where(chove_hoje, pesos * rng.uniform(0.6, 1.5, len(idx_arr)), 0.0)
        soma_pesos = np.sum(pesos_ativos)
        if soma_pesos > 0:
            chuva_diaria_calibrada[idx_arr] = np.round((pesos_ativos / soma_pesos) * meta_bloco, 1)

    prev_diaria["precipitacao"] = chuva_diaria_calibrada
    prev_diaria["precipitacao_p10"] = np.round(prev_diaria["precipitacao"] * 0.75, 1)
    prev_diaria["precipitacao_p90"] = np.round(prev_diaria["precipitacao"] * 1.25, 1)

    cauda_hist = df_treino.tail(13)
    t_med_comb = np.concatenate([cauda_hist["t_med"].values, prev_diaria["t_med"].values])
    umid_comb = np.concatenate([cauda_hist["umidade"].values, prev_diaria["umidade"].values])
    chuva_comb = np.concatenate([cauda_hist["precipitacao"].fillna(0.0).values, prev_diaria["precipitacao"].values])

    t_med_14d_fut = pd.Series(t_med_comb).rolling(14, min_periods=1).mean().iloc[len(cauda_hist):].values
    umid_14d_fut = pd.Series(umid_comb).rolling(14, min_periods=1).mean().iloc[len(cauda_hist):].values
    chuva_14d_fut = pd.Series(chuva_comb).rolling(14, min_periods=1).sum().iloc[len(cauda_hist):].values

    bio_fut, estresse_fut = calcular_indices_bioclimaticos(
        t_med_14d=t_med_14d_fut,
        umidade_14d=umid_14d_fut,
        chuva_14d=chuva_14d_fut,
        t_max=prev_diaria["t_max"].values,
        umidade=prev_diaria["umidade"].values,
    )
    prev_diaria["indice_favorabilidade_bio"] = bio_fut
    prev_diaria["indice_estresse_seco"] = estresse_fut

    t_med_14d_p10 = (
        pd.Series(np.concatenate([cauda_hist["t_med"].values, prev_diaria["t_med_p10"].values]))
        .rolling(14, min_periods=1).mean().iloc[len(cauda_hist):].values
    )
    t_med_14d_p90 = (
        pd.Series(np.concatenate([cauda_hist["t_med"].values, prev_diaria["t_med_p90"].values]))
        .rolling(14, min_periods=1).mean().iloc[len(cauda_hist):].values
    )
    umid_14d_p10 = (
        pd.Series(np.concatenate([cauda_hist["umidade"].values, prev_diaria["umidade_p10"].values]))
        .rolling(14, min_periods=1).mean().iloc[len(cauda_hist):].values
    )
    umid_14d_p90 = (
        pd.Series(np.concatenate([cauda_hist["umidade"].values, prev_diaria["umidade_p90"].values]))
        .rolling(14, min_periods=1).mean().iloc[len(cauda_hist):].values
    )
    chuva_14d_p10 = (
        pd.Series(np.concatenate([cauda_hist["precipitacao"].fillna(0.0).values, prev_diaria["precipitacao_p10"].values]))
        .rolling(14, min_periods=1).sum().iloc[len(cauda_hist):].values
    )
    chuva_14d_p90 = (
        pd.Series(np.concatenate([cauda_hist["precipitacao"].fillna(0.0).values, prev_diaria["precipitacao_p90"].values]))
        .rolling(14, min_periods=1).sum().iloc[len(cauda_hist):].values
    )

    bio_c1, estresse_c1 = calcular_indices_bioclimaticos(
        t_med_14d_p10, umid_14d_p10, chuva_14d_p10,
        prev_diaria["t_max_p10"].values, prev_diaria["umidade_p10"].values,
    )
    bio_c2, estresse_c2 = calcular_indices_bioclimaticos(
        t_med_14d_p90, umid_14d_p90, chuva_14d_p90,
        prev_diaria["t_max_p90"].values, prev_diaria["umidade_p90"].values,
    )

    prev_diaria["indice_favorabilidade_bio_p10"] = np.minimum(bio_c1, bio_c2)
    prev_diaria["indice_favorabilidade_bio_p90"] = np.maximum(bio_c1, bio_c2)
    prev_diaria["indice_estresse_seco_p10"] = np.minimum(estresse_c1, estresse_c2)
    prev_diaria["indice_estresse_seco_p90"] = np.maximum(estresse_c1, estresse_c2)

    prev_mensal = prev_diaria.groupby(["ano", "ano_mes"], as_index=False).agg(
        t_min=("t_min", "mean"),
        t_med=("t_med", "mean"),
        t_max=("t_max", "mean"),
        t_med_p10=("t_med_p10", "mean"),
        t_med_p90=("t_med_p90", "mean"),
        umidade=("umidade", "mean"),
        precipitacao=("precipitacao", "sum"),
        indice_favorabilidade_bio=("indice_favorabilidade_bio", "mean"),
        indice_favorabilidade_bio_p10=("indice_favorabilidade_bio_p10", "mean"),
        indice_favorabilidade_bio_p90=("indice_favorabilidade_bio_p90", "mean"),
        indice_estresse_seco=("indice_estresse_seco", "mean"),
        indice_estresse_seco_p10=("indice_estresse_seco_p10", "mean"),
        indice_estresse_seco_p90=("indice_estresse_seco_p90", "mean"),
    )

    return prev_diaria, prev_mensal


# ==============================================================================
# GERADOR DE INSIGHTS AUTOMÁTICOS
# ==============================================================================
def gerar_insights_series(
    df_vis: pd.DataFrame,
    prev_diaria: Optional[pd.DataFrame] = None,
    prev_mensal: Optional[pd.DataFrame] = None,
) -> list[dict]:
    insights = []

    t_med_geral = df_vis["t_med"].mean()
    anom_30d = df_vis["anomalia_t_med"].tail(30).mean()
    amp_med = df_vis["amplitude_termica"].mean()

    anual_t = df_vis.groupby("ano")[["t_min", "t_med", "t_max"]].mean()
    if len(anual_t) >= 2:
        delta_tmin = anual_t["t_min"].iloc[-1] - anual_t["t_min"].iloc[0]
        delta_tmax = anual_t["t_max"].iloc[-1] - anual_t["t_max"].iloc[0]
        foco_aquec = (
            "mais acentuado nas temperaturas mínimas (noites/madrugadas)"
            if abs(delta_tmin) > abs(delta_tmax)
            else "mais acentuado nas temperaturas máximas (picos diurnos)"
        )
    else:
        delta_tmin = delta_tmax = 0.0
        foco_aquec = "ainda em avaliação por janela curta"

    insights.append({
        "categoria": "🌡️ Dinâmica Térmica & Anomalias",
        "titulo": f"Média térmica de {t_med_geral:.1f} °C com anomalia recente de {anom_30d:+.2f} °C",
        "detalhe": (
            f"A amplitude térmica média é de {amp_med:.1f} °C. Na comparação entre o primeiro e o último ano "
            f"da janela selecionada, a variação média das mínimas foi de {delta_tmin:+.1f} °C e das máximas de "
            f"{delta_tmax:+.1f} °C, indicando comportamento {foco_aquec}."
        ),
    })

    dias_quentes = int(df_vis["dia_quente_extremo"].sum())
    dias_frios = int(df_vis["dia_frio_extremo"].sum())
    pct_quentes = (dias_quentes / max(1, len(df_vis))) * 100
    idx_r_max = df_vis["t_max"].idxmax()
    idx_r_min = df_vis["t_min"].idxmin()
    dt_r_max = df_vis.loc[idx_r_max, "data"].strftime("%d/%m/%Y")
    dt_r_min = df_vis.loc[idx_r_min, "data"].strftime("%d/%m/%Y")
    insights.append({
        "categoria": "🔥 Extremos Térmicos",
        "titulo": f"{dias_quentes} dias de calor extremo (≥ p90; {pct_quentes:.1f}% do período) e {dias_frios} de frio (≤ p10)",
        "detalhe": (
            f"O recorde máximo atingiu {df_vis['t_max'].max():.1f} °C (registrado em {dt_r_max}) e o mínimo chegou a "
            f"{df_vis['t_min'].min():.1f} °C (registrado em {dt_r_min}). Monitorar a recorrência desses extremos ajuda "
            "a identificar ondas de calor prolongadas e quedas bruscas de temperatura."
        ),
    })

    chuva_media_ano, qtd_anos_comp = calcular_chuva_media_anual_completa(df_vis)
    resumo_anos_vis = df_vis.groupby("ano").agg(dias=("data", "count"), chuva=("precipitacao", "sum"))
    anos_comp_vis = resumo_anos_vis[resumo_anos_vis["dias"] >= 350]["chuva"]
    serie_ref_anos = anos_comp_vis if not anos_comp_vis.empty else resumo_anos_vis["chuva"]

    ano_mais_chuvoso = int(serie_ref_anos.idxmax())
    ano_mais_seco = int(serie_ref_anos.idxmin())
    idx_cdd_ins = df_vis["dias_secos_consecutivos"].idxmax()
    max_cdd = int(df_vis.loc[idx_cdd_ins, "dias_secos_consecutivos"])
    dt_fim_cdd_ins = df_vis.loc[idx_cdd_ins, "data"]
    if max_cdd > 0:
        dt_ini_cdd_ins = dt_fim_cdd_ins - timedelta(days=max_cdd - 1)
        per_cdd_ins = f"{dt_ini_cdd_ins.strftime('%d/%m/%Y')} a {dt_fim_cdd_ins.strftime('%d/%m/%Y')}"
    else:
        per_cdd_ins = "sem sequência seca"
    umid_med = df_vis["umidade"].mean()
    nota_anos = (
        f"considerando apenas os {qtd_anos_comp} anos completos (≥ 350 dias)"
        if qtd_anos_comp > 0
        else "estimativa anualizada da janela selecionada"
    )

    insights.append({
        "categoria": "🌧️ Regime Hídrico & Estiagem",
        "titulo": f"Média anual de {chuva_media_ano:.0f} mm ({nota_anos}), umidade média de {umid_med:.1f}% (API Open-Meteo) e pico de {max_cdd} dias secos ({per_cdd_ins})",
        "detalhe": (
            f"Entre os anos analisados, o mais chuvoso foi {ano_mais_chuvoso} ({serie_ref_anos.max():.0f} mm) e o mais seco foi "
            f"{ano_mais_seco} ({serie_ref_anos.min():.0f} mm). A maior sequência sem chuva efetiva (<1 mm) durou {max_cdd} dias "
            f"({per_cdd_ins}), elevando o risco de déficit hídrico e estresse em culturas."
        ),
    })

    mensal_m = df_vis.groupby("mes", as_index=False).agg(
        t_med=("t_med", "mean"),
        umidade=("umidade", "mean"),
        precipitacao=("precipitacao", "sum"),
    )
    mensal_m["chuva_media_mensal"] = mensal_m["precipitacao"] / max(1, df_vis["ano"].nunique())
    mes_chuvoso = int(mensal_m.loc[mensal_m["chuva_media_mensal"].idxmax(), "mes"])
    mes_seco = int(mensal_m.loc[mensal_m["chuva_media_mensal"].idxmin(), "mes"])
    pico_bio = df_vis["indice_favorabilidade_bio"].max()
    dias_alto_bio = int((df_vis["indice_favorabilidade_bio"] >= 70).sum())

    insights.append({
        "categoria": "🌿 Sazonalidade & Aplicações (Agro/Saúde)",
        "titulo": f"Pico de chuva no mês {mes_chuvoso:02d} e menor volume no mês {mes_seco:02d} | {dias_alto_bio} dias de alta favorabilidade bioclimática",
        "detalhe": (
            f"A combinação de calor moderado/alto, umidade e chuva acumulada em 14 dias atingiu pico de {pico_bio:.0f}/100 "
            "no índice bioclimático, sinalizando janelas de maior atenção para vetores, pragas e doenças fúngicas."
        ),
    })

    if prev_mensal is not None and not prev_mensal.empty and prev_diaria is not None:
        t_prev_med = prev_mensal["t_med"].mean()
        diff_prev_t = t_prev_med - t_med_geral
        chuva_prev_anual, _ = calcular_chuva_media_anual_completa(prev_diaria)
        bio_prev_med = prev_mensal["indice_favorabilidade_bio"].mean()
        estresse_prev_med = prev_mensal["indice_estresse_seco"].mean()
        insights.append({
            "categoria": "🔮 Projeção LightGBM",
            "titulo": (
                f"T. média proj. {t_prev_med:.1f} °C ({diff_prev_t:+.2f} °C) | "
                f"Chuva anual proj. {chuva_prev_anual:.0f} mm (anos completos) | "
                f"Favorabilidade {bio_prev_med:.1f} | Estresse seco {estresse_prev_med:.1f}"
            ),
            "detalhe": (
                "O modelo LightGBM treinado sobre a série histórica da estação CIIAGRO (com complemento Open-Meteo "
                "quando necessário até hoje) mantém o ciclo sazonal da localidade, calibra o volume anual de precipitação "
                "ignorando anos parciais e projeta os índices bioclimáticos para os próximos anos."
            ),
        })

    return insights


# ==============================================================================
# ANÁLISE ESTRATÉGICA PARA O AGRONEGÓCIO
# ==============================================================================
def gerar_analise_estrategica_agro(
    df_vis: pd.DataFrame,
    prev_diaria: Optional[pd.DataFrame] = None,
    horizonte_anos: int = 3,
) -> dict:
    df_hist_part = df_vis[["data", "t_min", "t_med", "t_max", "umidade", "precipitacao"]].copy()
    df_hist_part["origem_serie"] = "Histórico CIIAGRO / Base"

    if prev_diaria is not None and not prev_diaria.empty:
        df_prev_part = prev_diaria[["data", "t_min", "t_med", "t_max", "umidade", "precipitacao"]].copy()
        df_prev_part["origem_serie"] = f"Previsão LightGBM (+{horizonte_anos} Anos)"
        df_ag = pd.concat([df_hist_part, df_prev_part], ignore_index=True)
    else:
        df_ag = df_hist_part

    df_ag["data"] = pd.to_datetime(df_ag["data"])
    df_ag["ano"] = df_ag["data"].dt.year
    df_ag["mes"] = df_ag["data"].dt.month
    df_ag["ano_mes"] = df_ag["data"].dt.to_period("M").astype(str)

    doy = df_ag["data"].dt.dayofyear.values
    lat_rad = np.deg2rad(-21.0)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365.0)
    decl = 0.409 * np.sin(2 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(decl), -1.0, 1.0))
    ra_mj = (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.sin(ws)
    )
    ra_mm = ra_mj * 0.408
    amp = np.maximum(0.5, (df_ag["t_max"] - df_ag["t_min"]).fillna(9.0).values)
    t_med_v = df_ag["t_med"].fillna(22.0).values
    df_ag["eto_estimada"] = np.round(0.0023 * ra_mm * (t_med_v + 17.8) * np.sqrt(amp), 2)
    df_ag["balanco_hidrico"] = np.round(df_ag["precipitacao"].fillna(0.0) - df_ag["eto_estimada"], 2)

    df_ag["gdd_base10"] = np.maximum(0.0, df_ag["t_med"] - 10.0)
    df_ag["gdd_base15"] = np.maximum(0.0, df_ag["t_med"] - 15.0)

    df_ag["janela_pulverizacao"] = (
        (df_ag["precipitacao"].fillna(0.0) < 1.0)
        & (df_ag["umidade"] >= 55.0)
        & (df_ag["umidade"] <= 85.0)
        & (df_ag["t_max"] <= 32.0)
    )

    df_ag["risco_fungico_dia"] = (
        (df_ag["umidade"] >= 75.0)
        & (df_ag["t_med"] >= 20.0)
        & (df_ag["t_med"] <= 28.5)
    )

    df_ag["estresse_floracao"] = df_ag["t_max"] >= 34.0
    df_ag["frio_critico_agro"] = df_ag["t_min"] <= 7.0

    n_anos = max(1, df_ag["ano"].nunique())
    cal_mensal = df_ag.groupby("mes", as_index=False).agg(
        t_min_med=("t_min", "mean"),
        t_med=("t_med", "mean"),
        t_max_med=("t_max", "mean"),
        umidade_med=("umidade", "mean"),
        chuva_total=("precipitacao", "sum"),
        eto_total=("eto_estimada", "sum"),
        gdd10_total=("gdd_base10", "sum"),
        gdd15_total=("gdd_base15", "sum"),
        dias_pulv_total=("janela_pulverizacao", "sum"),
        dias_fungo_total=("risco_fungico_dia", "sum"),
        dias_calor_flor_total=("estresse_floracao", "sum"),
    )
    cal_mensal["chuva_mensal_med"] = cal_mensal["chuva_total"] / n_anos
    cal_mensal["eto_mensal_med"] = cal_mensal["eto_total"] / n_anos
    cal_mensal["saldo_hidrico_med"] = cal_mensal["chuva_mensal_med"] - cal_mensal["eto_mensal_med"]
    cal_mensal["gdd10_mensal_med"] = cal_mensal["gdd10_total"] / n_anos
    cal_mensal["gdd15_mensal_med"] = cal_mensal["gdd15_total"] / n_anos
    cal_mensal["dias_bons_pulverizacao"] = cal_mensal["dias_pulv_total"] / n_anos
    cal_mensal["dias_alerta_fungico"] = cal_mensal["dias_fungo_total"] / n_anos
    cal_mensal["dias_calor_floracao"] = cal_mensal["dias_calor_flor_total"] / n_anos

    meses_pt = {
        1: "01 - Jan", 2: "02 - Fev", 3: "03 - Mar", 4: "04 - Abr",
        5: "05 - Mai", 6: "06 - Jun", 7: "07 - Jul", 8: "08 - Ago",
        9: "09 - Set", 10: "10 - Out", 11: "11 - Nov", 12: "12 - Dez",
    }
    cal_mensal["mes_nome"] = cal_mensal["mes"].map(meses_pt)

    def classificar_estrategia_mes(row):
        if row["saldo_hidrico_med"] >= 30 and row["t_med"] >= 21:
            return "🌱 Plantio / Pleno Desenvolvimento (Superávit Hídrico)"
        elif row["saldo_hidrico_med"] >= -15:
            return "⚖️ Transição / Manejo e Tratos Culturais"
        elif row["t_min_med"] <= 14:
            return "🚜 Colheita Seca / Repouso Vegetativo (Irrigação se necessário)"
        else:
            return "💧 Déficit Hídrico / Irrigação Crítica e Prevenção de Fogo"

    cal_mensal["estrategia_sugerida"] = cal_mensal.apply(classificar_estrategia_mes, axis=1)

    resumo_anual_agro = df_ag.groupby(["ano", "origem_serie"], as_index=False).agg(
        dias=("data", "count"),
        chuva_mm=("precipitacao", "sum"),
        eto_mm=("eto_estimada", "sum"),
        balanco_mm=("balanco_hidrico", "sum"),
        gdd_base10=("gdd_base10", "sum"),
        gdd_base15=("gdd_base15", "sum"),
        dias_pulverizacao=("janela_pulverizacao", "sum"),
        dias_risco_fungico=("risco_fungico_dia", "sum"),
        dias_calor_34c=("estresse_floracao", "sum"),
        dias_frio_7c=("frio_critico_agro", "sum"),
    ).sort_values(["ano", "origem_serie"]).reset_index(drop=True)
    resumo_anual_agro["ano_label"] = resumo_anual_agro["ano"].astype(str) + np.where(
        resumo_anual_agro["origem_serie"].str.startswith("Previsão"), " (Prev.)", ""
    )

    return {
        "df_ag": df_ag,
        "cal_mensal": cal_mensal,
        "resumo_anual_agro": resumo_anual_agro,
    }


# ==============================================================================
# PERFIS AGRONÔMICOS POR CULTURA E ANÁLISE ESPECÍFICA DE SAFRA
# ==============================================================================
PERFIS_CULTURAS_AGRO: Dict[str, dict] = {
    "Cana-de-Açúcar": {
        "icone": "🎋",
        "t_base": 15.0,
        "t_otima_min": 22.0,
        "t_otima_max": 32.0,
        "t_critica_calor": 36.0,
        "t_critica_frio": 8.0,
        "kc_medio": 0.95,
        "chuva_anual_ideal_min": 1200.0,
        "chuva_anual_ideal_max": 1600.0,
        "gdd_ciclo": 3200.0,
        "meses_plantio_ref": [9, 10, 11, 2, 3],
        "meses_colheita_ref": [5, 6, 7, 8, 9, 10],
        "doencas_pragas": "Ferrugem alaranjada/marrom, broca-da-cana e cigarrinha-das-raízes (favorecidas por UR ≥ 75% e Tméd 21–29 °C).",
        "manejo_chave": "O déficit hídrico moderado e noites mais frescas no outono/inverno favorecem a maturação e o acúmulo de sacarose (ATR).",
    },
    "Café Arábica": {
        "icone": "☕",
        "t_base": 15.0,
        "t_otima_min": 18.0,
        "t_otima_max": 23.5,
        "t_critica_calor": 31.0,
        "t_critica_frio": 4.0,
        "kc_medio": 0.90,
        "chuva_anual_ideal_min": 1200.0,
        "chuva_anual_ideal_max": 1800.0,
        "gdd_ciclo": 2400.0,
        "meses_plantio_ref": [10, 11, 12, 1],
        "meses_colheita_ref": [5, 6, 7, 8],
        "doencas_pragas": "Ferrugem-do-cafeeiro (Hemileia vastatrix), cercosporiose e bicho-mineiro (alta atenção em picos secos/quentes).",
        "manejo_chave": "Exige estresse hídrico controlado no inverno para uniformizar a florada na primavera, mas calor ≥ 31 °C na florada causa abortamento de chumbinhos.",
    },
    "Soja": {
        "icone": "🌱",
        "t_base": 10.0,
        "t_otima_min": 20.0,
        "t_otima_max": 30.0,
        "t_critica_calor": 34.0,
        "t_critica_frio": 10.0,
        "kc_medio": 0.85,
        "chuva_anual_ideal_min": 1100.0,
        "chuva_anual_ideal_max": 1600.0,
        "gdd_ciclo": 1650.0,
        "meses_plantio_ref": [10, 11, 12],
        "meses_colheita_ref": [2, 3, 4],
        "doencas_pragas": "Ferrugem-asiática (Phakopsora pachyrhizi), antracnose e percevejos (alta pressão em períodos úmidos com molhamento foliar prolongado).",
        "manejo_chave": "Demanda hídrica crítica no enchimento de grãos (R5–R6); veranicos > 15 dias entre dezembro e fevereiro reduzem drasticamente a produtividade.",
    },
    "Milho (Safra e Safrinha)": {
        "icone": "🌽",
        "t_base": 10.0,
        "t_otima_min": 21.0,
        "t_otima_max": 30.0,
        "t_critica_calor": 34.0,
        "t_critica_frio": 8.0,
        "kc_medio": 0.90,
        "chuva_anual_ideal_min": 1100.0,
        "chuva_anual_ideal_max": 1600.0,
        "gdd_ciclo": 1550.0,
        "meses_plantio_ref": [10, 11, 2, 3],
        "meses_colheita_ref": [3, 4, 7, 8],
        "doencas_pragas": "Cigarrinha-do-milho (enfezamentos), cercosporiose e lagarta-do-cartucho.",
        "manejo_chave": "Extremamente sensível ao estresse hídrico e calor ≥ 34 °C no pendoamento/polinização (risco de inviabilização do pólen).",
    },
    "Citros (Laranja)": {
        "icone": "🍊",
        "t_base": 12.8,
        "t_otima_min": 22.0,
        "t_otima_max": 30.0,
        "t_critica_calor": 35.0,
        "t_critica_frio": 5.0,
        "kc_medio": 0.75,
        "chuva_anual_ideal_min": 1150.0,
        "chuva_anual_ideal_max": 1650.0,
        "gdd_ciclo": 2800.0,
        "meses_plantio_ref": [10, 11, 12, 1],
        "meses_colheita_ref": [5, 6, 7, 8, 9, 10],
        "doencas_pragas": "Greening/HLB (psilídeo Diaphorina citri nas brotações), pinta-preta e podridão-floral.",
        "manejo_chave": "As chuvas da primavera disparam fluxos de brotação que exigem controle rigoroso do psilídeo; irrigação no inverno reduz queda de frutos.",
    },
    "Amendoim": {
        "icone": "🥜",
        "t_base": 13.0,
        "t_otima_min": 22.0,
        "t_otima_max": 30.0,
        "t_critica_calor": 35.0,
        "t_critica_frio": 10.0,
        "kc_medio": 0.80,
        "chuva_anual_ideal_min": 1000.0,
        "chuva_anual_ideal_max": 1500.0,
        "gdd_ciclo": 1750.0,
        "meses_plantio_ref": [10, 11],
        "meses_colheita_ref": [2, 3, 4],
        "doencas_pragas": "Pinta-preta, mancha-castanha e tripes (pressão elevada em períodos quentes e úmidos).",
        "manejo_chave": "Muito cultivado em renovação de canavial; exige solo úmido para penetração do ginóforo e janela seca no arranquio/cura para evitar aflatoxinas.",
    },
    "Pastagem / Pecuária (Braquiária)": {
        "icone": "🐄",
        "t_base": 15.0,
        "t_otima_min": 22.0,
        "t_otima_max": 32.0,
        "t_critica_calor": 35.0,
        "t_critica_frio": 8.0,
        "kc_medio": 0.85,
        "chuva_anual_ideal_min": 1100.0,
        "chuva_anual_ideal_max": 1600.0,
        "gdd_ciclo": 1200.0,
        "meses_plantio_ref": [10, 11, 12],
        "meses_colheita_ref": [5, 6, 7, 8],
        "doencas_pragas": "Cigarrinha-das-pastagens (explosão populacional após primeiras chuvas contínuas e UR ≥ 75%) e estresse térmico bovino.",
        "manejo_chave": "Permite dimensionar o diferimento de pastagens no fim das águas (março/abril) para garantir massa seca na estiagem de inverno.",
    },
}


def gerar_analise_cultura_especifica(df_ag: pd.DataFrame, nome_cultura: str) -> dict:
    perfil = PERFIS_CULTURAS_AGRO[nome_cultura]
    df_c = df_ag.copy()

    t_base = perfil["t_base"]
    t_opt_min = perfil["t_otima_min"]
    t_opt_max = perfil["t_otima_max"]
    t_crit_calor = perfil["t_critica_calor"]
    t_crit_frio = perfil["t_critica_frio"]
    kc = perfil["kc_medio"]

    df_c["etc_cultura"] = np.round(df_c["eto_estimada"] * kc, 2)
    df_c["balanco_cultura"] = np.round(df_c["precipitacao"].fillna(0.0) - df_c["etc_cultura"], 2)
    df_c["gdd_cultura"] = np.maximum(0.0, df_c["t_med"] - t_base)

    df_c["dia_conforto_termico"] = (df_c["t_med"] >= t_opt_min) & (df_c["t_med"] <= t_opt_max)
    df_c["dia_estresse_calor_cultura"] = df_c["t_max"] >= t_crit_calor
    df_c["dia_estresse_frio_cultura"] = df_c["t_min"] <= t_crit_frio
    df_c["dia_alerta_sanitario_cultura"] = (
        (df_c["umidade"] >= 75.0)
        & (df_c["t_med"] >= t_opt_min)
        & (df_c["t_med"] <= t_opt_max)
    )

    n_anos = max(1, df_c["ano"].nunique())
    cal_cult = df_c.groupby("mes", as_index=False).agg(
        t_min_med=("t_min", "mean"),
        t_med=("t_med", "mean"),
        t_max_med=("t_max", "mean"),
        umidade_med=("umidade", "mean"),
        chuva_tot=("precipitacao", "sum"),
        etc_tot=("etc_cultura", "sum"),
        gdd_tot=("gdd_cultura", "sum"),
        dias_conforto_tot=("dia_conforto_termico", "sum"),
        dias_calor_tot=("dia_estresse_calor_cultura", "sum"),
        dias_frio_tot=("dia_estresse_frio_cultura", "sum"),
        dias_sanit_tot=("dia_alerta_sanitario_cultura", "sum"),
        dias_pulv_tot=("janela_pulverizacao", "sum"),
    )

    cal_cult["chuva_med"] = cal_cult["chuva_tot"] / n_anos
    cal_cult["etc_med"] = cal_cult["etc_tot"] / n_anos
    cal_cult["saldo_cultura_med"] = cal_cult["chuva_med"] - cal_cult["etc_med"]
    cal_cult["gdd_med"] = cal_cult["gdd_tot"] / n_anos
    cal_cult["dias_conforto"] = cal_cult["dias_conforto_tot"] / n_anos
    cal_cult["dias_calor_crit"] = cal_cult["dias_calor_tot"] / n_anos
    cal_cult["dias_frio_crit"] = cal_cult["dias_frio_tot"] / n_anos
    cal_cult["dias_alerta_sanit"] = cal_cult["dias_sanit_tot"] / n_anos
    cal_cult["dias_pulverizacao"] = cal_cult["dias_pulv_tot"] / n_anos

    t_centro = (t_opt_min + t_opt_max) / 2.0
    meia_faixa = max(2.0, (t_opt_max - t_opt_min) / 2.0)
    score_temp = np.clip(1.0 - np.maximum(0.0, np.abs(cal_cult["t_med"] - t_centro) - meia_faixa) / 8.0, 0.0, 1.0)
    razao_hidrica = cal_cult["chuva_med"] / np.maximum(cal_cult["etc_med"], 1.0)
    score_hidrico = np.clip(razao_hidrica / 1.1, 0.0, 1.0)
    score_extremos = np.clip(1.0 - (cal_cult["dias_calor_crit"] + cal_cult["dias_frio_crit"]) / 15.0, 0.0, 1.0)
    cal_cult["indice_adequacao_cultura"] = np.round((0.45 * score_temp + 0.40 * score_hidrico + 0.15 * score_extremos) * 100.0, 1)

    meses_pt = {
        1: "01 - Jan", 2: "02 - Fev", 3: "03 - Mar", 4: "04 - Abr",
        5: "05 - Mai", 6: "06 - Jun", 7: "07 - Jul", 8: "08 - Ago",
        9: "09 - Set", 10: "10 - Out", 11: "11 - Nov", 12: "12 - Dez",
    }
    cal_cult["mes_nome"] = cal_cult["mes"].map(meses_pt)

    def recomendar_operacao_cultura(row):
        m = int(row["mes"])
        if m in perfil["meses_plantio_ref"] and row["saldo_cultura_med"] >= 0:
            return f"🌱 Janela Ideal de Plantio / Implantação ({nome_cultura})"
        if m in perfil["meses_colheita_ref"] and row["saldo_cultura_med"] < 15:
            return f"🚜 Janela Favorável de Colheita / Maturação"
        if row["dias_calor_crit"] >= 5:
            return f"🔥 Alerta Térmico (≥{t_crit_calor:.0f}°C) — Priorizar Irrigação / Manejo"
        if row["saldo_cultura_med"] < -25:
            return "💧 Déficit Hídrico da Cultura — Suplementação Hídrica"
        return "🛡️ Condução Vegetativa / Monitoramento Fitossanitário"

    cal_cult["recomendacao_cultura"] = cal_cult.apply(recomendar_operacao_cultura, axis=1)

    anual_cult = df_c.groupby(["ano", "origem_serie"], as_index=False).agg(
        dias=("data", "count"),
        chuva_mm=("precipitacao", "sum"),
        etc_mm=("etc_cultura", "sum"),
        saldo_cultura_mm=("balanco_cultura", "sum"),
        gdd_acum=("gdd_cultura", "sum"),
        dias_conforto=("dia_conforto_termico", "sum"),
        dias_calor_crit=("dia_estresse_calor_cultura", "sum"),
        dias_frio_crit=("dia_estresse_frio_cultura", "sum"),
        dias_alerta_sanit=("dia_alerta_sanitario_cultura", "sum"),
    ).sort_values(["ano", "origem_serie"]).reset_index(drop=True)
    anual_cult["ciclos_gdd_estimados"] = np.round(anual_cult["gdd_acum"] / perfil["gdd_ciclo"], 2)
    anual_cult["ano_label"] = anual_cult["ano"].astype(str) + np.where(
        anual_cult["origem_serie"].str.startswith("Previsão"), " (Prev.)", ""
    )

    anos_comp = anual_cult[anual_cult["dias"] >= 350]
    base_anos = anos_comp if not anos_comp.empty else anual_cult

    chuva_anual_med = base_anos["chuva_mm"].mean()
    etc_anual_med = base_anos["etc_mm"].mean()
    saldo_cult_anual = base_anos["saldo_cultura_mm"].mean()
    gdd_anual_med = base_anos["gdd_acum"].mean()
    ciclos_med = gdd_anual_med / perfil["gdd_ciclo"]
    dias_calor_med = base_anos["dias_calor_crit"].mean()
    dias_frio_med = base_anos["dias_frio_crit"].mean()
    dias_conforto_med = base_anos["dias_conforto"].mean()
    dias_sanit_med = base_anos["dias_alerta_sanit"].mean()

    melhor_mes_row = cal_cult.loc[cal_cult["indice_adequacao_cultura"].idxmax()]
    pior_mes_row = cal_cult.loc[cal_cult["indice_adequacao_cultura"].idxmin()]

    if chuva_anual_med < perfil["chuva_anual_ideal_min"]:
        status_pluv = (
            f"abaixo da faixa ideal da cultura ({perfil['chuva_anual_ideal_min']:.0f}–{perfil['chuva_anual_ideal_max']:.0f} mm/ano), "
            "indicando necessidade de irrigação suplementar ou retenção de umidade no solo"
        )
    elif chuva_anual_med > perfil["chuva_anual_ideal_max"]:
        status_pluv = (
            f"acima do teto ideal ({perfil['chuva_anual_ideal_max']:.0f} mm/ano), exigindo atenção à drenagem e doenças fúngicas"
        )
    else:
        status_pluv = (
            f"dentro da faixa pluviométrica ideal ({perfil['chuva_anual_ideal_min']:.0f}–{perfil['chuva_anual_ideal_max']:.0f} mm/ano), "
            "porém concentrada nos meses de verão"
        )

    insights_cultura = [
        {
            "titulo": f"{perfil['icone']} Balanço Hídrico Específico ({nome_cultura}, Kc = {kc:.2f}): {saldo_cult_anual:+.0f} mm/ano",
            "texto": (
                f"A demanda hídrica média estimada da cultura ($ET_c = ET_o \\times {kc:.2f}$) é de **{etc_anual_med:.0f} mm/ano**, "
                f"frente a uma precipitação média de **{chuva_anual_med:.0f} mm/ano** ({status_pluv}). "
                f"O mês de maior adequação climática é **{melhor_mes_row['mes_nome']}** (índice {melhor_mes_row['indice_adequacao_cultura']:.0f}/100) "
                f"e o mais restritivo é **{pior_mes_row['mes_nome']}** (índice {pior_mes_row['indice_adequacao_cultura']:.0f}/100)."
            ),
        },
        {
            "titulo": f"🌡️ Oferta Térmica & Fenologia: {gdd_anual_med:.0f} GDD/ano (Base {t_base:.1f} °C) ≈ {ciclos_med:.2f} ciclos térmicos/ano",
            "texto": (
                f"A cultura permanece em média **{dias_conforto_med:.0f} dias/ano** dentro da faixa térmica ótima "
                f"({t_opt_min:.0f}–{t_opt_max:.0f} °C). Por outro lado, ocorrem em média **{dias_calor_med:.1f} dias/ano** "
                f"acima do limiar crítico de calor ($T_{{máx}} \\ge {t_crit_calor:.0f}\\text{{ °C}}$) e **{dias_frio_med:.1f} dias/ano** "
                f"abaixo do limiar de frio ($T_{{mín}} \\le {t_crit_frio:.0f}\\text{{ °C}}$)."
            ),
        },
        {
            "titulo": f"🛡️ Vigilância Fitossanitária & Manejo Estratégico ({nome_cultura})",
            "texto": (
                f"Foram identificados em média **{dias_sanit_med:.0f} dias/ano** com microclima favorável a patógenos e pragas "
                f"típicas da cultura: {perfil['doencas_pragas']} **Recomendação agronômica:** {perfil['manejo_chave']}"
            ),
        },
    ]

    return {
        "perfil": perfil,
        "cal_cult": cal_cult,
        "anual_cult": anual_cult,
        "insights_cultura": insights_cultura,
        "kpis": {
            "etc_anual_med": etc_anual_med,
            "saldo_cult_anual": saldo_cult_anual,
            "gdd_anual_med": gdd_anual_med,
            "ciclos_med": ciclos_med,
            "dias_conforto_med": dias_conforto_med,
            "dias_calor_med": dias_calor_med,
            "dias_sanit_med": dias_sanit_med,
            "adequacao_media": cal_cult["indice_adequacao_cultura"].mean(),
        },
    }


# ==============================================================================
# ANÁLISE ESTATÍSTICA DE TENDÊNCIA — TESTE DE MANN-KENDALL & DECLIVIDADE DE SEN
# ==============================================================================
def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def calcular_mann_kendall_sen(serie: pd.Series, alpha: float = 0.05) -> dict:
    s_clean = pd.to_numeric(serie, errors="coerce").dropna().values.astype(float)
    n = len(s_clean)
    if n < 4:
        return {
            "n": n,
            "tendencia": "Dados insuficientes (n < 4)",
            "significativa": False,
            "p_valor": np.nan,
            "z": np.nan,
            "tau": np.nan,
            "s_stat": np.nan,
            "var_s": np.nan,
            "sen_slope": np.nan,
            "intercepto": np.nan,
        }

    s_stat = 0.0
    for k in range(n - 1):
        diffs = s_clean[k + 1 :] - s_clean[k]
        s_stat += float(np.sum(np.sign(diffs)))

    _, counts = np.unique(s_clean, return_counts=True)
    tie_counts = counts[counts > 1]
    tie_term = float(np.sum(tie_counts * (tie_counts - 1) * (2 * tie_counts + 5)))
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0

    if var_s <= 0:
        z_stat = 0.0
    elif s_stat > 0:
        z_stat = (s_stat - 1.0) / math.sqrt(var_s)
    elif s_stat < 0:
        z_stat = (s_stat + 1.0) / math.sqrt(var_s)
    else:
        z_stat = 0.0

    p_valor = 2.0 * (1.0 - _normal_cdf(abs(z_stat)))
    denom_tau = n * (n - 1) / 2.0
    tau = s_stat / denom_tau if denom_tau > 0 else 0.0

    slopes = []
    for i in range(n - 1):
        dt_ij = np.arange(i + 1, n) - i
        dy_ij = s_clean[i + 1 :] - s_clean[i]
        slopes.extend((dy_ij / dt_ij).tolist())
    sen_slope = float(np.median(slopes)) if slopes else 0.0
    intercepto = float(np.median(s_clean - sen_slope * np.arange(n)))

    if p_valor < alpha:
        if z_stat > 0:
            tendencia = "📈 Tendência Crescente Significativa"
        else:
            tendencia = "📉 Tendência Decrescente Significativa"
        significativa = True
    else:
        tendencia = "➖ Sem Tendência Significativa (Estacionária)"
        significativa = False

    return {
        "n": n,
        "tendencia": tendencia,
        "significativa": significativa,
        "p_valor": round(p_valor, 5),
        "z": round(z_stat, 4),
        "tau": round(tau, 4),
        "s_stat": int(round(s_stat)),
        "var_s": round(var_s, 2),
        "sen_slope": round(sen_slope, 5),
        "intercepto": round(intercepto, 4),
    }


def executar_analise_mann_kendall_completa(
    df_vis: pd.DataFrame,
    escala: str = "Mensal",
    alpha: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_tmp = df_vis.copy()

    if escala == "Anual (Anos Completos)":
        contagem_ano = df_tmp.groupby("ano")["data"].count()
        anos_comp = contagem_ano[contagem_ano >= 350].index
        if len(anos_comp) >= 4:
            df_tmp = df_tmp[df_tmp["ano"].isin(anos_comp)].copy()
        df_agg = df_tmp.groupby("ano", as_index=False).agg(
            t_min=("t_min", "mean"),
            t_med=("t_med", "mean"),
            t_max=("t_max", "mean"),
            amplitude_termica=("amplitude_termica", "mean"),
            umidade=("umidade", "mean"),
            precipitacao=("precipitacao", "sum"),
            indice_favorabilidade_bio=("indice_favorabilidade_bio", "mean"),
            indice_estresse_seco=("indice_estresse_seco", "mean"),
        )
        df_agg["periodo_label"] = df_agg["ano"].astype(str)
        unidade_tempo = "ano"
    else:
        df_agg = df_tmp.groupby("ano_mes", as_index=False).agg(
            t_min=("t_min", "mean"),
            t_med=("t_med", "mean"),
            t_max=("t_max", "mean"),
            amplitude_termica=("amplitude_termica", "mean"),
            umidade=("umidade", "mean"),
            precipitacao=("precipitacao", "sum"),
            indice_favorabilidade_bio=("indice_favorabilidade_bio", "mean"),
            indice_estresse_seco=("indice_estresse_seco", "mean"),
        )
        df_agg["periodo_label"] = df_agg["ano_mes"].astype(str)
        unidade_tempo = "mês"

    variaveis_meta = [
        ("t_max", "Temperatura Máxima Média", "°C"),
        ("t_med", "Temperatura Média", "°C"),
        ("t_min", "Temperatura Mínima Média", "°C"),
        ("amplitude_termica", "Amplitude Térmica Diária", "°C"),
        ("umidade", "Umidade Relativa Média", "%"),
        ("precipitacao", f"Precipitação Acumulada ({unidade_tempo})", "mm"),
        ("indice_favorabilidade_bio", "Índice Favorabilidade Bioclimática", "pts (0–100)"),
        ("indice_estresse_seco", "Índice Estresse Térmico-Hídrico Seco", "pts (0–100)"),
    ]

    resultados = []
    fator_decada = 10.0 if unidade_tempo == "ano" else 120.0

    for col, nome_var, unidade in variaveis_meta:
        if col not in df_agg.columns:
            continue
        res = calcular_mann_kendall_sen(df_agg[col], alpha=alpha)
        slope_unid = res["sen_slope"]
        variacao_decada = slope_unid * fator_decada if pd.notna(slope_unid) else np.nan
        resultados.append({
            "variavel_col": col,
            "Variável": nome_var,
            "Unidade": unidade,
            "N Períodos": res["n"],
            "Diagnóstico (α = {:.2f})".format(alpha): res["tendencia"],
            "Significativa": res["significativa"],
            "Tau de Kendall (τ)": res["tau"],
            "Estatística Z": res["z"],
            "p-valor": res["p_valor"],
            f"Declividade de Sen (/{unidade_tempo})": round(slope_unid, 4) if pd.notna(slope_unid) else np.nan,
            "Variação Projetada (/10 anos)": round(variacao_decada, 2) if pd.notna(variacao_decada) else np.nan,
            "intercepto": res["intercepto"],
            "s_stat": res["s_stat"],
        })

    return pd.DataFrame(resultados), df_agg


def gerar_insights_mann_kendall(df_mk: pd.DataFrame, escala: str, alpha: float) -> list[dict]:
    insights = []
    if df_mk.empty:
        return insights

    sig_df = df_mk[df_mk["Significativa"] == True]

    if len(sig_df) > 0:
        nomes_sig = ", ".join(
            f"**{r['Variável']}** ({r['Diagnóstico (α = {:.2f})'.format(alpha)]}, p = {r['p-valor']:.4f}, Δ10a = {r['Variação Projetada (/10 anos)']:+.2f} {r['Unidade']})"
            for _, r in sig_df.iterrows()
        )
        insights.append({
            "titulo": f"🎯 {len(sig_df)} de {len(df_mk)} variáveis apresentam tendência estatisticamente significativa (p < {alpha:.2f})",
            "texto": (
                f"Na escala **{escala}**, rejeita-se a hipótese nula ($H_0$: ausência de tendência) para: {nomes_sig}. "
                "Isso indica que essas variações possuem direção monotônica consistente ao longo do tempo, não sendo "
                "explicadas apenas por oscilações aleatórias."
            ),
        })
    else:
        insights.append({
            "titulo": f"⚖️ Estabilidade Estatística Predominante na Escala {escala} (nenhuma variável com p < {alpha:.2f})",
            "texto": (
                f"Nenhuma das {len(df_mk)} variáveis analisadas atingiu significância estatística ao nível $\\alpha = {alpha:.2f}$. "
                "Isso sugere que, na janela selecionada, a variabilidade interanual e sazonal domina sobre qualquer "
                "tendência monotônica de longo prazo."
            ),
        })

    row_tmax = df_mk[df_mk["variavel_col"] == "t_max"]
    row_tmin = df_mk[df_mk["variavel_col"] == "t_min"]
    row_amp = df_mk[df_mk["variavel_col"] == "amplitude_termica"]
    if not row_tmax.empty and not row_tmin.empty:
        d10_max = row_tmax["Variação Projetada (/10 anos)"].iloc[0]
        d10_min = row_tmin["Variação Projetada (/10 anos)"].iloc[0]
        p_max = row_tmax["p-valor"].iloc[0]
        p_min = row_tmin["p-valor"].iloc[0]
        d10_amp = row_amp["Variação Projetada (/10 anos)"].iloc[0] if not row_amp.empty else (d10_max - d10_min)

        if abs(d10_min) > abs(d10_max):
            comp_assimetria = (
                "as temperaturas mínimas (madrugadas/noites) estão variando mais intensamente que as máximas diurnas, "
                "o que tende a estreitar a amplitude térmica diária (efeito típico de maior retenção de calor noturno ou umidade)"
            )
        else:
            comp_assimetria = (
                "as temperaturas máximas (picos da tarde) estão variando mais intensamente que as mínimas, "
                "ampliando o aquecimento diurno e o contraste térmico ao longo do dia"
            )

        insights.append({
            "titulo": f"🌡️ Comportamento Térmico: T. Máx ({d10_max:+.2f} °C/década, p={p_max:.4f}) vs. T. Mín ({d10_min:+.2f} °C/década, p={p_min:.4f})",
            "texto": (
                f"Pela Declividade de Sen, a taxa decenal estimada é de **{d10_max:+.2f} °C/10 anos** para $T_{{máx}}$, "
                f"**{d10_min:+.2f} °C/10 anos** para $T_{{mín}}$ e **{d10_amp:+.2f} °C/10 anos** para a amplitude térmica. "
                f"Fisicamente, observa-se que {comp_assimetria}."
            ),
        })

    row_chuva = df_mk[df_mk["variavel_col"] == "precipitacao"]
    row_umid = df_mk[df_mk["variavel_col"] == "umidade"]
    if not row_chuva.empty and not row_umid.empty:
        tau_ch = row_chuva["Tau de Kendall (τ)"].iloc[0]
        p_ch = row_chuva["p-valor"].iloc[0]
        d10_ch = row_chuva["Variação Projetada (/10 anos)"].iloc[0]
        tau_ur = row_umid["Tau de Kendall (τ)"].iloc[0]
        p_ur = row_umid["p-valor"].iloc[0]
        d10_ur = row_umid["Variação Projetada (/10 anos)"].iloc[0]

        insights.append({
            "titulo": f"💧 Regime Hídrico: Precipitação (τ = {tau_ch:+.3f}, p = {p_ch:.4f}) e Umidade Relativa (τ = {tau_ur:+.3f}, p = {p_ur:.4f})",
            "texto": (
                f"A precipitação apresenta taxa estimada de **{d10_ch:+.1f} mm/década** e a umidade relativa de "
                f"**{d10_ur:+.2f} %/década**. Séries pluviométricas costumam ter alta variância interanual (anos de El Niño / La Niña), "
                "portanto valores de $|\\tau| < 0{,}15$ com $p \\ge 0{,}05$ indicam oscilação cíclica sem ruptura definitiva do regime de chuvas."
            ),
        })

    row_bio = df_mk[df_mk["variavel_col"] == "indice_favorabilidade_bio"]
    row_est = df_mk[df_mk["variavel_col"] == "indice_estresse_seco"]
    if not row_bio.empty and not row_est.empty:
        d10_bio = row_bio["Variação Projetada (/10 anos)"].iloc[0]
        p_bio = row_bio["p-valor"].iloc[0]
        d10_est = row_est["Variação Projetada (/10 anos)"].iloc[0]
        p_est = row_est["p-valor"].iloc[0]
        insights.append({
            "titulo": f"🌿 Tendência nos Índices Aplicados: Favorabilidade Bioclimática ({d10_bio:+.2f} pts/década) e Estresse Seco ({d10_est:+.2f} pts/década)",
            "texto": (
                f"O Índice de Favorabilidade Bioclimática (p = {p_bio:.4f}) e o Índice de Estresse Térmico-Hídrico Seco "
                f"(p = {p_est:.4f}) sintetizam o efeito combinado de temperatura, umidade e chuva. Tendências positivas "
                "no estresse seco demandam maior planejamento de irrigação, enquanto elevações na favorabilidade bioclimática "
                "reforçam a vigilância fitossanitária e epidemiológica."
            ),
        })

    return insights


# ==============================================================================
# INTERFACE STREAMLIT
# ==============================================================================
def main():
    init_db()

    st.title("🌦️ Observatório do Clima — (2016–Hoje + 3 Anos)")
    st.caption(
        "Coleta das estações meteorológicas da CIIAGRO (http://www.ciiagro.org.br/atemporal) desde 01/01/2016, "
        "com complemento automático pela Open-Meteo (via latitude/longitude do SQLite) quando a estação não alcança hoje, "
        "tratamento de outliers de temperatura, armazenamento em SQLite e previsão LightGBM. | "
        "**Desenvolvido por: Marco Antonio Mansur Biagi**"
    )

    with st.sidebar:
        st.header("⚙️ Configuração da Estação CIIAGRO")
        nomes_estacoes_disponiveis = [nome for _, nome in ESTACOES_CIIAGRO_LISTA]
        idx_padrao_batatais = (
            nomes_estacoes_disponiveis.index("Batatais")
            if "Batatais" in nomes_estacoes_disponiveis
            else 0
        )
        cidade = st.selectbox(
            "Selecione a cidade (Estações CIIAGRO):",
            options=nomes_estacoes_disponiveis,
            index=idx_padrao_batatais,
            help="Lista oficial das cidades com estações meteorológicas da CIIAGRO instaladas.",
        )
        estacao_id_manual = MAPA_ESTACOES_NOME_PARA_ID[cidade]
        estado = "São Paulo"
        st.caption(f"📍 Estação CIIAGRO selecionada: **{cidade}** (ID `{estacao_id_manual}`)")

        horizonte_anos = st.slider("Horizonte de previsão (anos)", min_value=1, max_value=5, value=3)
        fator_chuva = st.slider(
            "Cenário de chuva vs. média histórica",
            min_value=0.70,
            max_value=1.30,
            value=1.00,
            step=0.05,
            help="1.00 mantém a chuva anual calibrada pela média histórica da estação.",
        )

        col_b1, col_b2 = st.columns(2)
        btn_atualizar = col_b1.button("🔄 Sincronizar", use_container_width=True, type="primary")
        btn_reconstruir = col_b2.button("♻️ Rebaixar CIIAGRO", use_container_width=True)

        st.divider()
        st.subheader("🗄️ Banco SQLite")
        with sqlite3.connect(DB_PATH) as conn:
            cidades_salvas = pd.read_sql_query(
                "SELECT cidade, codigo_ciiagro, ultima_coleta FROM cidades_config ORDER BY ultima_coleta DESC",
                conn,
            )
        if not cidades_salvas.empty:
            st.dataframe(cidades_salvas, hide_index=True, use_container_width=True)
            st.caption(
                "📌 **Como ler esta tabela:** mostra as cidades gravadas no arquivo `clima_ciiagro.db`, "
                "o `codigo_ciiagro` da estação vinculada e o carimbo da última sincronização."
            )

        st.divider()
        st.caption("👨‍💻 **Desenvolvedor:** Marco Antonio Mansur Biagi")

    if "sync_version" not in st.session_state:
        st.session_state["sync_version"] = 0

    chave_estado = f"sincronizado_ciiagro_{cidade.strip().upper()}_{estacao_id_manual.strip()}"
    if btn_atualizar or btn_reconstruir or chave_estado not in st.session_state:
        with st.spinner(f"Sincronizando CIIAGRO (ID {estacao_id_manual}) e complemento Open-Meteo até hoje para {cidade}..."):
            try:
                msg = sincronizar_dados_cidade(
                    cidade=cidade,
                    estado=estado,
                    estacao_id_manual=estacao_id_manual,
                    forcar_completo=btn_reconstruir,
                )
                sincronizar_umidade_api_banco_db(cidade, estado, estacao_id=estacao_id_manual)
                st.session_state[chave_estado] = True
                st.session_state["sync_version"] += 1
                st.session_state["ultima_msg_sync"] = msg
                if btn_atualizar or btn_reconstruir:
                    st.rerun()
            except Exception as e:
                st.error(f"Erro na coleta de dados: {e}")

    if "ultima_msg_sync" in st.session_state and st.session_state["ultima_msg_sync"]:
        st.toast(st.session_state["ultima_msg_sync"], icon="✅")
        st.session_state["ultima_msg_sync"] = ""

    df_raw = carregar_dados_db(cidade)
    if df_raw.empty:
        st.warning(
            f"Nenhum registro encontrado no banco para **{cidade}** (ID {estacao_id_manual}). "
            "Clique em '♻️ Rebaixar CIIAGRO' na barra lateral para baixar os dados."
        )
        st.stop()

    df = enriquecer_features_climaticas(df_raw)

    min_dt, max_dt = df["data"].min().date(), df["data"].max().date()
    origens_resumo = ", ".join(
        f"{orig} ({qtd:,}d)"
        for orig, qtd in df["origem_provedor"].fillna("CIIAGRO").value_counts().items()
    )
    st.info(
        f"**Base SQLite ativa:** `{cidade.upper()}` (Estação ID `{estacao_id_manual}`) | "
        f"**Período armazenado:** {min_dt.strftime('%d/%m/%Y')} até {max_dt.strftime('%d/%m/%Y')} "
        f"({len(df):,} dias) | **Origem dos dados:** {origens_resumo} | "
        "**Complemento até hoje:** Open-Meteo via lat/lon do SQLite quando CIIAGRO não alcança hoje"
    )

    intervalo = st.slider(
        "Filtrar janela histórica para visualização dos gráficos:",
        min_value=min_dt,
        max_value=max_dt,
        value=(min_dt, max_dt),
        format="DD/MM/YYYY",
    )
    df_vis = df[(df["data"].dt.date >= intervalo[0]) & (df["data"].dt.date <= intervalo[1])].copy()

    # --- LOCALIZAÇÃO GEOGRÁFICA DA ESTAÇÃO CIIAGRO (LEITURA DO SQLITE) & MAPA ---
    info_ema = obter_coordenadas_estacao_ciiagro_ema(
        estacao_id=estacao_id_manual,
        cidade=cidade,
        forcar_atualizacao=False,
    )
    if info_ema:
        lat_est = info_ema["lat"]
        lon_est = info_ema["lon"]
        alt_txt = f" | **Altitude:** {info_ema['alt']:.0f} m" if info_ema.get("alt") is not None else ""
        st.subheader(f"📍 Localização da Estação Meteorológica CIIAGRO — {info_ema['titulo_ema']} (ID {estacao_id_manual})")
        st.caption(
            f"**Coordenadas no banco ({info_ema['fonte_coord']}):** Latitude `{lat_est:.5f}` | Longitude `{lon_est:.5f}`{alt_txt}"
        )
        df_mapa_est = pd.DataFrame({
            "Estação": [f"{info_ema['titulo_ema']} (ID {estacao_id_manual})"],
            "lat": [lat_est],
            "lon": [lon_est],
        })
        fig_mapa = px.scatter_mapbox(
            df_mapa_est,
            lat="lat",
            lon="lon",
            hover_name="Estação",
            hover_data={"lat": ":.5f", "lon": ":.5f"},
            center={"lat": lat_est, "lon": lon_est},
            zoom=12,
            height=320,
        )
        fig_mapa.update_traces(marker=dict(size=16, color="#dc2626"))
        fig_mapa.update_layout(
            mapbox_style="open-street-map",
            margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(
            fig_mapa,
            use_container_width=True,
            key=f"mapa_estacao_{estacao_id_manual}_{lat_est:.5f}_{lon_est:.5f}",
        )
    else:
        st.info(
            f"📍 Coordenadas de **{cidade}** (ID `{estacao_id_manual}`) ainda não constam na tabela `estacoes_ciiagro_geo` "
            "do SQLite. Execute o script separado de preenchimento de latitude, longitude e altitude para popular o banco."
        )

    # --- CÁLCULO DAS DATAS / PERÍODOS DOS RECORDES E SECA MÁXIMA ---
    idx_rec_max = df_vis["t_max"].idxmax()
    val_rec_max = df_vis.loc[idx_rec_max, "t_max"]
    data_rec_max = df_vis.loc[idx_rec_max, "data"].strftime("%d/%m/%Y")
    dias_p90 = int(df_vis["dia_quente_extremo"].sum())

    idx_rec_min = df_vis["t_min"].idxmin()
    val_rec_min = df_vis.loc[idx_rec_min, "t_min"]
    data_rec_min = df_vis.loc[idx_rec_min, "data"].strftime("%d/%m/%Y")
    amp_media_val = df_vis["amplitude_termica"].mean()

    idx_max_cdd = df_vis["dias_secos_consecutivos"].idxmax()
    max_cdd_dias = int(df_vis.loc[idx_max_cdd, "dias_secos_consecutivos"])
    dt_fim_cdd = df_vis.loc[idx_max_cdd, "data"]
    if max_cdd_dias > 0:
        dt_ini_cdd = dt_fim_cdd - timedelta(days=max_cdd_dias - 1)
        periodo_cdd_str = f"{dt_ini_cdd.strftime('%d/%m/%Y')} a {dt_fim_cdd.strftime('%d/%m/%Y')}"
    else:
        periodo_cdd_str = "Sem período seco (<1mm)"

    # --- RESUMO / KPIs EXECUTIVOS (CHUVA IGNORA ANOS PARCIAIS) ---
    chuva_media_anual_hist, qtd_anos_completos_hist = calcular_chuva_media_anual_completa(df_vis)
    delta_chuva_label = (
        f"{qtd_anos_completos_hist} anos completos"
        if qtd_anos_completos_hist > 0
        else "Estimativa anualizada"
    )

    st.subheader("📊 Resumo Executivo do Período Selecionado")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "🌡️ T. Média",
        f"{df_vis['t_med'].mean():.1f} °C",
        f"Anomalia recente: {df_vis['anomalia_t_med'].tail(30).mean():+.2f} °C",
    )
    k2.metric(
        "🔥 Recorde T. Máx",
        f"{val_rec_max:.1f} °C",
        f"Em {data_rec_max} | ≥p90: {dias_p90}d",
    )
    k3.metric(
        "❄️ Recorde T. Mín",
        f"{val_rec_min:.1f} °C",
        f"Em {data_rec_min} | Amp: {amp_media_val:.1f}°C",
    )
    k4.metric(
        "💧 Umidade Média",
        f"{df_vis['umidade'].mean():.1f} %",
        "API Open-Meteo",
    )
    k5.metric(
        "🌧️ Chuva Média/Ano",
        f"{chuva_media_anual_hist:.0f} mm",
        delta_chuva_label,
    )
    k6.metric(
        "🏜️ Máx. Dias Secos",
        f"{max_cdd_dias} dias",
        periodo_cdd_str,
    )

    st.caption(
        "📌 **Como ler o resumo acima:** exibe a temperatura média e o desvio recente dos últimos 30 dias em relação "
        f"à climatologia da época do ano; o **Recorde de T. Máx** ocorreu em **{data_rec_max}** (com {dias_p90} dias "
        f"acima do percentil 90) e o **Recorde de T. Mín** ocorreu em **{data_rec_min}** (amplitude média de "
        f"{amp_media_val:.1f} °C); a **Umidade Média** é obtida diretamente da **API Open-Meteo** (sem cálculo por fórmula); a **Chuva Média/Ano** "
        "considera apenas anos completos; e o **Máx. Dias Secos** (< 1 mm) ocorreu no período de "
        f"**{periodo_cdd_str}**."
    )

    with st.expander("📡 Nota Metodológica: CIIAGRO, Complemento Open-Meteo e Umidade Relativa", expanded=False):
        st.markdown("""
- **Fonte principal (`CIIAGRO`):** coleta os dados históricos disponíveis no portal CIIAGRO Atemporal para a estação selecionada.
- **Complemento até hoje (`OPEN-METEO`):** quando a estação CIIAGRO ainda não possui publicação até a data de hoje, os dias faltantes são buscados na **API Open-Meteo** utilizando a **latitude e longitude** gravadas no banco SQLite para a cidade/estação.
- **Umidade Relativa (`UR`, em %):** buscada diretamente da **API Open-Meteo** (`relative_humidity_2m_mean`) sem cálculo por fórmula no script e persistida na coluna `umidade` do SQLite.
        """)

    with st.spinner("Gerando projeção LightGBM..."):
        prev_diaria, prev_mensal = gerar_previsao_lightgbm(
            df,
            anos_horizonte=horizonte_anos,
            fator_chuva=fator_chuva,
        )

    opcoes_abas = [
        "💡 Insights dos Dados",
        "1️⃣ Tendências Térmicas & Extremos",
        "2️⃣ Regime Hídrico & Secas",
        "3️⃣ Dinâmica Multivariada & Lags",
        "4️⃣ Aplicações (Saúde & Agro)",
        f"5️⃣ Previsão {horizonte_anos} Anos (LightGBM)",
        "🌾 Estratégia Agro",
        "📈 Tendência Mann-Kendall",
        "🗄️ Dados do Banco (SQLite)",
    ]
    st.markdown("---")
    aba_ativa = st.radio(
        "Navegação entre Módulos Analíticos:",
        options=opcoes_abas,
        horizontal=True,
        key="aba_ativa_observatorio",
        label_visibility="collapsed",
    )
    st.markdown("---")

    # ==========================================================================
    # ABA 0: INSIGHTS DOS DADOS
    # ==========================================================================
    if aba_ativa == opcoes_abas[0]:
        st.subheader("💡 Principais Insights Extraídos da Série Histórica e Projeção")
        st.caption(
            "📌 **Como usar esta aba:** reúne os achados mais relevantes calculados automaticamente sobre a janela "
            "filtrada e a projeção LightGBM para apoiar diagnósticos técnicos, agrícolas, ambientais ou epidemiológicos."
        )
        insights = gerar_insights_series(df_vis, prev_diaria, prev_mensal)
        for item in insights:
            with st.container(border=True):
                st.markdown(f"**{item['categoria']} — {item['titulo']}**")
                st.write(item["detalhe"])

    # ==========================================================================
    # ABA 1: TENDÊNCIAS TÉRMICAS E EXTREMOS
    # ==========================================================================
    elif aba_ativa == opcoes_abas[1]:
        st.subheader("Assimetria entre Mínimas e Máximas e Tendência Decenal")
        anual_t = df_vis.groupby("ano", as_index=False).agg(
            t_min=("t_min", "mean"),
            t_med=("t_med", "mean"),
            t_max=("t_max", "mean"),
            amplitude=("amplitude_termica", "mean"),
            dias_quentes=("dia_quente_extremo", "sum"),
            dias_frios=("dia_frio_extremo", "sum"),
        )

        c1, c2 = st.columns(2)
        with c1:
            fig_t = px.line(
                anual_t,
                x="ano",
                y=["t_max", "t_med", "t_min"],
                markers=True,
                title="Evolução Anual das Temperaturas Mínima, Média e Máxima (°C)",
                labels={"value": "Temperatura (°C)", "ano": "Ano", "variable": "Métrica"},
            )
            st.plotly_chart(fig_t, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** compara ano a ano as médias das temperaturas máximas, médias e mínimas. "
                "A distância vertical entre máxima e mínima reflete a amplitude térmica média; quando a mínima sobe mais "
                "rápido que a máxima, há redução da amplitude e noites/madrugadas relativamente mais quentes."
            )

        with c2:
            fig_ext = go.Figure()
            fig_ext.add_bar(x=anual_t["ano"], y=anual_t["dias_quentes"], name="Dias Quentes Extremos (≥ p90)", marker_color="#ef4444")
            fig_ext.add_bar(x=anual_t["ano"], y=anual_t["dias_frios"], name="Dias Frios Extremos (≤ p10)", marker_color="#3b82f6")
            fig_ext.update_layout(
                barmode="group",
                title="Frequência Anual de Eventos Térmicos Extremos",
                xaxis_title="Ano",
                yaxis_title="Número de Dias",
            )
            st.plotly_chart(fig_ext, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** conta em cada ano quantos dias ficaram acima do percentil 90 de temperatura "
                "máxima (calor extremo) ou abaixo do percentil 10 de temperatura mínima (frio extremo), permitindo ver se "
                "episódios extremos se tornaram mais frequentes."
            )

        mensal_anom = df_vis.groupby("ano_mes", as_index=False).agg(
            anomalia_t_med=("anomalia_t_med", "mean"),
        )
        fig_anom = px.bar(
            mensal_anom,
            x="ano_mes",
            y="anomalia_t_med",
            color="anomalia_t_med",
            color_continuous_scale="RdBu_r",
            title="Anomalia Mensal de Temperatura Média (Desvio da Climatologia do Período)",
            labels={"ano_mes": "Mês", "anomalia_t_med": "Anomalia (°C)"},
        )
        st.plotly_chart(fig_anom, use_container_width=True)
        st.caption(
            "📌 **Explicação do gráfico:** mostra o quanto cada mês ficou mais quente (valores positivos/tons quentes) "
            "ou mais frio/ameno (valores negativos/tons frios) em comparação à média histórica daquele mesmo dia do ano."
        )

    # ==========================================================================
    # ABA 2: REGIME HÍDRICO E BALANÇO DE UMIDADE
    # ==========================================================================
    elif aba_ativa == opcoes_abas[2]:
        st.subheader("Acumulado de Precipitação, Dias Secos Consecutivos (CDD) e Umidade")
        anual_h = df_vis.groupby("ano", as_index=False).agg(
            dias=("data", "count"),
            chuva_total=("precipitacao", "sum"),
            max_cdd=("dias_secos_consecutivos", "max"),
            dias_chuva_intensa=("chuva_intensa", "sum"),
            umidade_media=("umidade", "mean"),
        )
        anual_h["status_ano"] = np.where(anual_h["dias"] >= 350, "Ano completo", "Ano parcial")

        col_h1, col_h2 = st.columns(2)
        with col_h1:
            fig_ch = px.bar(
                anual_h,
                x="ano",
                y="chuva_total",
                color="status_ano",
                text_auto=".0f",
                title="Precipitação Total Acumulada por Ano (mm) — Com Destaque de Anos Parciais",
                labels={"ano": "Ano", "chuva_total": "Precipitação (mm)", "status_ano": "Cobertura"},
            )
            if chuva_media_anual_hist > 0:
                fig_ch.add_hline(
                    y=chuva_media_anual_hist,
                    line_dash="dash",
                    line_color="#1d4ed8",
                    annotation_text=f"Média anos completos: {chuva_media_anual_hist:.0f} mm",
                )
            st.plotly_chart(fig_ch, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** exibe o volume total de chuva (em mm) acumulado em cada ano, diferenciando "
                "anos completos de anos parciais. A linha tracejada mostra a média anual calculada apenas sobre anos completos."
            )

        with col_h2:
            fig_cdd = px.line(
                anual_h,
                x="ano",
                y=["max_cdd", "dias_chuva_intensa"],
                markers=True,
                title="Máximo de Dias Secos Consecutivos vs. Dias de Chuva Intensa (≥ p95)",
                labels={"ano": "Ano", "value": "Dias", "variable": "Indicador"},
            )
            st.plotly_chart(fig_cdd, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** contrapõe a maior sequência de dias secos (<1 mm) no ano ao número de "
                "dias com chuva intensa (≥ percentil 95), evidenciando períodos de estiagem e concentração de chuvas."
            )

        piv_chuva = df_vis.pivot_table(index="mes", columns="ano", values="precipitacao", aggfunc="sum")
        fig_heat = px.imshow(
            piv_chuva,
            text_auto=".0f",
            aspect="auto",
            color_continuous_scale="Blues",
            title="Mapa de Calor Sazonal: Precipitação Mensal (mm) por Ano",
            labels={"x": "Ano", "y": "Mês", "color": "Chuva (mm)"},
        )
        st.plotly_chart(fig_heat, use_container_width=True)
        st.caption(
            "📌 **Explicação do mapa de calor:** cada célula cruza mês (linhas) e ano (colunas) com a chuva mensal em mm. "
            "Tons mais escuros indicam meses mais chuvosos e tons claros indicam estação seca, revelando atrasos ou "
            "antecipações no regime de chuvas."
        )

    # ==========================================================================
    # ABA 3: DINÂMICA MULTIVARIADA, CLUSTERS E LAGS
    # ==========================================================================
    elif aba_ativa == opcoes_abas[3]:
        st.subheader("Regimes Climáticos (Clusterização K-Means) e Efeitos Defasados (Lags)")
        regimes_df = classificar_regimes_climaticos(df_vis)

        c_m1, c_m2 = st.columns(2)
        with c_m1:
            fig_clu = px.scatter(
                regimes_df,
                x="t_med",
                y="umidade",
                size="precipitacao",
                color="regime",
                hover_data=["ano_mes", "precipitacao"],
                title="Classificação de Regimes Mensais (Temperatura × Umidade × Chuva)",
                labels={"t_med": "Temperatura Média (°C)", "umidade": "Umidade Relativa (%)"},
            )
            st.plotly_chart(fig_clu, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** agrupa os meses em perfis climáticos semelhantes (via K-Means) usando "
                "temperatura média, umidade relativa e precipitação (representada pelo tamanho dos pontos)."
            )

        with c_m2:
            corr_cols = [
                "t_min", "t_med", "t_max", "amplitude_termica",
                "umidade", "precipitacao", "chuva_acum_14d", "chuva_acum_30d",
            ]
            corr = df_vis[corr_cols].corr()
            fig_corr = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Matriz de Correlação Multivariada (Incluindo Acumulados Defasados)",
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            st.caption(
                "📌 **Explicação da matriz:** mede a associação linear entre variáveis climáticas (valores próximos de +1 "
                "indicam variação conjunta no mesmo sentido; próximos de -1 indicam sentido oposto; próximos de 0 indicam "
                "baixa relação linear)."
            )

        fig_lag = go.Figure()
        fig_lag.add_trace(go.Scatter(x=df_vis["data"], y=df_vis["chuva_acum_14d"], name="Chuva Acum. 14d (mm)", line=dict(color="#0284c7")))
        fig_lag.add_trace(go.Scatter(x=df_vis["data"], y=df_vis["chuva_acum_30d"], name="Chuva Acum. 30d (mm)", line=dict(color="#1e3a8a")))
        fig_lag.update_layout(title="Inércia Hídrica: Acumulados Móveis de 14 e 30 Dias", yaxis_title="Precipitação Acumulada (mm)")
        st.plotly_chart(fig_lag, use_container_width=True)
        st.caption(
            "📌 **Explicação do gráfico:** mostra a chuva acumulada nos últimos 14 e 30 dias em cada data, capturando a "
            "persistência da umidade no solo e nos criadouros/reservatórios além de um único dia de chuva."
        )

    # ==========================================================================
    # ABA 4: APLICAÇÕES PRÁTICAS (HISTÓRICO + PREVISÃO 3 ANOS SUBSEQUENTES)
    # ==========================================================================
    elif aba_ativa == opcoes_abas[4]:
        st.subheader(f"Índices Aplicados: Favorabilidade Bioclimática, Graus-Dia e Estresse Seco (Histórico + Previsão +{horizonte_anos} Anos)")
        st.caption(
            "📌 **Série contínua com previsão LightGBM:** todos os gráficos e tabelas desta aba combinam os dados "
            f"observados com a projeção dos **{horizonte_anos} anos subsequentes** gerada pelo LightGBM."
        )
        renderizar_explicacao_e_legenda_indices()

        hist_app_recente = df_vis.tail(730)[["data", "indice_favorabilidade_bio", "indice_estresse_seco"]].copy()
        prev_app = prev_diaria[["data", "indice_favorabilidade_bio", "indice_estresse_seco"]].copy()

        col_a1, col_a2 = st.columns(2)
        with col_a1:
            fig_bio = go.Figure()
            fig_bio.add_trace(go.Scatter(
                x=hist_app_recente["data"],
                y=hist_app_recente["indice_favorabilidade_bio"],
                name="Histórico (Últimos 2 Anos)",
                line=dict(color="#0284c7"),
            ))
            fig_bio.add_trace(go.Scatter(
                x=prev_app["data"],
                y=prev_app["indice_favorabilidade_bio"],
                name=f"Previsão LightGBM (+{horizonte_anos} Anos)",
                line=dict(color="#10b981", dash="dash"),
            ))
            fig_bio.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Limiar Alto Risco (70)")
            fig_bio.update_layout(
                title=f"Índice de Favorabilidade Bioclimática (Histórico + Previsão {horizonte_anos} Anos)",
                xaxis_title="Data",
                yaxis_title="Índice (0–100)",
            )
            st.plotly_chart(fig_bio, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** combina temperatura média de 14 dias (faixa ótima ~26 °C), umidade de "
                "14 dias e chuva acumulada em 14 dias em uma escala de 0 a 100, conectando os últimos 2 anos históricos "
                f"(linha azul) com a projeção dos próximos {horizonte_anos} anos (linha verde tracejada); valores ≥ 70 "
                "sinalizam alto risco bioclimático."
            )

        with col_a2:
            fig_sec = go.Figure()
            fig_sec.add_trace(go.Scatter(
                x=hist_app_recente["data"],
                y=hist_app_recente["indice_estresse_seco"],
                name="Histórico (Últimos 2 Anos)",
                line=dict(color="#9a3412"),
            ))
            fig_sec.add_trace(go.Scatter(
                x=prev_app["data"],
                y=prev_app["indice_estresse_seco"],
                name=f"Previsão LightGBM (+{horizonte_anos} Anos)",
                line=dict(color="#f97316", dash="dash"),
            ))
            fig_sec.update_layout(
                title=f"Índice de Estresse Térmico-Hídrico Seco (Histórico + Previsão {horizonte_anos} Anos)",
                xaxis_title="Data",
                yaxis_title="Índice (0–100)",
            )
            st.plotly_chart(fig_sec, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** cresce quando temperaturas máximas elevadas coincidem com baixa umidade "
                "relativa, destacando períodos históricos (marrom) e projetados (laranja tracejado) de maior demanda "
                "evaporativa e estresse térmico/hídrico."
            )

        gd_hist_anual = df_vis.groupby("ano", as_index=False).agg(
            graus_dia_base10=("graus_dia_base10", "sum"),
            bio_medio=("indice_favorabilidade_bio", "mean"),
            estresse_medio=("indice_estresse_seco", "mean"),
            dias=("data", "count"),
        )
        gd_hist_anual["Origem"] = "Histórico"

        prev_tmp_gd = prev_diaria.copy()
        prev_tmp_gd["graus_dia_base10"] = np.maximum(0.0, prev_tmp_gd["t_med"] - 10.0)
        gd_prev_anual = prev_tmp_gd.groupby("ano", as_index=False).agg(
            graus_dia_base10=("graus_dia_base10", "sum"),
            bio_medio=("indice_favorabilidade_bio", "mean"),
            estresse_medio=("indice_estresse_seco", "mean"),
            dias=("data", "count"),
        )
        gd_prev_anual["Origem"] = f"Previsão LightGBM (+{horizonte_anos} Anos)"

        gd_combinado = pd.concat([gd_hist_anual, gd_prev_anual], ignore_index=True)
        gd_combinado["ano_str"] = gd_combinado["ano"].astype(str) + np.where(
            gd_combinado["Origem"].str.startswith("Previsão"), " (Prev.)", ""
        )

        fig_gd = px.bar(
            gd_combinado,
            x="ano_str",
            y="graus_dia_base10",
            color="Origem",
            text_auto=".0f",
            color_discrete_map={
                "Histórico": "#2563eb",
                f"Previsão LightGBM (+{horizonte_anos} Anos)": "#f59e0b",
            },
            title=f"Acúmulo Anual de Graus-Dia (Base 10 °C) — Histórico + Previsão ({horizonte_anos} Anos)",
            labels={"ano_str": "Ano", "graus_dia_base10": "Graus-Dia Acumulados"},
        )
        st.plotly_chart(fig_gd, use_container_width=True)
        st.caption(
            "📌 **Explicação do gráfico:** soma o excesso térmico diário acima de 10 °C ao longo de cada ano histórico "
            "(azul) e dos anos subsequentes projetados pelo LightGBM (âmbar), permitindo acompanhar o ritmo térmico "
            "de desenvolvimento de plantas e organismos."
        )

        st.markdown(f"**📋 Tabela Consolidada de Índices Aplicados (Histórico + Previsão {horizonte_anos} Anos):**")
        tabela_app_anual = gd_combinado[["ano", "Origem", "dias", "graus_dia_base10", "bio_medio", "estresse_medio"]].copy()
        tabela_app_anual.columns = [
            "Ano", "Origem", "Dias", "Graus-Dia Base 10",
            "Favorabilidade Bioclimática Méd.", "Estresse Térmico-Hídrico Seco Méd.",
        ]
        st.dataframe(tabela_app_anual.round(1), hide_index=True, use_container_width=True)
        st.caption(
            "📌 **Como ler esta tabela:** reúne ano a ano (histórico e projeção LightGBM) os dias contabilizados, "
            "o acúmulo térmico em Graus-Dia (Base 10 °C) e as médias anuais dos índices de favorabilidade bioclimática e estresse seco."
        )

    # ==========================================================================
    # ABA 5: PREVISÃO COM LIGHTGBM
    # ==========================================================================
    elif aba_ativa == opcoes_abas[5]:
        st.subheader(f"Projeção Climática com LightGBM — Próximos {horizonte_anos} Anos")
        st.caption(
            "📌 **Como ler esta seção de previsões:** o LightGBM projeta temperatura, umidade e precipitação "
            "respeitando a sazonalidade anual e o regime pluviométrico histórico (calibrado apenas sobre anos completos); "
            "a partir dessas variáveis projetadas (com continuidade da janela de 14 dias da base histórica), também são "
            "estimados o **Índice de Favorabilidade Bioclimática** e o **Índice de Estresse Térmico e Hídrico Seco**."
        )

        chuva_anual_proj_comp, qtd_anos_proj_comp = calcular_chuva_media_anual_completa(prev_diaria)
        label_anos_proj = (
            f"{qtd_anos_proj_comp} anos completos"
            if qtd_anos_proj_comp > 0
            else "Estimativa anualizada"
        )

        p_k1, p_k2, p_k3, p_k4 = st.columns(4)
        p_k1.metric("🌡️ T. Média Projetada", f"{prev_mensal['t_med'].mean():.1f} °C")
        p_k2.metric("🌧️ Chuva Média Anual Proj.", f"{chuva_anual_proj_comp:.0f} mm", label_anos_proj)
        p_k3.metric("🌿 Favorabilidade Bioclimática Proj.", f"{prev_mensal['indice_favorabilidade_bio'].mean():.1f} / 100")
        p_k4.metric("🔥 Estresse Térmico-Hídrico Seco Proj.", f"{prev_mensal['indice_estresse_seco'].mean():.1f} / 100")
        st.caption(
            "📌 **Explicação dos cartões de resumo da previsão:** apresentam a média projetada no horizonte selecionado "
            "para temperatura média, volume anual de chuva (**considerando apenas anos completos, ≥ 350 dias**), "
            "favorabilidade bioclimática (0–100) e estresse térmico-hídrico seco (0–100)."
        )

        renderizar_explicacao_e_legenda_indices()

        hist_mensal = df.groupby("ano_mes", as_index=False).agg(
            t_med=("t_med", "mean"),
            t_min=("t_min", "mean"),
            t_max=("t_max", "mean"),
            umidade=("umidade", "mean"),
            precipitacao=("precipitacao", "sum"),
            indice_favorabilidade_bio=("indice_favorabilidade_bio", "mean"),
            indice_estresse_seco=("indice_estresse_seco", "mean"),
        )

        fig_prev_t = go.Figure()
        fig_prev_t.add_trace(go.Scatter(
            x=hist_mensal["ano_mes"], y=hist_mensal["t_med"],
            name="T. Média Histórica (°C)", line=dict(color="#1f2937")
        ))
        fig_prev_t.add_trace(go.Scatter(
            x=prev_mensal["ano_mes"], y=prev_mensal["t_med"],
            name="T. Média Prevista LightGBM (°C)", line=dict(color="#dc2626", dash="dash")
        ))
        fig_prev_t.add_trace(go.Scatter(
            x=list(prev_mensal["ano_mes"]) + list(prev_mensal["ano_mes"][::-1]),
            y=list(prev_mensal["t_med_p90"]) + list(prev_mensal["t_med_p10"][::-1]),
            fill="toself",
            fillcolor="rgba(220, 38, 38, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Faixa de Incerteza P10–P90",
        ))
        fig_prev_t.update_layout(
            title=f"Série Histórica + Projeção LightGBM de Temperatura Média ({horizonte_anos} Anos)",
            xaxis_title="Ano-Mês",
            yaxis_title="Temperatura Média (°C)",
        )
        st.plotly_chart(fig_prev_t, use_container_width=True)
        st.caption(
            "📌 **Explicação do gráfico (Temperatura Média Projetada):** conecta a temperatura média mensal observada "
            "à projeção do LightGBM (linha tracejada vermelha) com faixa sombreada entre os percentis 10 e 90 dos resíduos "
            "históricos, permitindo avaliar o ciclo quente/frio e a margem de incerteza."
        )

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            fig_prev_ch = px.bar(
                prev_mensal,
                x="ano_mes",
                y="precipitacao",
                color="ano",
                title=f"Precipitação Mensal Projetada — LightGBM (+{horizonte_anos} Anos)",
                labels={"ano_mes": "Mês", "precipitacao": "Precipitação (mm)"},
            )
            st.plotly_chart(fig_prev_ch, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico (Precipitação Mensal Projetada):** distribui a chuva projetada mês a mês "
                "conforme a sazonalidade aprendida pelo LightGBM e o fator de cenário de chuva ajustado na barra lateral."
            )

        with col_p2:
            resumo_prev_anual = (
                prev_diaria.groupby("ano", as_index=False)
                .agg(
                    dias_proj=("data", "count"),
                    t_min_media=("t_min", "mean"),
                    t_med_media=("t_med", "mean"),
                    t_max_media=("t_max", "mean"),
                    umidade_media=("umidade", "mean"),
                    chuva_anual_mm=("precipitacao", "sum"),
                    favorabilidade_bio_med=("indice_favorabilidade_bio", "mean"),
                    estresse_seco_med=("indice_estresse_seco", "mean"),
                )
            )
            resumo_prev_anual["tipo_periodo"] = np.where(
                resumo_prev_anual["dias_proj"] >= 350, "Ano completo", "Ano parcial"
            )
            st.markdown("**Resumo Anual Projetado:**")
            st.dataframe(resumo_prev_anual.round(1), hide_index=True, use_container_width=True)
            st.caption(
                "📌 **Como ler esta tabela (Resumo Anual Projetado):** resume por ano os dias projetados (`dias_proj`), "
                "médias térmicas, umidade média, chuva anual em mm, média do Índice de Favorabilidade Bioclimática, "
                "média do Índice de Estresse Térmico-Hídrico Seco e o alerta `tipo_periodo` (anos parciais não entram "
                "no cálculo da média anual do cartão superior)."
            )

        st.divider()
        st.subheader("🌿 Previsão do Índice de Favorabilidade Bioclimática e 🔥 Índice de Estresse Térmico-Hídrico Seco")

        col_idx1, col_idx2 = st.columns(2)
        with col_idx1:
            fig_prev_bio = go.Figure()
            fig_prev_bio.add_trace(go.Scatter(
                x=hist_mensal.tail(36)["ano_mes"],
                y=hist_mensal.tail(36)["indice_favorabilidade_bio"],
                name="Favorabilidade Histórica (Últimos 36 Meses)",
                line=dict(color="#0f766e"),
            ))
            fig_prev_bio.add_trace(go.Scatter(
                x=prev_mensal["ano_mes"],
                y=prev_mensal["indice_favorabilidade_bio"],
                name="Favorabilidade Prevista LightGBM",
                line=dict(color="#10b981", dash="dash"),
            ))
            fig_prev_bio.add_trace(go.Scatter(
                x=list(prev_mensal["ano_mes"]) + list(prev_mensal["ano_mes"][::-1]),
                y=list(prev_mensal["indice_favorabilidade_bio_p90"]) + list(prev_mensal["indice_favorabilidade_bio_p10"][::-1]),
                fill="toself",
                fillcolor="rgba(16, 185, 129, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Faixa P10–P90",
            ))
            fig_prev_bio.add_hline(y=70, line_dash="dot", line_color="#ef4444", annotation_text="Limiar Alto Risco (70)")
            fig_prev_bio.update_layout(
                title=f"Previsão do Índice de Favorabilidade Bioclimática (+{horizonte_anos} Anos)",
                xaxis_title="Ano-Mês",
                yaxis_title="Índice (0–100)",
            )
            st.plotly_chart(fig_prev_bio, use_container_width=True)
            st.caption(
                "📌 **Explicação da previsão e do gráfico (Índice de Favorabilidade Bioclimática):** projeta em escala "
                "de 0 a 100 a combinação de temperatura média de 14 dias (faixa ótima ~26 °C), umidade média de 14 dias "
                "e chuva acumulada em 14 dias. Valores ≥ 70 (faixa Laranja/Vermelha na legenda) indicam janelas sazonais "
                "mais favoráveis à proliferação de vetores, pragas agrícolas e agentes fúngicos."
            )

        with col_idx2:
            fig_prev_est = go.Figure()
            fig_prev_est.add_trace(go.Scatter(
                x=hist_mensal.tail(36)["ano_mes"],
                y=hist_mensal.tail(36)["indice_estresse_seco"],
                name="Estresse Seco Histórico (Últimos 36 Meses)",
                line=dict(color="#9a3412"),
            ))
            fig_prev_est.add_trace(go.Scatter(
                x=prev_mensal["ano_mes"],
                y=prev_mensal["indice_estresse_seco"],
                name="Estresse Seco Previsto LightGBM",
                line=dict(color="#ea580c", dash="dash"),
            ))
            fig_prev_est.add_trace(go.Scatter(
                x=list(prev_mensal["ano_mes"]) + list(prev_mensal["ano_mes"][::-1]),
                y=list(prev_mensal["indice_estresse_seco_p90"]) + list(prev_mensal["indice_estresse_seco_p10"][::-1]),
                fill="toself",
                fillcolor="rgba(234, 88, 12, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Faixa P10–P90",
            ))
            fig_prev_est.update_layout(
                title=f"Previsão do Índice de Estresse Térmico e Hídrico Seco (+{horizonte_anos} Anos)",
                xaxis_title="Ano-Mês",
                yaxis_title="Índice (0–100)",
            )
            st.plotly_chart(fig_prev_est, use_container_width=True)
            st.caption(
                "📌 **Explicação da previsão e do gráfico (Índice de Estresse Térmico e Hídrico Seco):** projeta em escala "
                "de 0 a 100 a coincidência entre temperaturas máximas elevadas (>25 °C) e baixa umidade relativa (<80%). "
                "Consulte a tabela-legenda acima para interpretar cada faixa de severidade."
            )

        st.markdown("**Resumo Mensal Projetado (Incluindo os Índices):**")
        st.dataframe(
            prev_mensal[[
                "ano_mes", "t_min", "t_med", "t_max", "umidade", "precipitacao",
                "indice_favorabilidade_bio", "indice_estresse_seco",
            ]].round(1),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "📌 **Como ler esta tabela (Resumo Mensal Projetado):** detalha mês a mês as variáveis meteorológicas "
            "previstas e os dois índices calculados, facilitando identificar exatamente quais meses de cada ano "
            "concentram maior favorabilidade bioclimática ou maior estresse térmico e hídrico seco."
        )

        st.markdown("**Amostra da Previsão Diária (Primeiros 30 dias projetados):**")
        st.dataframe(
            prev_diaria[[
                "data", "t_min", "t_med", "t_max", "umidade", "precipitacao",
                "indice_favorabilidade_bio", "indice_estresse_seco",
            ]].head(30),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "📌 **Como ler esta tabela (Amostra da Previsão Diária):** mostra os primeiros 30 dias da projeção "
            "diária com as variáveis climáticas e os dois índices derivados dia a dia."
        )

        col_dl1, col_dl2 = st.columns(2)
        col_dl1.download_button(
            "⬇️ Baixar Histórico Completo (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"historico_clima_{cidade.lower()}_2016_hoje.csv",
            mime="text/csv",
            use_container_width=True,
        )
        col_dl2.download_button(
            f"⬇️ Baixar Previsão {horizonte_anos} Anos LightGBM (CSV)",
            data=prev_diaria.to_csv(index=False).encode("utf-8"),
            file_name=f"previsao_lgbm_{cidade.lower()}_{horizonte_anos}_anos.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # ==========================================================================
    # ABA 6: ESTRATÉGIA AGRO (INTELIGÊNCIA AGROMETEOROLÓGICA)
    # ==========================================================================
    elif aba_ativa == opcoes_abas[6]:
        st.subheader(f"🌾 Inteligência Estratégica para o Agronegócio — {cidade.upper()} (Histórico + Previsão {horizonte_anos} Anos)")
        st.caption(
            "📌 **Como usar esta aba:** traduz os dados meteorológicos e a projeção dos "
            f"**{horizonte_anos} anos subsequentes (LightGBM)** em indicadores práticos para tomada de decisão no campo — "
            "planejamento de janela de plantio e colheita, balanço hídrico (Chuva vs. Evapotranspiração), janelas ideais "
            "de pulverização, acúmulo térmico (Graus-Dia) e alertas fitossanitários."
        )

        agro_res = gerar_analise_estrategica_agro(df_vis, prev_diaria=prev_diaria, horizonte_anos=horizonte_anos)
        df_ag = agro_res["df_ag"]
        cal_mensal = agro_res["cal_mensal"]
        resumo_anual_agro = agro_res["resumo_anual_agro"]

        n_anos_vis = max(1, df_ag["ano"].nunique())
        saldo_anual_med = df_ag["balanco_hidrico"].sum() / n_anos_vis
        dias_pulv_ano = df_ag["janela_pulverizacao"].sum() / n_anos_vis
        dias_fungo_ano = df_ag["risco_fungico_dia"].sum() / n_anos_vis
        dias_flor_ano = df_ag["estresse_floracao"].sum() / n_anos_vis

        ak1, ak2, ak3, ak4 = st.columns(4)
        ak1.metric(
            "💧 Balanço Hídrico Anual Méd.",
            f"{saldo_anual_med:+.0f} mm/ano",
            "Chuva menos Evapotranspiração (ETo)",
        )
        ak2.metric(
            "🚜 Dias Favoráveis Pulverização/Ano",
            f"{dias_pulv_ano:.0f} dias",
            "Sem chuva, UR 55–85%, Tmáx ≤ 32°C",
        )
        ak3.metric(
            "🍄 Dias Alerta Fúngico/Ano",
            f"{dias_fungo_ano:.0f} dias",
            "UR ≥ 75% e Tméd 20–28,5°C",
        )
        ak4.metric(
            "🌡️ Dias Estresse Floração/Ano",
            f"{dias_flor_ano:.0f} dias",
            "Tmáx ≥ 34 °C (abortamento/escaldadura)",
        )
        st.caption(
            "📌 **Explicação dos cartões Agro:** o **Balanço Hídrico** mostra se a chuva anual supera ou fica abaixo "
            "da demanda atmosférica (ETo); **Dias Favoráveis à Pulverização** quantifica dias ideais para aplicação de "
            "defensivos/foliares sem deriva por baixa umidade, lavagem por chuva ou evaporação rápida; **Alerta Fúngico** "
            "indica dias propícios a doenças foliares; e **Estresse na Floração** aponta picos de calor crítico (≥ 34 °C)."
        )

        col_ag1, col_ag2 = st.columns(2)
        with col_ag1:
            fig_bh = go.Figure()
            fig_bh.add_bar(
                x=cal_mensal["mes_nome"],
                y=cal_mensal["chuva_mensal_med"],
                name="Precipitação Média (mm)",
                marker_color="#2563eb",
            )
            fig_bh.add_scatter(
                x=cal_mensal["mes_nome"],
                y=cal_mensal["eto_mensal_med"],
                name="Evapotranspiração ETo (mm)",
                mode="lines+markers",
                line=dict(color="#dc2626", width=3),
            )
            fig_bh.update_layout(
                title="Balanço Hídrico Mensal: Precipitação vs. Evapotranspiração (ETo)",
                xaxis_title="Mês",
                yaxis_title="Lâmina de Água (mm/mês)",
            )
            st.plotly_chart(fig_bh, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** quando a barra azul (Chuva) supera a linha vermelha (ETo), há recarga "
                "de umidade no solo (janela segura para plantio e desenvolvimento). Quando a linha vermelha fica acima "
                "da barra azul, há déficit hídrico — exigindo irrigação suplementar ou planejamento de colheita."
            )

        with col_ag2:
            fig_op = go.Figure()
            fig_op.add_bar(
                x=cal_mensal["mes_nome"],
                y=cal_mensal["dias_bons_pulverizacao"],
                name="Dias Bons p/ Pulverização",
                marker_color="#16a34a",
            )
            fig_op.add_bar(
                x=cal_mensal["mes_nome"],
                y=cal_mensal["dias_alerta_fungico"],
                name="Dias Alerta Fúngico",
                marker_color="#eab308",
            )
            fig_op.add_bar(
                x=cal_mensal["mes_nome"],
                y=cal_mensal["dias_calor_floracao"],
                name="Dias Calor Crítico (≥34°C)",
                marker_color="#ef4444",
            )
            fig_op.update_layout(
                barmode="group",
                title="Calendário Operacional Médio (Dias/Mês por Condição Agronômica)",
                xaxis_title="Mês",
                yaxis_title="Média de Dias no Mês",
            )
            st.plotly_chart(fig_op, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** compara mês a mês quantos dias oferecem condições seguras para pulverização "
                "(verde), quantos exigem monitoramento preventivo de fungos (amarelo) e quantos apresentam risco de "
                "estresse térmico severo em flores/frutos (vermelho)."
            )

        fig_gdd_agro = go.Figure()
        fig_gdd_agro.add_bar(
            x=resumo_anual_agro["ano_label"],
            y=resumo_anual_agro["gdd_base10"],
            name="Graus-Dia Base 10 °C (Soja, Milho, Citros)",
            marker_color="#0d9488",
        )
        fig_gdd_agro.add_bar(
            x=resumo_anual_agro["ano_label"],
            y=resumo_anual_agro["gdd_base15"],
            name="Graus-Dia Base 15 °C (Cana-de-Açúcar, Café)",
            marker_color="#f59e0b",
        )
        fig_gdd_agro.update_layout(
            barmode="group",
            title=f"Acúmulo Anual de Unidades Térmicas (Base 10 °C e 15 °C) — Histórico + Previsão ({horizonte_anos} Anos)",
            xaxis_title="Ano (Histórico e Previsão)",
            yaxis_title="Graus-Dia Acumulados (°C·dia)",
        )
        st.plotly_chart(fig_gdd_agro, use_container_width=True)
        st.caption(
            "📌 **Explicação do gráfico:** mostra a energia térmica acumulada anualmente para culturas de clima "
            "temperado/subtropical (Base 10 °C) e culturas tropicais exigentes em calor como cana e café (Base 15 °C). "
            "Anos com maior acúmulo aceleram o ciclo fenológico e antecipam o ponto de colheita."
        )

        st.markdown("**📅 Calendário Estratégico Mensal para Planejamento Agrícola:**")
        tabela_cal_agro = cal_mensal[[
            "mes_nome", "chuva_mensal_med", "eto_mensal_med", "saldo_hidrico_med",
            "t_min_med", "t_max_med", "dias_bons_pulverizacao", "dias_alerta_fungico",
            "estrategia_sugerida",
        ]].copy()
        tabela_cal_agro.columns = [
            "Mês", "Chuva Méd (mm)", "ETo Méd (mm)", "Saldo Hídrico (mm)",
            "Tmín Méd (°C)", "Tmáx Méd (°C)", "Dias Pulverização", "Dias Alerta Fungo",
            "Diretriz Estratégica",
        ]
        st.dataframe(tabela_cal_agro.round(1), hide_index=True, use_container_width=True)
        st.caption(
            "📌 **Como ler esta tabela (Calendário Estratégico Mensal):** consolida a climatologia mensal da estação "
            "com saldo hídrico, extremos térmicos médios, dias úteis de pulverização, pressão fúngica e uma diretriz "
            "operacional sugerida para cada mês do ano."
        )

        st.markdown(f"**📊 Histórico e Previsão ({horizonte_anos} Anos) de Indicadores Agrometeorológicos:**")
        tabela_anual_agro = resumo_anual_agro[[
            "ano", "origem_serie", "dias", "chuva_mm", "eto_mm", "balanco_mm",
            "gdd_base10", "gdd_base15", "dias_pulverizacao", "dias_risco_fungico",
            "dias_calor_34c", "dias_frio_7c",
        ]].copy()
        tabela_anual_agro.columns = [
            "Ano", "Origem", "Dias Reg.", "Chuva (mm)", "ETo (mm)", "Saldo Hídrico (mm)",
            "GDD Base 10", "GDD Base 15", "Dias Pulveriz.", "Dias Fungo",
            "Dias ≥34°C", "Dias ≤7°C",
        ]
        st.dataframe(tabela_anual_agro.round(1), hide_index=True, use_container_width=True)
        st.caption(
            "📌 **Como ler esta tabela (Histórico Anual Agro):** permite comparar safras e anos-calendário quanto à "
            "disponibilidade hídrica líquida, energia térmica acumulada e ocorrência de dias críticos de manejo."
        )

        st.download_button(
            "⬇️ Baixar Calendário Estratégico Agro (CSV)",
            data=tabela_cal_agro.to_csv(index=False).encode("utf-8"),
            file_name=f"estrategia_agro_{cidade.lower()}.csv",
            mime="text/csv",
        )

        # ======================================================================
        # SEÇÃO PERSONALIZADA POR CULTURA AGRÍCOLA
        # ======================================================================
        st.divider()
        st.subheader("🌱 Análise Estratégica Personalizada por Cultura")
        st.caption(
            "📌 **Como usar esta seção:** selecione uma cultura agrícola abaixo para recalcular o balanço hídrico "
            "específico da cultura ($ET_c = ET_o \\times K_c$), o acúmulo de Graus-Dia na temperatura-base da espécie, "
            "o índice mensal de adequação climática, alertas térmicos/fitossanitários e recomendações de manejo."
        )

        cultura_selecionada = st.selectbox(
            "Escolha a cultura de interesse para análise detalhada:",
            options=list(PERFIS_CULTURAS_AGRO.keys()),
            index=0,
            key="select_cultura_agro_persistente",
        )

        res_cult = gerar_analise_cultura_especifica(df_ag, cultura_selecionada)
        perfil_c = res_cult["perfil"]
        cal_cult = res_cult["cal_cult"]
        anual_cult = res_cult["anual_cult"]
        kpis_c = res_cult["kpis"]

        st.info(
            f"{perfil_c['icone']} **Parâmetros Agronômicos de Referência — {cultura_selecionada}:** "
            f"**$T_{{base}}$:** {perfil_c['t_base']:.1f} °C | "
            f"**Faixa Ótima:** {perfil_c['t_otima_min']:.0f}–{perfil_c['t_otima_max']:.0f} °C | "
            f"**Calor Crítico:** ≥ {perfil_c['t_critica_calor']:.0f} °C | "
            f"**Frio Crítico:** ≤ {perfil_c['t_critica_frio']:.0f} °C | "
            f"**Coef. Cultura ($K_c$ médio):** {perfil_c['kc_medio']:.2f} | "
            f"**Ciclo Térmico:** {perfil_c['gdd_ciclo']:.0f} GDD"
        )

        ck1, ck2, ck3, ck4, ck5 = st.columns(5)
        ck1.metric(
            f"💧 Saldo Hídrico ({cultura_selecionada})",
            f"{kpis_c['saldo_cult_anual']:+.0f} mm/ano",
            f"ETc média: {kpis_c['etc_anual_med']:.0f} mm/ano",
        )
        ck2.metric(
            f"🌡️ GDD Anual (Base {perfil_c['t_base']:.1f}°C)",
            f"{kpis_c['gdd_anual_med']:.0f} GDD",
            f"≈ {kpis_c['ciclos_med']:.2f} ciclos/ano",
        )
        ck3.metric(
            "🎯 Adequação Climática Méd.",
            f"{kpis_c['adequacao_media']:.1f} / 100",
            f"Ótimo: {kpis_c['dias_conforto_med']:.0f} dias/ano",
        )
        ck4.metric(
            f"🔥 Estresse Calor (≥{perfil_c['t_critica_calor']:.0f}°C)",
            f"{kpis_c['dias_calor_med']:.1f} dias/ano",
            "Risco fisiológico/florada",
        )
        ck5.metric(
            "🍄 Pressão Fitossanitária",
            f"{kpis_c['dias_sanit_med']:.0f} dias/ano",
            "UR ≥ 75% na faixa ótima",
        )
        st.caption(
            f"📌 **Explicação dos cartões da cultura ({cultura_selecionada}):** exibem o saldo hídrico específico "
            f"(Chuva menos $ET_c$), os Graus-Dia acumulados acima de $T_{{base}} = {perfil_c['t_base']:.1f}\\text{{ °C}}$, "
            "a adequação climática média mensal (0–100), os dias críticos de calor extremo para a espécie e os dias "
            "favoráveis às principais doenças/pragas da cultura."
        )

        st.markdown(f"### 💡 Insights Estratégicos para **{cultura_selecionada}**")
        for ins_c in res_cult["insights_cultura"]:
            with st.container(border=True):
                st.markdown(f"**{ins_c['titulo']}**")
                st.write(ins_c["texto"])

        col_cg1, col_cg2 = st.columns(2)
        with col_cg1:
            fig_cult_bh = go.Figure()
            fig_cult_bh.add_bar(
                x=cal_cult["mes_nome"],
                y=cal_cult["chuva_med"],
                name="Precipitação Média (mm)",
                marker_color="#2563eb",
            )
            fig_cult_bh.add_scatter(
                x=cal_cult["mes_nome"],
                y=cal_cult["etc_med"],
                name=f"Demanda da Cultura ETc (Kc={perfil_c['kc_medio']:.2f})",
                mode="lines+markers",
                line=dict(color="#dc2626", width=3),
            )
            fig_cult_bh.update_layout(
                title=f"Balanço Hídrico da Cultura: Chuva vs. ETc — {cultura_selecionada}",
                xaxis_title="Mês",
                yaxis_title="Lâmina de Água (mm/mês)",
            )
            st.plotly_chart(fig_cult_bh, use_container_width=True)
            st.caption(
                f"📌 **Explicação do gráfico:** compara a chuva média mensal (azul) com a evapotranspiração real "
                f"da cultura $ET_c$ (linha vermelha). Meses em que a linha vermelha supera a barra azul indicam "
                f"déficit hídrico específico para **{cultura_selecionada}**."
            )

        with col_cg2:
            fig_cult_adeq = px.bar(
                cal_cult,
                x="mes_nome",
                y="indice_adequacao_cultura",
                color="indice_adequacao_cultura",
                color_continuous_scale="YlGn",
                range_y=[0, 105],
                text_auto=".0f",
                title=f"Índice Mensal de Adequação Climática (0–100) — {cultura_selecionada}",
                labels={"mes_nome": "Mês", "indice_adequacao_cultura": "Adequação (0–100)"},
            )
            fig_cult_adeq.add_hline(y=70, line_dash="dash", line_color="#15803d", annotation_text="Alta Adequação (70)")
            st.plotly_chart(fig_cult_adeq, use_container_width=True)
            st.caption(
                f"📌 **Explicação do gráfico:** sintetiza de 0 a 100 o quanto cada mês oferece temperatura ótima, "
                f"suprimento hídrico ($\\text{{Chuva}}/ET_c$) e baixo estresse térmico extremo para **{cultura_selecionada}**."
            )

        col_cg3, col_cg4 = st.columns(2)
        with col_cg3:
            fig_cult_dias = go.Figure()
            fig_cult_dias.add_bar(
                x=cal_cult["mes_nome"],
                y=cal_cult["dias_conforto"],
                name=f"Conforto Térmico ({perfil_c['t_otima_min']:.0f}–{perfil_c['t_otima_max']:.0f}°C)",
                marker_color="#10b981",
            )
            fig_cult_dias.add_bar(
                x=cal_cult["mes_nome"],
                y=cal_cult["dias_alerta_sanit"],
                name="Alerta Fitossanitário",
                marker_color="#f59e0b",
            )
            fig_cult_dias.add_bar(
                x=cal_cult["mes_nome"],
                y=cal_cult["dias_calor_crit"],
                name=f"Calor Crítico (≥{perfil_c['t_critica_calor']:.0f}°C)",
                marker_color="#ef4444",
            )
            fig_cult_dias.update_layout(
                barmode="group",
                title=f"Dias por Condição Fisiológica e Sanitária — {cultura_selecionada}",
                xaxis_title="Mês",
                yaxis_title="Média de Dias/Mês",
            )
            st.plotly_chart(fig_cult_dias, use_container_width=True)
            st.caption(
                f"📌 **Explicação do gráfico:** detalha mês a mês os dias em faixa térmica ideal (verde), dias de "
                f"vigilância fitossanitária (amarelo) e dias com estresse por calor crítico (vermelho) para **{cultura_selecionada}**."
            )

        with col_cg4:
            fig_cult_gdd = px.bar(
                anual_cult,
                x="ano_label",
                y="gdd_acum",
                text_auto=".0f",
                color="origem_serie",
                color_discrete_map={
                    "Histórico CIIAGRO / Base": "#0d9488",
                    f"Previsão LightGBM (+{horizonte_anos} Anos)": "#f59e0b",
                },
                title=f"Acúmulo Anual de GDD (Base {perfil_c['t_base']:.1f} °C) — Histórico + Previsão ({horizonte_anos} Anos)",
                labels={"ano_label": "Ano", "gdd_acum": "Graus-Dia (°C·dia)", "origem_serie": "Origem"},
            )
            st.plotly_chart(fig_cult_gdd, use_container_width=True)
            st.caption(
                f"📌 **Explicação do gráfico:** mostra o total anual de unidades térmicas ($T_{{base}} = {perfil_c['t_base']:.1f}\\text{{ °C}}$) "
                f"e quantos ciclos completos ({perfil_c['gdd_ciclo']:.0f} GDD/ciclo) a energia térmica de cada ano comporta."
            )

        st.markdown(f"**📋 Calendário Agrometeorológico Específico — {cultura_selecionada}:**")
        tabela_cultura_mensal = cal_cult[[
            "mes_nome", "chuva_med", "etc_med", "saldo_cultura_med", "gdd_med",
            "indice_adequacao_cultura", "dias_conforto", "dias_calor_crit",
            "dias_alerta_sanit", "recomendacao_cultura",
        ]].copy()
        tabela_cultura_mensal.columns = [
            "Mês", "Chuva Méd (mm)", "ETc Cultura (mm)", "Saldo Cultura (mm)",
            f"GDD Base {perfil_c['t_base']:.1f}", "Adequação (0–100)",
            "Dias Conforto", f"Dias ≥{perfil_c['t_critica_calor']:.0f}°C",
            "Dias Alerta Sanit.", "Recomendação Operacional",
        ]
        st.dataframe(tabela_cultura_mensal.round(1), hide_index=True, use_container_width=True)
        st.caption(
            f"📌 **Como ler esta tabela:** resume mês a mês a demanda hídrica ($ET_c$), o saldo hídrico específico, "
            f"os Graus-Dia, o índice de adequação climática e a recomendação operacional para **{cultura_selecionada}**."
        )

        st.markdown(f"**📊 Histórico e Previsão ({horizonte_anos} Anos) Anual — {cultura_selecionada}:**")
        tabela_cultura_anual = anual_cult[[
            "ano", "origem_serie", "dias", "chuva_mm", "etc_mm", "saldo_cultura_mm",
            "gdd_acum", "ciclos_gdd_estimados", "dias_conforto", "dias_calor_crit", "dias_alerta_sanit",
        ]].copy()
        tabela_cultura_anual.columns = [
            "Ano", "Origem", "Dias", "Chuva (mm)", "ETc Cultura (mm)", "Saldo Cultura (mm)",
            f"GDD Base {perfil_c['t_base']:.1f}", "Ciclos/Ano", "Dias Conforto",
            f"Dias ≥{perfil_c['t_critica_calor']:.0f}°C", "Dias Alerta Sanit.",
        ]
        st.dataframe(tabela_cultura_anual.round(1), hide_index=True, use_container_width=True)
        st.caption(
            f"📌 **Como ler esta tabela:** compara cada ano histórico e os **{horizonte_anos} anos subsequentes "
            f"projetados** para **{cultura_selecionada}** quanto ao balanço hídrico ($\\text{{Chuva}} - ET_c$), "
            "unidades térmicas acumuladas e dias críticos."
        )

        st.download_button(
            f"⬇️ Baixar Análise Estratégica — {cultura_selecionada} (CSV)",
            data=tabela_cultura_mensal.to_csv(index=False).encode("utf-8"),
            file_name=f"estrategia_{_normalizar_texto(cultura_selecionada).replace(' ', '_')}_{cidade.lower()}.csv",
            mime="text/csv",
            key=f"dl_cultura_{st.session_state.get('sync_version', 1)}",
        )

    # ==========================================================================
    # ABA 7: ANÁLISE DE TENDÊNCIA DE MANN-KENDALL & DECLIVIDADE DE SEN
    # ==========================================================================
    elif aba_ativa == opcoes_abas[7]:
        st.subheader(f"📈 Análise Estatística de Tendência de Mann-Kendall — {cidade.upper()}")
        st.caption(
            "📌 **Atualização automática:** todos os cálculos, tabelas, gráficos e insights desta aba são "
            "reprocessados automaticamente sempre que os dados do banco SQLite são sincronizados ou o filtro de "
            f"período é alterado (versão da sincronização: #{st.session_state.get('sync_version', 1)} | "
            f"último dado: {max_dt.strftime('%d/%m/%Y')})."
        )

        with st.expander("📖 Explicação Didática: O que é o Teste de Mann-Kendall e a Declividade de Sen?", expanded=True):
            st.markdown("""
O **Teste de Mann-Kendall** é um teste estatístico **não-paramétrico** amplamente recomendado pela **Organização Meteorológica Mundial (OMM)** para detectar se existe uma **tendência monotônica** (crescente ou decrescente consistente ao longo do tempo) em séries ambientais, hidrológicas e climáticas.

#### 1. Por que usar Mann-Kendall em dados climáticos?
* **Não exige distribuição normal:** funciona perfeitamente com variáveis assimétricas ou com zeros frequentes (como precipitação).
* **Robusto contra valores extremos:** por analisar a **ordem relativa (postos/sinais)** entre os pares de observações no tempo ($x_j - x_i$ para $j > i$), não é distorcido por um único evento atípico isolado.

#### 2. Como interpretar cada métrica da tabela?
* **Estatística $S$ e Tau de Kendall ($\\tau$):** varia de **$-1$ a $+1$**. Valores positivos indicam predominância de aumento ao longo do tempo; valores negativos indicam predominância de queda; valores próximos de $0$ indicam estabilidade.
* **Estatística $Z$:** mede quantos desvios-padrão a estatística $S$ se afasta de zero (já corrigida para empates na série).
* **$p$-valor:** probabilidade de a tendência observada ter ocorrido por mero acaso. Quando **$p\\text{-valor} < \\alpha$** (por exemplo, $p < 0{,}05$ para 95% de confiança), a tendência é considerada **estatisticamente significativa**.
* **Declividade de Sen (*Sen's Slope*):** estima a **taxa real de mudança por unidade de tempo** (mediana das inclinações entre todos os pares de pontos), permitindo quantificar o ganho ou perda projetada por década ($\\Delta / 10\\text{ anos}$).
            """)

        col_mk_cfg1, col_mk_cfg2 = st.columns(2)
        escala_mk = col_mk_cfg1.radio(
            "Escala temporal de agregação para o teste:",
            options=["Mensal", "Anual (Anos Completos)"],
            horizontal=True,
            key="mk_escala_persistente",
        )
        alpha_mk = col_mk_cfg2.select_slider(
            "Nível de significância (α):",
            options=[0.01, 0.05, 0.10],
            value=0.05,
            format_func=lambda a: f"α = {a:.2f} ({int((1 - a) * 100)}% de confiança)",
            key="mk_alpha_persistente",
        )

        df_mk_res, df_mk_agg = executar_analise_mann_kendall_completa(
            df_vis=df_vis,
            escala=escala_mk,
            alpha=alpha_mk,
        )

        qtd_sig = int(df_mk_res["Significativa"].sum()) if not df_mk_res.empty else 0
        row_tmed_mk = df_mk_res[df_mk_res["variavel_col"] == "t_med"]
        row_chuva_mk = df_mk_res[df_mk_res["variavel_col"] == "precipitacao"]
        row_umid_mk = df_mk_res[df_mk_res["variavel_col"] == "umidade"]

        mk1, mk2, mk3, mk4 = st.columns(4)
        mk1.metric(
            "📊 Tendências Significativas",
            f"{qtd_sig} de {len(df_mk_res)}",
            f"Nível α = {alpha_mk:.2f} ({escala_mk})",
        )
        if not row_tmed_mk.empty:
            mk2.metric(
                "🌡️ T. Média (Sen / 10 anos)",
                f"{row_tmed_mk['Variação Projetada (/10 anos)'].iloc[0]:+.2f} °C",
                f"τ = {row_tmed_mk['Tau de Kendall (τ)'].iloc[0]:+.3f} | p = {row_tmed_mk['p-valor'].iloc[0]:.4f}",
            )
        if not row_umid_mk.empty:
            mk3.metric(
                "💧 Umidade (Sen / 10 anos)",
                f"{row_umid_mk['Variação Projetada (/10 anos)'].iloc[0]:+.2f} %",
                f"τ = {row_umid_mk['Tau de Kendall (τ)'].iloc[0]:+.3f} | p = {row_umid_mk['p-valor'].iloc[0]:.4f}",
            )
        if not row_chuva_mk.empty:
            mk4.metric(
                "🌧️ Precipitação (Sen / 10 anos)",
                f"{row_chuva_mk['Variação Projetada (/10 anos)'].iloc[0]:+.1f} mm",
                f"τ = {row_chuva_mk['Tau de Kendall (τ)'].iloc[0]:+.3f} | p = {row_chuva_mk['p-valor'].iloc[0]:.4f}",
            )

        st.markdown("### 📋 Resultados Detalhados do Teste de Mann-Kendall e Declividade de Sen")
        cols_exibir_mk = [
            c for c in df_mk_res.columns
            if c not in ("variavel_col", "Significativa", "intercepto", "s_stat")
        ]
        st.dataframe(df_mk_res[cols_exibir_mk], hide_index=True, use_container_width=True)
        st.caption(
            "📌 **Como ler esta tabela:** observe primeiro a coluna **Diagnóstico** e o **p-valor** (se `p-valor < α`, "
            "a tendência é estatisticamente confirmada). O **Tau de Kendall (τ)** indica a força e direção da tendência, "
            "enquanto a **Declividade de Sen** e a **Variação Projetada (/10 anos)** mostram a magnitude prática da mudança."
        )

        col_mk_g1, col_mk_g2 = st.columns(2)
        with col_mk_g1:
            fig_tau = px.bar(
                df_mk_res,
                x="Tau de Kendall (τ)",
                y="Variável",
                color="Significativa",
                orientation="h",
                text_auto=".3f",
                color_discrete_map={True: "#dc2626", False: "#64748b"},
                title=f"Coeficiente Tau de Kendall (τ) por Variável — Escala {escala_mk}",
                labels={"Significativa": f"Significativa (p < {alpha_mk:.2f})"},
            )
            fig_tau.add_vline(x=0, line_color="#1f2937", line_width=1)
            st.plotly_chart(fig_tau, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** barras à direita de zero ($\\tau > 0$) indicam tendência de aumento; "
                "barras à esquerda ($\\tau < 0$) indicam tendência de queda. Barras em vermelho atingiram significância "
                f"estatística ao nível $\\alpha = {alpha_mk:.2f}$."
            )

        with col_mk_g2:
            opcoes_var_mk = dict(zip(df_mk_res["Variável"], df_mk_res["variavel_col"]))
            var_escolhida_nome = st.selectbox(
                "Selecione a variável para visualizar a série e a Reta de Tendência de Sen:",
                options=list(opcoes_var_mk.keys()),
                key="mk_var_select_persistente",
            )
            col_escolhida = opcoes_var_mk[var_escolhida_nome]
            info_var_sel = df_mk_res[df_mk_res["variavel_col"] == col_escolhida].iloc[0]

            x_idx = np.arange(len(df_mk_agg))
            slope_col_name = [c for c in df_mk_res.columns if c.startswith("Declividade de Sen")][0]
            reta_sen = info_var_sel["intercepto"] + info_var_sel[slope_col_name] * x_idx

            fig_sen = go.Figure()
            fig_sen.add_trace(go.Scatter(
                x=df_mk_agg["periodo_label"],
                y=df_mk_agg[col_escolhida],
                mode="lines+markers",
                name=f"{var_escolhida_nome} Observado",
                line=dict(color="#2563eb"),
            ))
            fig_sen.add_trace(go.Scatter(
                x=df_mk_agg["periodo_label"],
                y=reta_sen,
                mode="lines",
                name=f"Tendência de Sen ({info_var_sel[slope_col_name]:+.4f} {info_var_sel['Unidade']}/período)",
                line=dict(color="#dc2626", width=3, dash="dash"),
            ))
            fig_sen.update_layout(
                title=f"Série {escala_mk} vs. Reta de Tendência de Sen — {var_escolhida_nome}",
                xaxis_title="Período",
                yaxis_title=f"{var_escolhida_nome} ({info_var_sel['Unidade']})",
            )
            st.plotly_chart(fig_sen, use_container_width=True)
            st.caption(
                "📌 **Explicação do gráfico:** compara os valores observados (azul) com a reta não-paramétrica de "
                "Declividade de Sen (vermelha tracejada), mostrando visualmente a inclinação da tendência ao longo da série."
            )

        st.markdown("### 💡 Insights Detalhados dos Resultados de Mann-Kendall")
        insights_mk = gerar_insights_mann_kendall(df_mk_res, escala=escala_mk, alpha=alpha_mk)
        for ins in insights_mk:
            with st.container(border=True):
                st.markdown(f"**{ins['titulo']}**")
                st.write(ins["texto"])

        st.download_button(
            "⬇️ Baixar Resultados Mann-Kendall (CSV)",
            data=df_mk_res[cols_exibir_mk].to_csv(index=False).encode("utf-8"),
            file_name=f"mann_kendall_{cidade.lower()}_{escala_mk.lower().split()[0]}.csv",
            mime="text/csv",
        )

    # ==========================================================================
    # ABA 8: DADOS BRUTOS DO BANCO DE DADOS (SQLITE)
    # ==========================================================================
    elif aba_ativa == opcoes_abas[8]:
        st.subheader(f"🗄️ Dados Armazenados no Banco SQLite — {cidade.upper()}")
        st.caption(
            "📌 **Como usar esta aba:** exibe todos os registros gravados na tabela `dados_meteorologicos` "
            "do banco `clima_ciiagro.db` para a cidade selecionada (ordenados da data mais recente para a mais antiga), "
            "permitindo filtrar por ano e exportar em CSV."
        )

        df_banco_cidade = carregar_dados_brutos_banco_db(cidade)

        if df_banco_cidade.empty:
            st.warning("Nenhum registro encontrado no banco SQLite para esta cidade.")
        else:
            b_k1, b_k2, b_k3, b_k4 = st.columns(4)
            b_k1.metric("📄 Total de Registros", f"{len(df_banco_cidade):,}")
            b_k2.metric("📅 Data Inicial no Banco", pd.to_datetime(df_banco_cidade["data"]).min().strftime("%d/%m/%Y"))
            b_k3.metric("📅 Data Mais Recente", pd.to_datetime(df_banco_cidade["data"]).max().strftime("%d/%m/%Y"))
            b_k4.metric("🕒 Última Atualização", str(df_banco_cidade["atualizado_em"].iloc[0]))

            resumo_origens_db = (
                df_banco_cidade.groupby(["origem_provedor", "fonte"], dropna=False, as_index=False)
                .agg(
                    dias=("data", "count"),
                    data_inicial=("data", "min"),
                    data_final=("data", "max"),
                )
            )
            st.markdown("**📡 Rastreabilidade das Origens no Banco:**")
            st.dataframe(resumo_origens_db, hide_index=True, use_container_width=True)

            anos_disponiveis = sorted(pd.to_datetime(df_banco_cidade["data"]).dt.year.unique().tolist(), reverse=True)
            filtro_anos_db = st.multiselect(
                "Filtrar por ano(s) na visualização (deixe vazio para exibir todos):",
                options=anos_disponiveis,
                default=[],
            )

            df_banco_exibir = df_banco_cidade.copy()
            if filtro_anos_db:
                df_banco_exibir = df_banco_exibir[
                    pd.to_datetime(df_banco_exibir["data"]).dt.year.isin(filtro_anos_db)
                ]

            df_banco_visual = df_banco_exibir[[
                "cidade", "data", "t_max", "t_min", "t_med", "umidade", "precipitacao",
                "origem_provedor", "fonte", "atualizado_em",
            ]].rename(columns={
                "cidade": "Cidade",
                "data": "Data",
                "t_max": "T. Máxima (°C)",
                "t_min": "T. Mínima (°C)",
                "t_med": "T. Média (°C)",
                "umidade": "Umidade (%)",
                "precipitacao": "Precipitação (mm)",
                "origem_provedor": "Provedor",
                "fonte": "Estação / Fonte",
                "atualizado_em": "Atualizado em",
            })
            st.dataframe(df_banco_visual, hide_index=True, use_container_width=True, height=480)
            st.caption(
                "📌 **Como ler esta tabela:** exibe todos os apontamentos gravados no SQLite com a coluna `Provedor` "
                "identificando os registros da `CIIAGRO` e os eventuais dias complementados pela `OPEN-METEO` até hoje."
            )

            col_db_dl1, col_db_dl2 = st.columns(2)
            col_db_dl1.download_button(
                f"⬇️ Baixar Todos os Dados — {cidade.upper()} (CSV)",
                data=df_banco_cidade.to_csv(index=False).encode("utf-8"),
                file_name=f"banco_sqlite_clima_{cidade.lower()}_completo.csv",
                mime="text/csv",
                use_container_width=True,
            )
            if filtro_anos_db:
                col_db_dl2.download_button(
                    f"⬇️ Baixar Dados Filtrados ({len(df_banco_exibir)} linhas) (CSV)",
                    data=df_banco_exibir.to_csv(index=False).encode("utf-8"),
                    file_name=f"banco_sqlite_clima_{cidade.lower()}_filtrado.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        st.divider()
        st.subheader("📍 Cadastro Geográfico das Estações CIIAGRO (`estacoes_ciiagro_geo`)")
        with sqlite3.connect(DB_PATH) as conn:
            df_geo_estacoes = pd.read_sql_query(
                """
                SELECT estacao_id, cidade, titulo_ema, latitude, longitude, altitude, fonte, atualizado_em
                FROM estacoes_ciiagro_geo
                ORDER BY cidade ASC
                """,
                conn,
            )
        if not df_geo_estacoes.empty:
            st.caption(
                f"Total de estações com coordenadas armazenadas na tabela `estacoes_ciiagro_geo`: **{len(df_geo_estacoes)}**"
            )
            st.dataframe(df_geo_estacoes, hide_index=True, use_container_width=True, height=320)
            st.download_button(
                "⬇️ Baixar Coordenadas das Estações CIIAGRO (CSV)",
                data=df_geo_estacoes.to_csv(index=False).encode("utf-8"),
                file_name="estacoes_ciiagro_coordenadas.csv",
                mime="text/csv",
            )

    st.divider()
    st.caption(
        "🌦️ **Observatório do Clima — CIIAGRO + Complemento Open-Meteo** | Desenvolvido por **Marco Antonio Mansur Biagi**"
    )


if __name__ == "__main__":
    main()