<p align="center">
  <img src="observatorioclima.jpg" alt="Banner do projeto" width="500" />
</p>

Sobre o observatorio_clima

Desenvolvido pelo Prof. Marco Antonio Mansur Biagi, e disponibilizado de forma gratuita, este observatório do clima converte dados climáticos em inteligência prática, apoiando decisões preventivas com base histórica, índices aplicados e projeções:

* Gestores Municipais (Foco Principal): Oferece base técnica para planejamento orçamentário, manutenção de estradas rurais e drenagem, além de apoiar a Defesa Civil em secas prolongadas, chuvas intensas e ondas de calor. Centraliza dados locais em banco próprio (`SQLite`) com baixo custo operacional, permitindo políticas públicas integradas entre secretarias e decisões baseadas em evidências contínuas.
* Agronegócio: Ajuda a definir janelas de plantio, colheita, irrigação e pulverização por meio de balanço hídrico (`Chuva` vs. `ETo`/`ETc`), Graus-Dia (`GDD`), alertas fúngicos e adequação por cultura. As projeções com faixas de incerteza e cenários de chuva auxiliam na mitigação de perdas por estiagem ou calor extremo.
* Saúde Pública: O cruzamento de temperatura, umidade e chuva (como no Índice de Favorabilidade Bioclimática) ajuda a antecipar períodos favoráveis a vetores e doenças sazonais. O monitoramento de extremos térmicos e ar seco apoia a prevenção de agravos respiratórios, cardiovasculares e desidratação, orientando equipes e insumos antes dos picos de demanda.

Funcionando como um painel estratégico de prevenção e gestão local, conectando clima, campo, saúde e administração pública.


## 🧩 Resumo das Funções (`app_observatoriodoclima.py`)

### 1. Camada de Banco de Dados (SQLite — `clima_ciiagro.db`)
* `init_db()` — Cria e atualiza a estrutura das tabelas `dados_meteorologicos`, `cidades_config` e `estacoes_ciiagro_geo`.
* `obter_ultima_data_db()` e `obter_datas_existentes_db()` — Consultam as datas já persistidas para evitar re-downloads desnecessários na CIIAGRO.
* `obter_codigo_ciiagro_salvo()` e `salvar_codigo_ciiagro_config()` — Gerenciam o vínculo entre a cidade e o ID da estação CIIAGRO.
* `salvar_dados_db()` — Insere ou atualiza (`ON CONFLICT DO UPDATE`) os registros diários e atualiza os metadados de coleta.
* `limpar_registros_nao_ciiagro()`, `limpar_todos_registros_cidade()` e `limpar_datas_posteriores()` — Mantêm a integridade e rastreabilidade da série histórica local.
* `carregar_dados_db()` e `carregar_dados_brutos_banco_db()` — Carregam os dados da cidade para análise ou auditoria/exportação.

### 2. Coleta de Dados (CIIAGRO, Open-Meteo e Coordenadas)
* `consultar_catalogo_ciiagro()` e `_extrair_catalogo_estacoes_html()` — Leem o formulário atemporal da CIIAGRO para extrair estações e janelas válidas (`ini` e `fim` do objeto JS `var p`).
* `resolver_estacao_ciiagro()` e `gerar_janelas_ano_a_ano()` — Resolvem o `estacao_id` e dividem a coleta incremental em janelas anuais.
* `_extrair_tabela_meteorologica_ciiagro()` e `coletar_dados_ciiagro_exclusivo()` — Executam requisições `POST` em `/atemporal/executar` apenas para datas ausentes e fazem o parsing da tabela HTML (`t_max`, `t_min`, `precipitacao`).
* `obter_coordenadas_cidade_api()` — Busca latitude e longitude do município via API de geocodificação Open-Meteo (com fallback para Nominatim e `COORDENADAS_APOIO_BR`).
* `buscar_umidade_api_open_meteo()` e `sincronizar_umidade_api_banco_db()` — Obtêm diretamente da API Open-Meteo (`relative_humidity_2m_mean` via *Archive API* e *Forecast API*, sem cálculo por fórmula) a umidade relativa média diária (%) e preenchem lacunas no SQLite.
* `obter_coordenadas_estacao_ciiagro_ema()` — Lê do banco SQLite (`estacoes_ciiagro_geo`) a latitude, longitude e altitude cadastradas para plotar o mapa da estação.
* `sincronizar_dados_cidade()` — Orquestra a coleta incremental ou completa desde `01/01/2016`, o saneamento de outliers e a sincronização da umidade.

### 3. Saneamento, Engenharia de Atributos e Índices
* `tratar_outliers_temperatura()` — Corrige inversões (`t_min > t_max`), aplica limites físicos de SP (-5 °C a 46 °C) e amplitude diária (> 28 °C), remove outliers sazonais mensais (IQR estendido) e saltos bruscos vs. mediana móvel de 7 dias, interpola falhas curtas e recalcula `t_med`.
* `calcular_chuva_media_anual_completa()` — Calcula a média anual de chuva considerando apenas anos completos (≥ 350 dias) para evitar distorções de anos parciais.
* `calcular_indices_bioclimaticos()` e `renderizar_explicacao_e_legenda_indices()` — Calculam e exibem o **Índice de Favorabilidade Bioclimática (0–100)** (janela de 14 dias) e o **Índice de Estresse Térmico e Hídrico Seco (0–100)**.
* `enriquecer_features_climaticas()` — Gera anomalias sazonais, percentis de extremos (`p90`/`p10`/`p95`), dias secos consecutivos (`CDD`), médias móveis e acumulados de chuva (7, 14, 21 e 30 dias).
* `classificar_regimes_climaticos()` — Agrupa os meses em 4 regimes climáticos via `StandardScaler` + `KMeans`.

### 4. Previsão, Agronegócio, Estatística e Interface
* `gerar_previsao_lightgbm()` — Treina modelos `LGBMRegressor` com harmônicos sazonais e tendência linear amortecida para projetar temperatura, umidade, precipitação (com faixas P10–P90) e índices bioclimáticos para os próximos anos.
* `gerar_insights_series()` — Gera resumos automáticos sobre dinâmica térmica, extremos, regime hídrico/estiagem, sazonalidade e projeções.
* `gerar_analise_estrategica_agro()` e `gerar_analise_cultura_especifica()` — Calculam `ETo` (Hargreaves-Samani), `ETc`, balanço hídrico, Graus-Dia (`GDD`), janelas de pulverização, alertas fúngicos, estresse térmico e recomendações específicas para 7 culturas (`PERFIS_CULTURAS_AGRO`).

Todas as bibliotecas Python utilizadas no script `app_observatoriodoclima.py`:

### 1. Bibliotecas da Biblioteca Padrão do Python (Built-in)

* **`json`** — Decodificação do objeto JSON extraído do código JavaScript da página atemporal da CIIAGRO (`var p = {...}`) para obter datas iniciais e finais por estação.
* **`math`** — Funções matemáticas escalares (`erf`, `sqrt`) usadas no cálculo da função de distribuição acumulada normal padrão (`_normal_cdf`) do teste de Mann-Kendall.
* **`re`** — Expressões regulares para extrair o bloco JSON das estações no HTML da CIIAGRO e limpar sufixos de nomes de estações.
* **`sqlite3`** — Conexão, criação de tabelas, consultas e gravação (`UPSERT` / `DELETE`) no banco de dados local `clima_ciiagro.db`.
* **`time`** — Controle de pausa (`time.sleep`) entre requisições `POST` sucessivas ao portal CIIAGRO.
* **`unicodedata`** — Normalização Unicode (`NFD`) para remoção de acentos na padronização textual de nomes de cidades e colunas.
* **`datetime` (`date`, `datetime`, `timedelta`)** — Manipulação de datas, janelas temporais anuais, intervalos de consulta e cálculo de períodos de estiagem (`CDD`).
* **`typing` (`Dict`, `Optional`, `Tuple`)** — Tipagem estática nas assinaturas de funções e estruturas de dados.

### 2. Bibliotecas Externas / Terceiros

* **`numpy` (`np`)** — Operações vetoriais, cálculos numéricos, percentis, interpolações, geração de números aleatórios (`default_rng`), trigonometria e manipulação de arrays nos índices bioclimáticos, LightGBM, Hargreaves-Samani e Mann-Kendall.
* **`pandas` (`pd`)** — Estruturação, limpeza, agregação temporal, janelas móveis (`rolling`), pivôs, correlações e exportação CSV de séries meteorológicas e projeções.
* **`plotly.express` (`px`) e `plotly.graph_objects` (`go`)** — Geração dos gráficos interativos (linhas, barras, mapas de calor, dispersão e mapa geográfico via `scatter_mapbox`).
* **`requests`** — Realização de requisições HTTP (`GET` e `POST`) para o portal CIIAGRO e chamadas às APIs públicas da Open-Meteo (Geocoding, Archive e Forecast) e Nominatim.
* **`streamlit` (`st`)** — Construção da aplicação web interativa, barra lateral, seletores, KPIs, abas, tabelas, notificações e botões de download.
* **`bs4` (`BeautifulSoup`)** — Parsing do HTML retornado pelo portal CIIAGRO para ler opções de estações (`<select>`/`<option>`) e extrair tabelas meteorológicas (`<table class="table">`).
* **`lightgbm` (`LGBMRegressor`)** — Treinamento dos modelos de *gradient boosting* para projeção das variáveis climáticas ao longo do horizonte de anos configurado.
* **`scikit-learn` (`sklearn.cluster.KMeans` e `sklearn.preprocessing.StandardScaler`)** — Padronização de variáveis mensais e clusterização não-supervisionada em 4 regimes climáticos.

*(Nota: o módulo `pymannkendall` é citado em comentário na docstring de `calcular_mann_kendall_sen`, mas não é importado — o cálculo de Mann-Kendall e Declividade de Sen é implementado diretamente com `numpy`, `pandas` e `math`.)*
* `calcular_mann_kendall_sen()`, `executar_analise_mann_kendall_completa()` e `gerar_insights_mann_kendall()` — Executam o teste não-paramétrico de Mann-Kendall (com correção de empates) e a Declividade de Sen (*Sen's Slope*) nas escalas mensal ou anual.
* `main()` — Monta toda a interface interativa em Streamlit, barra lateral, mapa, KPIs e as 9 abas analíticas.
