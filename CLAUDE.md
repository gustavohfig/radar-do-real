# Radar do Real — contexto do projeto

Pipeline de engenharia de dados de portfólio. Ele prevê a direção do USD/BRL em 1 e 5 dias úteis e explica o porquê, usando o histórico do câmbio, dados macro do Brasil e do mundo e notícias classificadas por um LLM.
Restrição: **100% grátis** (sem API paga e sem cloud com cartão). Repo público: github.com/gustavohfig/radar-do-real.

## Ambiente
- Windows. Python 3.12 em `.venv/Scripts/python.exe` (não usar o `python` global, que é 3.11).
- Os caminhos têm espaço e acento (`Currículo_DE/Projeto 1`): sempre entre aspas.
- As chaves ficam em `.env` (FRED_API_KEY, GEMINI_API_KEY). Nunca imprimir, logar nem commitar. Carregar com
  `load_dotenv(Path(__file__).resolve().parents[1] / ".env")` e cair para as variáveis de ambiente (secrets do GitHub Actions).
- `data/` e `*.duckdb` são ignorados pelo git. Banco local: `data/radar.duckdb`.

## Arquitetura
fontes → `data/bronze/` (JSON bruto, imutável) → DuckDB `bronze` → dbt `silver` → dbt `gold` (features diárias)
→ `ml/` (modelo vs baseline) → LLM explica → `app/` (Streamlit). GitHub Actions roda tudo diariamente.

## Donos por pasta (time de agentes)
| Agente | É dono de | Não mexe em |
|---|---|---|
| `de` (Engenharia de Dados) | `ingestion/`, `dbt/`, schemas DuckDB, catálogo de séries, data quality | `ml/`, `app/`, `tests/` |
| `dev` (Desenvolvimento) | `enrichment/` (LLM), `ml/`, `app/`, `.github/workflows/`, `requirements.txt`, README | `ingestion/`, `dbt/`, `tests/` |
| `dev-teste-reviewer` (Testes + Code Review) | `tests/`, `eval/`, revisão de todo diff | código de produção (só reporta bugs) |

## Fluxo de cada fase
1. O dono (`de` ou `dev`) implementa e roda localmente. **Não commita.**
2. O `dev-teste-reviewer` faz o code review do diff, escreve e roda os testes, valida os dados e devolve **APROVADO** ou **REPROVADO** com a lista de bugs.
3. Se reprovado, os bugs voltam ao dono e o ciclo se repete.
4. Com aprovação, o orquestrador (sessão principal) faz commit e push.

## Convenções
- Código e comentários em inglês; README e mensagens ao usuário em PT-BR.
- Funções tipadas e pequenas, com docstring curta. `logging`, não `print` (exceto resumo de CLI).
- HTTP sempre com timeout, retry com backoff e sem a chave nas mensagens de erro.
- Ingestão idempotente (dedupe por chave natural) e incremental (última data menos uma margem).
- Testes de unidade sem rede (fixtures inline); testes de integração marcados com `@pytest.mark.network`.
- Commits terminam com `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
