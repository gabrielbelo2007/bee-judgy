"""Offline mock runner for the Desafio em Grupo (Equipe de IA) rubric.

Executes the real bee-judgy Pipeline with a deterministic mock JudgeClient
(no API key or network access required) and writes the standard results table.
"""

import json
import re
from pathlib import Path

from judgy.config import load_config
from judgy.pipeline import Pipeline
from judgy.reports import write_reports

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "desafio-em-grupo-ia.toml"

_CRITERION_RE = re.compile(r'Evaluate criterion "([a-z0-9_]+)"')

_MOCK_EVALUATIONS = {
    "capivara": {
        "c1_1": (
            9.5,
            "Arquitetura híbrida exemplar (LightGBM + MobileNetV3 quantizada) sem uso desnecessário de LLM.",
            ["Combina modelo tabular leve e visão computacional offline no celular.", "Justifica regras determinísticas para alertas críticos."],
            [],
        ),
        "c1_2": (
            9.5,
            "Pesquisa consistente com referências Embrapa/PlantVillage e 4 ADRs completos com trade-offs explícitos.",
            ["Compara LightGBM vs. XGBoost e MobileNetV3 vs. ViT."],
            [],
        ),
        "c2_1": (
            9.2,
            "Estimativa quantitativa realista (R$ 42/mês e 95 ms offline) respeitando restrições de conectividade rural.",
            ["Inferência local sem dependência de internet contínua.", "Evita promessas impossíveis de erro zero."],
            [],
        ),
        "c2_2": (
            9.5,
            "Privacidade por anonimização geográfica (LGPD), monitoramento de data drift e fallback agronômico.",
            ["Limiar de baixa confiança (<0.70) aciona revisão humana."],
            [],
        ),
        "c3_1": (
            9.5,
            "Repositório organizado com docs/adr, README rastreável e diagrama C4 fiel ao fluxo.",
            ["Diagrama alinhado ao fluxo de ingestão, inferência local e sincronização."],
            [],
        ),
        "c3_2": (
            10.0,
            "Declaração transparente detalhando ferramentas de IA usadas e correção crítica feita pela equipe.",
            ["Equipe identificou e corrigiu erro de escala em script de benchmark gerado por IA."],
            [],
        ),
        "c4_1": (
            9.5,
            "Exposição didática fluida em 7m50s entre os 3 integrantes sorteados, sem leitura mecânica de slides.",
            ["Cumpriu exatamente o teto de 8 minutos com ótima transição."],
            [],
        ),
        "c4_2": (
            9.5,
            "Simulação interativa bem integrada explicando quantização INT8 e custo de falsos negativos.",
            ["Recurso didático conectado diretamente ao núcleo técnico da solução."],
            [],
        ),
        "c5_1": (
            9.3,
            "Integrante sorteado sustentou com segurança a escolha do LightGBM e planos para chuvas atípicas.",
            ["Domínio técnico demonstrado em cenário novo proposto pela banca."],
            [],
        ),
        "c5_2": (
            10.0,
            "Alinhamento integral entre defesa na sabatina, slides e ADRs do repositório.",
            ["Nenhuma divergência entre discurso e documentação."],
            [],
        ),
    },
    "mangue": {
        "c1_1": (
            9.0,
            "Excelente parcimônia ao adotar Isolation Forest + regressão quantílica em microcontroladores.",
            ["Dispensa modelos generativos pesados em telemetria embarcada."],
            [],
        ),
        "c1_2": (
            8.0,
            "Boa revisão bibliográfica em telemetria hidráulica e 3 ADRs coerentes com descarte justificado de LSTM.",
            ["Justifica descarte de LSTM por restrição de memória no ESP32."],
            ["ADRs poderiam aprofundar comparação com outros detectores leves."],
        ),
        "c2_1": (
            7.5,
            "Custos de gateway e tráfego LoRaWAN quantificados, mas falta detalhar gargalos em escala maior.",
            ["Latência de alerta abaixo de 5s dentro das restrições do cenário."],
            ["Projeção de custos para 500 estações apresenta lacunas."],
        ),
        "c2_2": (
            8.5,
            "Dados puramente operacionais sem PII, retenção mínima (LGPD) e alarme redundante em falha de sensor.",
            ["Previsão de redundância operacional junto ao operador local."],
            [],
        ),
        "c3_1": (
            7.5,
            "README estruturado e diagrama claro, com pequenas inconsistências de nomenclatura entre módulos.",
            ["Fluxo principal compreensível no repositório."],
            ["Nomes de dois módulos divergem entre texto e diagrama."],
        ),
        "c3_2": (
            8.0,
            "Declaração honesta do uso de IA para revisão textual e validação contra datasheets dos sensores.",
            ["Validação técnica manual confirmada contra especificações de hardware."],
            [],
        ),
        "c4_1": (
            7.5,
            "Apresentação clara e dentro do tempo (7m40s), com apoio pontual nas notas dos slides.",
            ["Boa organização expositiva dos integrantes sorteados."],
            ["Apoio excessivo em leitura durante o bloco de telemetria."],
        ),
        "c4_2": (
            8.5,
            "Analogia visual de 'estetoscópio na tubulação' ajuda a explicar desvios de pressão.",
            ["Gráfico animado ilustra claramente o limiar de anomalia."],
            [],
        ),
        "c5_1": (
            7.8,
            "Integrante sorteado defendeu bem o corte de LSTM, hesitando apenas em calibração multi-sazonal.",
            ["Sustentou as limitações principais do Isolation Forest."],
            ["Vacilou em detalhe secundário de recalibração sazonal."],
        ),
        "c5_2": (
            8.0,
            "Coerência geral mantida entre sabatina e artefato, com pequena divergência terminológica de fila.",
            ["Arquitetura geral descrita na sabatina bate com o README."],
            ["Terminologia MQTT vs. buffer local diferiu levemente."],
        ),
    },
    "frevo": {
        "c1_1": (
            6.5,
            "Proposta viável com TF-IDF + Regressão Logística, mas superdimensionada ao usar LLM de 70B por frase.",
            ["Parte da classificação usa ML clássico adequado."],
            ["Uso de LLM de 70B onde NLP tradicional ou SLM local atenderia."],
        ),
        "c1_2": (
            7.0,
            "ADRs consistentes em embeddings, porém sem justificar completamente o descarte de modelos destilados.",
            ["Vínculo claro com o recorte do ODS 4."],
            ["Lacuna na justificativa de descarte do BERTimbau destilado."],
        ),
        "c2_1": (
            7.0,
            "Estimativa básica coerente (R$ 0,08/redação), sem detalhamento de fila em picos de prova.",
            ["Custo unitário calculado explicitamente."],
            ["Gargalo de concorrência em semana de provas pouco detalhado."],
        ),
        "c2_2": (
            7.0,
            "Prevê anonimização (LGPD), revisão docente e mitigação básica de viés linguístico regional.",
            ["Mantém revisão humana docente como salvaguarda."],
            ["Falta detalhamento operacional da métrica de viés."],
        ),
        "c3_1": (
            7.5,
            "README claro e diagrama funcional ligando pré-processamento, classificação e recomendação.",
            ["Documentação compreensível para avaliação técnica."],
            [],
        ),
        "c3_2": (
            7.0,
            "Declara uso de Gemini e Copilot e resume o processo de revisão pela equipe de dados.",
            ["Transparência no uso das ferramentas."],
            ["Poderia detalhar exemplos concretos de correção."],
        ),
        "c4_1": (
            7.0,
            "Exposição organizada em 7m55s dentro do limite, com leitura pontual dos slides de métricas.",
            ["Cumprimento do tempo de 8 minutos."],
            ["Ritmo um pouco preso aos slides na parte quantitativa."],
        ),
        "c4_2": (
            7.5,
            "Semáforo de competências funciona bem como recurso visual, ainda que parcialmente integrado.",
            ["Facilita a compreensão do roteador de trilhas."],
            [],
        ),
        "c5_1": (
            7.5,
            "Defendeu as decisões gerais e reconheceu limites de custo na sabatina.",
            ["Coerência na argumentação do integrante sorteado."],
            ["Não soube quantificar latência sob carga de pico."],
        ),
        "c5_2": (
            8.0,
            "Coerência mantida com o repositório, com pequena imprecisão terminológica sem impacto grave.",
            ["Alinhamento geral entre README, slides e sabatina."],
            [],
        ),
    },
    "recife_ai": {
        "c1_1": (
            8.5,
            "Excelente escolha discriminativa (ConvNeXt-Tiny calibrado + XGBoost) evitando LLMs pesados.",
            ["Arquitetura híbrida enxuta e interpretável para triagem clínica."],
            [],
        ),
        "c1_2": (
            8.5,
            "3 ADRs bem fundamentados comparando métodos de calibração e referências ISIC.",
            ["Comparação explícita entre Platt e Temperature Scaling."],
            [],
        ),
        "c2_1": (
            6.5,
            "Estimativa básica de GPU T4 (R$ 190/mês) e SLA de 2 minutos, sem modelar picos sazonais.",
            ["Orçamento compatível com cenário de UBS."],
            ["Falta análise de gargalo em filas sazonais."],
        ),
        "c2_2": (
            7.0,
            "Identifica LGPD, viés por fototipo e fallback médico, com detalhamento operacional moderado.",
            ["Prevê revisão médica obrigatória."],
            ["Protocolo operacional de auditoria de viés pouco detalhado."],
        ),
        "c3_1": (
            8.5,
            "Repositório bem organizado com README completo, diagrama de sequência e fluxo rastreável.",
            ["Documentação técnica clara e consistente."],
            [],
        ),
        "c3_2": (
            8.0,
            "Declara ferramentas de IA e resume a validação clínica simulada conduzida por dois membros.",
            ["Revisão em dupla documentada."],
            [],
        ),
        "c4_1": (
            6.5,
            "Apresentação dentro do tempo (7m50s), porém com ritmo irregular e leitura parcial de slides.",
            ["Linguagem acessível para contextualizar triagem médica."],
            ["Leitura parcial de slides comprometeu fluidez."],
        ),
        "c4_2": (
            6.5,
            "Analogia funcional de pulseira de risco, pouco integrada à explicação da calibração.",
            ["Auxilia na compreensão da priorização de fila."],
            ["Conexão superficial com o conceito técnico central."],
        ),
        "c5_1": (
            1.5,
            "Integrante sorteado não soube explicar escolhas fundamentais (ConvNeXt-Tiny e calibração).",
            [],
            ["Falta de domínio coletivo na sabatina; respostas vagas e contraditórias."],
        ),
        "c5_2": (
            0.0,
            "Contradição grave: afirmou usar LLM multimodal na nuvem, contrariando o ensemble documentado.",
            [],
            ["Defesa oral incompatível com README, ADRs e diagrama submetidos."],
        ),
    },
}

_TEAM_MATCHERS = (
    ("ODS 2 - Fome Zero", "capivara"),
    ("ODS 6 - Agua e Saneamento", "mangue"),
    ("ODS 4 - Educacao de Qualidade", "frevo"),
    ("ODS 3 - Saude e Bem-Estar", "recife_ai"),
)


class MockGrupoJudgeClient:
    """Deterministic offline judge matching blinded team profiles and criteria."""

    def __init__(self):
        self.calls: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append(user)
        criterion_match = _CRITERION_RE.search(user)
        if not criterion_match:
            raise ValueError("Could not find criterion_id in prompt")
        criterion_id = criterion_match.group(1)

        team_key = next((key for marker, key in _TEAM_MATCHERS if marker in user), None)
        if team_key is None:
            raise ValueError("Unknown mocked team profile")

        score, rationale, evidence, red_flags = _MOCK_EVALUATIONS[team_key][criterion_id]
        return json.dumps(
            {
                "criterion_id": criterion_id,
                "score": score,
                "rationale": rationale,
                "evidence": evidence,
                "red_flags": red_flags,
            },
            ensure_ascii=False,
        )


def run_mock(output_dir: Path | None = None) -> tuple[list[dict], Path, MockGrupoJudgeClient]:
    """Run the Desafio em Grupo pipeline offline and write standard bee-judgy reports."""
    config = load_config(CONFIG_PATH)
    client = MockGrupoJudgeClient()
    ranking = Pipeline(config, client, use_cache=False).run()
    output = write_reports(ranking, config, output_dir=output_dir)
    return ranking, output, client


def main() -> int:
    ranking, output, client = run_mock()
    selected = [item for item in ranking if item.get("selected")]
    print(f"Evaluated {len(ranking)} teams ({len(client.calls)} criterion calls), selected {len(selected)}.")
    for item in ranking:
        score = "-" if item.get("final_score") is None else f"{item['final_score']:.2f}/10"
        print(f"  {item.get('rank') or '-':>2}. {item['candidate']['equipe']}: {score} [{item['decision']}]")
    print(f"Reports written to {output}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
