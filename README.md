# Sensibilidade à ordem das alternativas em modelos de decisão

Código e resultados do trabalho da disciplina de Processamento de Linguagem Natural (UFG) sobre modelos de decisão de passagem direta ("System One"): como a **ordem em que as alternativas são apresentadas** muda a escolha do modelo, e como essa sensibilidade se manifesta nas **representações internas** do Laya multilíngue (sondas lineares, autoencoders esparsos, remoção de subespaços e intervenções entre ordens).

## Conteúdo

```text
src/                         biblioteca: carga dos modelos, captura de ativações, SAE, sondas, intervenções
scripts/                     scripts de experimento e análise, em pacotes por área (ver abaixo)
tests/                       testes unitários (66, rodam sem GPU)
docs/protocolos/             critérios e hipóteses fixados antes de rodar cada experimento
results/                     tabelas, resumos em JSON/CSV, figuras e cartões de features
pyproject.toml, uv.lock      ambiente reproduzível (uv)
```

### Scripts

Cada script é um módulo Python: `uv run python -m scripts.<área>.<script> --help`.

| área | o que faz | scripts |
|---|---|---|
| `scripts/behavior` | diagnóstico comportamental: acurácia e taxa de troca por posição | `run_phaseA` |
| `scripts/probing` | ativações nos marcadores de opção e sondas lineares por camada | `run_extract`, `run_probes`, `run_probe_oof` |
| `scripts/sae` | corpus, extração de tokens, treino e qualidade dos SAEs, estatísticas e atribuição por feature, cartões, ablação, estabilidade entre sementes, comparação base × ajustado | `run_corpus`, `run_extract_tokens`, `run_sae_train`, `run_sae_quality`, `run_feature_stats`, `run_feature_attribution`, `run_feature_cards`, `run_massive_markers`, `run_ablation`, `run_seed_stability`, `run_part_c_compare` |
| `scripts/rotation` | rotações cíclicas das opções, sondas de posição e conteúdo, remoção do subespaço de posição, ablação de features de posição, comparação entre modelos, figuras | `run_rotation_extract`, `run_rotation_analysis`, `run_rotation_compare`, `run_position_probes`, `run_position_causal`, `run_position_seed`, `run_position_figures` |
| `scripts/position_mechanism` | intervenções (activation/path patching) entre ordens, fatorial por grupo de tokens, confirmação prospectiva, transmissão pelo SAE e as análises offline | `run_position*`, `analyze_position*`, `select_position_sae_features` |

## Instalação

```bash
uv sync                 # Python 3.14 (ver .python-version), torch 2.15
uv run pytest           # 66 testes, sem GPU
```

Os experimentos que rodam os modelos exigem uma GPU CUDA (ou MPS no macOS para execuções pequenas). As análises offline (`analyze_position*`, `run_rotation_analysis`, `run_position_figures`) leem arquivos já gerados e não carregam modelos.

## Dados e modelos

- Dataset: `LocalLLaMA/typed-decisions`, revisão `c76749ec58bd8c3d2ea706b31c333a9059c38f90` (perguntas de escolha, de nota e de sim/não).
- Laya multilíngue: `convaiinnovations/laya`, subpasta `multilingual`, revisão `7b928d828b7b0e022f929d9bd2e44165aa270148`; par em inglês na revisão `e333cb7c823cd1787276228260f56d02fbf5180b` (base e ajustado ao benchmark).
- Partições: descoberta, desenvolvimento e teste definidas em `src/datasets.py`; escolhas (camada, subespaço, features) usam só a descoberta, e o teste só confirma.
- **Não versionados** por tamanho: pesos dos SAEs, ativações por decisão, atribuições por feature e estatísticas de estado.

## Resultados

| pasta | conteúdo |
|---|---|
| `results/behavior` | tabelas e figuras do diagnóstico comportamental |
| `results/validation` | checagens de paridade e de precisão numérica |
| `results/probe_typed` | sondas lineares por camada |
| `results/sae_features` | SAEs (qualidade, estatísticas e cartões de features), rotações das opções, ablações, experimentos causais de posição, comparação entre modelos |
| `results/position_mechanism_analysis` | análises offline das intervenções entre ordens, por etapa (descoberta, desenvolvimento, fatorial, caminho, confirmação) |
| `results/position_sae_analysis` | análises do SAE no mecanismo (auditoria, piloto, features) |

## Protocolos

`docs/protocolos/` reúne os critérios, hipóteses e expectativas fixados **antes** de cada experimento, com as emendas datadas e os desvios declarados. Os textos foram limpos de referências à infraestrutura de execução, sem alterar critérios, hipóteses nem números; por isso os hashes `protocol_sha256` gravados em `results/position_mechanism_analysis` referem-se às versões originais dos arquivos (disponíveis no histórico do git).
