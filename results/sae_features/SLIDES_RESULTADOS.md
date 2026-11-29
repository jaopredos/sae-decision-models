# Resultados para os slides: figura, número e arquivo-fonte de cada um

Tudo abaixo está versionado neste repositório. Caminhos relativos a `results/`. Figuras em inglês (já prontas). O que se pode e o que não se pode afirmar: `sae_features/RESULTADOS_PARA_O_TRABALHO_FINAL.md` §12; narrativa e ressalvas: `sae_features/PLANO_POSICAO.md`.

Pergunta (reduzida): **"O que acontece internamente nos modelos System One que causa sensibilidade à posição?"** Sensibilidade = a escolha muda quando só a ordem das opções muda (taxa de troca, nas rotações cíclicas das opções). Foco em `score`.

| # | mensagem do slide | figura | números (teste, `score`, salvo indicação) | fonte |
|---|---|---|---|---|
| 1 | O fenômeno existe e é grande, num modelo só | `sae_features/position_causal/flip_by_model.png` | taxa de troca em `score`: multilíngue **0,833**, base em inglês 0,307, ajustado 0,212; em `choice` 0,393 / 0,383 / 0,125; em `noul` 0,062 / 0,142 / 0,068 | `sae_features/rotation_compare/compare.json` |
| 2 | Em `score` o viés é de posição; em `choice`, de conteúdo | `sae_features/rotation/position_preference_choice.png` | `score`: 1ª opção escolhida 6,8% (esperado 25%), última +10,9 p.p.; `choice`: maior desvio por posição 3,2 p.p. (limiar fixado 5) | `sae_features/rotation/behaviour.json` |
| 3 | Onde a posição vive por dentro (variância) | `sae_features/rotation/eta_by_layer.png` | η² de posição 0,96 (camada 1) a 0,91 (camada 4), 0,13 (camada 8); conteúdo assume entre a 4 e a 6 | `sae_features/rotation/eta_by_layer.csv` |
| 4 | A posição fica legível em todas as camadas, e o conteúdo também | `sae_features/position_probes/probes_by_layer.png` | posição legível ~1,00 até a camada 21 (0,98 na 22; 0,64 na cabeça); sonda de resposta com posição descorrelacionada **0,559** (IC95% 0,539–0,579) contra 0,334 do Laya com ordem balanceada e 0,318 de acaso | `sae_features/position_probes/probes_by_layer.csv`, `summary.json` |
| 5 | **Teste causal:** remover o subespaço de posição | `sae_features/position_causal/causal_by_layer.png` | camada 22: troca 0,829 → 0,665 (**−16,4 p.p.**), acurácia +1,6; camada 14: −17,9; **14 + 22: −20,5 (~25%)**, acurácia +2,4; camadas 1–6 e 10: a troca sobe; cabeça de decisão: sobe | `sae_features/position_causal/subspace_single/`, `subspace_onward/`, `subspace_tail_sets/` (`summary.json`, `conditions.csv`) |
| 6 | Poucas features carregam parte do sinal | (tabela, sem figura) | `enc_17`: 5 ou 20 features reduzem a troca em **−10,0 e −10,9 p.p.**, acurácia −0,6; segunda semente do SAE: −6,8 e −8,4; `enc_08`: nenhum efeito; das 20 features da semente 0, 8 reaparecem entre as de posição da semente 1 (0,40) | `sae_features/position_causal/features_ml_enc17_k32/`, `features_ml_enc17_k32_s1/`, `seed_overlap_enc_17.json` |
| 7 | Contexto: o que o modelo "sabe" (etapa 3) | `probe_typed/acc_by_layer_en.png` | probe linear camada 17: **0,574** contra 0,349 do Laya, 0,483 de "sempre a classe mais comum"; correção: o probe dependia da ordem original (cai sob rotação) | `probe_typed/REPORT.md`, `probe_typed/probe_by_layer.csv` |
| 8 | Limites e onde erramos | — | só `score` e só o multilíngue; o efeito explica no máximo ~25%; 26 células avaliadas no dev e 4 qualificaram (3 replicam no teste); expectativas desmentidas; critério do ajuste fino falhou por 0,5 p.p. (−9,5, IC95% −14,1 a −5,5) | `sae_features/PROTOCOLO.md` (adendos das emendas 7 e 8) |

## Dois números que costumam ser pedidos em pergunta
- **Quanto da sensibilidade o efeito explica?** 14 + 22: 20,5 / 82,9 ≈ 25%. Camada 22 sozinha: ~20%. Sobram ~62% das decisões trocando.
- **É acaso?** Cada efeito é comparado com 20 subespaços aleatórios do mesmo tamanho (dispersão de ~±2 p.p.) e com um controle de conteúdo (≈ 0): o efeito é dezenas de vezes maior; o p empírico mínimo com 20 sorteios é 0,048.

## Onde estão as tabelas completas
`sae_features/REPORT.md`: §8 (rotação), §9 (sementes), §10 (causa da sensibilidade; §10.6 a §10.8 são as emendas 8). Estatísticas por feature leves de cada SAE: `sae_features/<SAE>/`. As estatísticas de estado e as atribuições `.npz` (pesadas) e os pesos dos SAEs ficam fora do GitHub.
