# Pergunta de pesquisa e síntese entre os estudos

## Pergunta recomendada

> **Como a sensibilidade à ordem das alternativas se manifesta nas representações internas do Laya multilíngue, e como intervenções nessas representações afetam suas decisões?**

Essa formulação corresponde às evidências disponíveis. Ela restringe o objeto ao checkpoint estudado, inclui representação, transmissão e efeitos de intervenções, e não exige descobrir a origem completa do fenômeno ou uma causa universal entre modelos System One.

Para explicitar a tarefa, pode-se acrescentar: **em perguntas de escolha (`choice`) e de pontuação (`score`), respeitando os protocolos de cada uma**. Não se deve apresentar os achados de `score` como confirmação automática do mecanismo de `choice`.

Título sugerido: **Representação e transmissão da sensibilidade à ordem no Laya multilíngue**.

## Relação com a pergunta original

A pergunta original era: “O que acontece internamente nos modelos System One que causa sensibilidade à posição?” Ela combinava origem, processamento interno e generalização entre modelos. Os estudos sustentam uma resposta mais delimitada.

O adendo “sabemos o que acontece, mas não o que causa” é adequado se “causa” significar a origem inicial e completa da dependência da ordem. Entretanto, as evidências não são apenas observacionais: intervenções mostram que determinadas representações conseguem transmitir o efeito e, em outro recorte, que remover sinais associados à posição reduz a sensibilidade. Isso sustenta **contribuições causais parciais sob as intervenções**, sem identificar a origem última ou uma explicação completa.

Esta reformulação é uma síntese redacional posterior aos estudos. Não substitui hipóteses, critérios ou protocolos registrados antes das respectivas avaliações e não transforma resultados exploratórios em confirmatórios.

## Subperguntas respondidas e seus limites

### 1 Como o comportamento depende da apresentação

**Com que frequência reordenar alternativas muda a resposta, e existe preferência marginal por determinadas posições?**

São medidas diferentes. Um modelo pode mudar de escolha com a ordem sem preferir consistentemente um slot na média. A branch `sae-features` encontrou, em `choice`, desvios marginais por posição abaixo do limiar registrado de 5 pontos percentuais (máximo de 3,2 p.p.), enquanto continuavam ocorrendo mudanças de escolha. Portanto, não atingir aquele critério de viés marginal não demonstra invariância à ordem.

Em `score`, a preferência marginal foi maior: nas rotações de quatro opções, a primeira posição teve desvio de aproximadamente −18 p.p. A escala é ordinal e os textos incluem os níveis, de modo que reordenar também altera a apresentação esperada da escala. Os estudos não separaram completamente posição, distância, vizinhança e ordem esperada dos níveis.

### 2 Quais representações e caminhos transmitem a mudança em choice

**Alterações nos demais tokens de enc_17 conseguem influenciar as pontuações através dos marcadores atualizados em enc_18?**

Sim, sob o transplante definido em `position-mechanism`. Ao restaurar os demais tokens receptores na saída de enc_18, deixando passar apenas os marcadores atualizados, o efeito permaneceu acima do controle isotrópico de mesma norma. O contraste primário prospectivo no teste foi **0,3754**, IC95% **[0,3629; 0,3867]**, nos **400 casos/600 decisões choice**.

Esse número é uma projeção de mudanças de logits centrados, não porcentagem de viés explicado ou proporção de mediação causal. O estudo confirma a capacidade desse caminho de transmitir a alteração em estados internos híbridos; não demonstra necessidade em toda inferência natural, origem inicial ou uma cabeça específica.

### 3 Quanto a representação SAE preserva desse efeito

**O SAE de enc_17 consegue representar e transmitir o contraste pelo caminho identificado, preservando o residual receptor?**

Na auditoria de descoberta de `position-sae-mechanism`, sim. Os mesmos **64 casos/94 decisões choice** deram:

| Intervenção no caminho demais17 → marcadores18 | Projeção | IC95% por caso |
|---|---:|---:|
| Ativações originais completas | 0,3782 | 0,3379–0,4218 |
| Ativações originais no domínio elegível | 0,3773 | 0,3366–0,4224 |
| Delta reconstruído pelo SAE, residual receptor preservado | 0,3205 | 0,2784–0,3555 |
| Delta do residual de reconstrução | 0,0574 | 0,0362–0,0761 |
| Reconstruído menos quatro ruídos de norma pareada | 0,3062 | 0,2699–0,3366 |

O SAE enc_17 preserva informação funcional relevante, embora a reconstrução não seja perfeita e haja contribuição residual. O SAE enc_08 falhou no critério de preservação do contraste dos demais tokens; isso não é uma refutação geral de SAEs.

Esses resultados são de descoberta, não uma confirmação nova no desenvolvimento ou teste. A versão remota consultada ainda não apresenta uma atribuição causal conclusiva a um conjunto pequeno de features selecionadas. O fato de o delta reconstruído transmitir efeito não identifica quais latentes são responsáveis, nem seus conceitos semânticos.

### 4 Quais intervenções reduzem a sensibilidade em score

**Remover subespaços associados à posição ou conjuntos de features SAE altera a sensibilidade, mantendo desempenho dentro dos critérios definidos?**

A branch `sae-features` relata evidências afirmativas para alguns recortes de `score` no multilíngue:

| Intervenção | Mudança na taxa de troca no teste | Mudança pontual de acurácia |
|---|---:|---:|
| Remover subespaço de posição em enc_22 | −16,4 p.p. [−19,8; −13,1] | +1,6 p.p. |
| Remover subespaços em enc_14 e enc_22 | −20,5 p.p. [−24,1; −17,1] | +2,4 p.p. |
| Zerar 20 features SAE enc_17 associadas à posição, seed 0 | −10,9 p.p. [−13,2; −8,6] | −0,6 p.p. |
| Mesma seleção por regra, SAE seed 1 | −8,4 p.p. [−10,4; −6,4] | −0,3 p.p. |

São resultados de um estudo com controles e critérios próprios. Sustentam uma contribuição dos sinais removidos à sensibilidade medida sob essas intervenções. Não estabelecem causalidade exclusiva, origem no treinamento, necessidade de cada feature individual ou seletividade para posição pura.

Os efeitos agregados das features se repetem entre sementes, mas as listas e correspondências individuais não são invariantes. Não cabe nomear um índice como “a feature do viés” em todos os SAEs. A estabilidade das listas da ablação de erro e a estabilidade das listas associadas à posição também são análises diferentes.

## Como os estudos se complementam

| Linha de trabalho | Tarefa e contribuição principal | Limite da conclusão |
|---|---|---|
| position-mechanism | `choice`: localiza e confirma um caminho funcional até os marcadores | Transmissão sob transplante; não origem inicial |
| position-sae-mechanism | `choice`, descoberta: o SAE enc_17 preserva e transmite sinal pelo mesmo caminho | Ainda não atribui o efeito conclusivamente a features selecionadas |
| sae-features, rotações e intervenções de posição | Principalmente `score`: sondas, remoção de subespaços e ablação de features modificam a sensibilidade | Não separa todos os fatores de posição/escala; não é o mesmo protocolo de `choice` |

Os resultados não são contraditórios. “Não há forte preferência marginal por slot em choice” pode coexistir com “a ordem muda respostas em choice”. “O SAE transmite parte do contraste” pode coexistir com “ainda não identificamos features específicas”. E reduzir mudanças de escolha em `score` não prova que o mesmo subconjunto seja responsável pelo caminho de `choice`.

As métricas não devem ser somadas ou comparadas como percentuais equivalentes: **0,3754 e 0,3062 são coeficientes de projeção; −20,5 p.p. é redução absoluta de taxa de troca**. Os grupos de tokens, controles, domínios elegíveis, sementes e papéis das partições também diferem.

Os comparativos entre checkpoints em `sae-features` reforçam o limite de generalização: as taxas de troca variam entre multilíngue, base em inglês e ajustado. Essas redes diferem em arquitetura e treinamento; a comparação comportamental não demonstra que o treinamento multilíngue seja a causa.

## Resposta integrada à pergunta reformulada

> No Laya multilíngue, a reordenação das alternativas altera decisões e representações de maneira dependente da tarefa. Em perguntas choice, intervenções identificam um caminho dos demais tokens de enc_17 aos marcadores atualizados em enc_18 que transmite o contraste até os logits; a representação reconstruída pelo SAE de enc_17 preserva parte funcional desse sinal na descoberta. Em score, remover subespaços e conjuntos de features associados à posição reduz a taxa de troca sob os critérios avaliados. Em conjunto, os estudos caracterizam representação, transmissão e contribuições causais parciais da informação associada à ordem, sem explicar completamente sua origem inicial ou um mecanismo universal.

**A pergunta reformulada é respondida no nível de componentes, representações e intervenções avaliados.** A pergunta ampla sobre a origem universal da sensibilidade não é. Atribuição semântica a features individuais, seletividade entre posição/escala/conteúdo e generalização exigem investigação adicional.

## Fontes e estado considerado

Síntese documental de 29/11/2026, sem novas inferências. Os resultados de outras branches são reportados conforme seus documentos e não foram reexecutados nesta atualização.

- `position-mechanism`: commit [2317b25](https://github.com/jaopredos/sae-decision-models/tree/2317b25b7a4e4001eb69fc72b0d50dc7eb9ef1c7), em especial [confirmação](https://github.com/jaopredos/sae-decision-models/blob/2317b25b7a4e4001eb69fc72b0d50dc7eb9ef1c7/docs/position-mechanism/confirmation/REPORT.md).
- `position-sae-mechanism`: [relatório remoto em 822512d](https://github.com/jaopredos/sae-decision-models/blob/822512d3f0791287a7e06206b17f12f699a4366b/docs/position-sae-mechanism/REPORT.md), auditoria A, job 4507. Não confundir pilotos de features com resultados populacionais completos.
- `sae-features`: [relatório em 00692d4](https://github.com/jaopredos/sae-decision-models/blob/00692d4c12114a9259166778ee4e817c2691cbd8/results/sae_features/REPORT.md), seções 8–10, e [protocolo](https://github.com/jaopredos/sae-decision-models/blob/00692d4c12114a9259166778ee4e817c2691cbd8/results/sae_features/PROTOCOLO.md), emendas 6–8.

Esta documentação integra as conclusões sem fazer merge das branches de implementação ou modificar protocolos já executados.
