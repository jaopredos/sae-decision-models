# Relatório dos experimentos de sensibilidade à ordem no Laya

Este relatório documenta o estudo `position-mechanism` consolidado em `2317b25`. A [síntese entre branches e pergunta reformulada](RESEARCH_QUESTION.md) incorpora os resultados posteriores dos estudos de SAE, preservando os escopos e critérios originais.

## Resumo e resposta direta

**Respondemos parcialmente à pergunta original.** Não identificamos uma causa geral da sensibilidade à posição em todos os modelos System One. Identificamos e confirmamos, no checkpoint multilíngue do Laya estudado, um caminho interno que consegue transmitir a mudança de pontuações provocada pela reordenação das alternativas.

O principal resultado foi confirmado prospectivamente em **400 casos e 600 decisões choice**: o efeito do caminho superou o controle de ruído por **0,3754**, com intervalo de confiança de 95% **[0,3629; 0,3867]**, atendendo ao critério registrado antes dessas intervenções no teste. Esse coeficiente não significa que explicamos 37,54% do viés.

## 1 Pergunta e escopo

A pergunta que motivou o projeto foi:

> O que acontece internamente nos modelos System One que causa sensibilidade à posição das alternativas?

Ela contém duas questões diferentes: onde e como a mudança de ordem influencia a decisão, e por que essa dependência surge inicialmente. Nossos experimentos avançaram sobretudo na primeira.

Operacionalizamos a investigação assim: manter pergunta, estado do caso, IDs e descrições das alternativas; modificar apenas a apresentação das alternativas; comparar as escolhas e pontuações pela identidade semântica original; intervir nas representações internas para testar quais componentes conseguem transmitir a diferença entre ordens.

Uma mudança de escolha não precisa ser um erro. O modelo pode acertar em uma ordem e errar em outra, ou errar de maneiras diferentes. Portanto, a investigação da ordem não usou “modelo errou” como seu alvo principal.

O escopo empírico foi um checkpoint público do Laya multilíngue, perguntas choice do Typed Decisions, inferência determinística em avaliação e intervenções nas ativações. Não treinamos novos modelos ou SAEs nesta linha de experimentos. Os trabalhos anteriores do grupo com probes e SAEs serviram como contexto e infraestrutura, não como resultados novos desta etapa.

## 2 Arquitetura que investigamos

Nesse checkpoint, o Laya é um modelo de decisão de passagem direta: recebe um caso e uma pergunta tipada e atribui pontuações às alternativas. Não usamos geração de justificativas ou cadeias de raciocínio como evidência de seu mecanismo.

A entrada tem aproximadamente esta organização:

```text
[CLS] pergunta [SEP]
[MASK] ID_A: descrição da alternativa A
[MASK] ID_B: descrição da alternativa B
...
[SEP] estado do caso [SEP]
```

Cada alternativa tem um marcador `[MASK]`. Depois do processamento, o vetor nesse marcador funciona como um ponto de leitura contextualizado da alternativa. O percurso é:

```text
Pergunta, alternativas e estado
             ↓
Encoder da família ModernBERT/mmBERT
             ↓
Duas camadas Transformer da cabeça de decisão
             ↓
Scorer aplicado ao marcador de cada alternativa
             ↓
Pontuações e probabilidades das alternativas
```

No código inspecionado, o scorer usa LayerNorm → Linear → GELU → Linear. O token `[CLS]` tem função auxiliar; ele não é o vetor diretamente usado para pontuar cada opção.

O encoder contextualiza os tokens considerando suas relações posicionais. Isso permite que reordenar alternativas mude as representações. **Permitir sensibilidade na arquitetura não prova qual componente produz o viés observado.** A arquitetura ModernBERT tem fundamentação no trabalho de Warner et al.; os detalhes do scorer e da serialização do Laya foram conferidos no pacote e no repositório. [Warner et al., ModernBERT](https://arxiv.org/abs/2412.13663).

Os rótulos enc_17 e enc_18 designam as saídas da 17ª e da 18ª camadas do encoder. enc_18 corresponde a `encoder.layers[17]` no índice Python. O bloco inspecionado atualiza o residual por atenção e depois por uma MLP local a cada token:

```text
u = h + Atenção(LayerNorm(h))
y = u + MLP(LayerNorm(u))
```

A atenção permite comunicação entre tokens; a MLP transforma cada vetor separadamente. Essa distinção é central para o teste de caminho que fizemos depois.

## 3 De onde vieram os métodos

### Procedência e adaptação

Não reproduzimos um único artigo do começo ao fim. Adaptamos intervenções conhecidas à arquitetura de decisão do Laya e ao problema de reordenação. O fatorial por grupos de tokens, a sequência de restaurações no bloco 18 e o coeficiente de projeção foram escolhas específicas deste estudo.

As referências abaixo foram verificadas nesta revisão como fundamentação conceitual e metodológica. A documentação original não registra que todas tenham sido consultadas durante a implementação; não se deve apresentar essa bibliografia retrospectiva como uma sequência histórica de decisões que não foi documentada.

| Referência | Contribuição para interpretar o nosso desenho |
|---|---|
| Huang et al., 2026, *Consider, Then Choose: Order-Invariant Decisions in System One Models* | Contexto diretamente relacionado: sensibilidade à ordem em decisões System One e comparações com alternativas contrabalanceadas. O artigo propõe Runoff; nosso estudo investigou mecanismos internos e não demonstrou um novo Runoff. |
| Pezeshkpour e Hruschka, 2024, *Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions* | Fundamenta medir robustez mantendo conteúdo e reordenando alternativas. Seus resultados em LLMs não estabelecem o mecanismo interno do Laya. |
| Zheng et al., 2024, *Large Language Models Are Not Robust Multiple Choice Selectors* | Motiva separar posição e preferência por IDs. A explicação de viés de tokens encontrada nesses modelos não deve ser transferida automaticamente ao scorer do Laya. |
| Vig et al., 2020, *Causal Mediation Analysis for Interpreting Neural NLP: The Case of Gender Bias* | Fundamenta investigar componentes internos como mediadores por intervenções. Não transforma automaticamente nosso coeficiente em efeito de mediação causal formal. |
| Meng et al., 2022, *Locating and Editing Factual Associations in GPT* | Exemplo de causal tracing: substituir/restaurar ativações para localizar computações relevantes. Não aplicamos ROME nem editamos pesos. |
| Wang et al., 2023, *Interpretability in the Wild* | Fundamenta o raciocínio de path patching: restringir caminhos pelos quais uma alteração pode influenciar a saída. Nosso bloqueio por grupos de tokens é uma adaptação, não uma reprodução literal do circuito IOI. |
| Zhang e Nanda, 2024, *Towards Best Practices of Activation Patching* | Mostra que métricas e formas de perturbação podem mudar a localização obtida; fundamenta explicitar controles, métricas e limites dos transplantes. |
| Efron, 1979, *Bootstrap Methods: Another Look at the Jackknife* | Fundamenta a reamostragem bootstrap. A escolha de reamostrar casos inteiros veio da estrutura de dependência dos nossos dados. |

Fontes primárias: [Huang et al.](https://arxiv.org/abs/2610.18233), [Pezeshkpour e Hruschka](https://aclanthology.org/2024.findings-naacl.130/), [Zheng et al.](https://arxiv.org/abs/2309.03882), [Vig et al.](https://arxiv.org/abs/2004.12265), [Meng et al.](https://arxiv.org/abs/2202.05262), [Wang et al.](https://arxiv.org/abs/2211.00593), [Zhang e Nanda](https://arxiv.org/abs/2309.16042), [Efron](https://doi.org/10.1214/aos/1176344552).

## 4 Dados e avaliação

Usamos o checkpoint `convaiinnovations/laya`, subpasta multilingual, revisão `7b928d828b7b0e022f929d9bd2e44165aa270148`, com Laya 0.4.30. O dataset foi `LocalLLaMA/typed-decisions`, revisão `c76749ec58bd8c3d2ea706b31c333a9059c38f90`.

| Partição | Casos | Decisões choice | Papel |
|---|---:|---:|---|
| Descoberta | 1.020 | 1.541 | Mapear o fenômeno, localizar componentes e formular hipóteses |
| Desenvolvimento | 180 | 259 | Replicar o contraste selecionado entre camadas |
| Teste | 400 | 600 | Confirmar o contraste do caminho acima do ruído após congelar a hipótese |

Para intervenções exploratórias, selecionamos por hash 64 casos de descoberta, contendo 94 decisões; na replicação do desenvolvimento, 64 casos continham 91 decisões. Essa seleção não dependia de erro, flip ou intensidade do efeito.

O teste já havia aparecido em trabalhos anteriores do grupo. A confirmação foi prospectiva para estas intervenções e este contraste primário; não é correto chamá-lo de conjunto nunca examinado pelo grupo.

## 5 Experimentos e resultados

### Experimento 1 Identificar o efeito comportamental

**Pergunta:** a mesma alternativa recebe tratamento diferente quando a ordem muda?

**Procedimento:** todas as permutações para quatro alternativas; rotações e rotações reversas para cinco. As probabilidades, logits e escolhas são alinhados pela identidade da alternativa. Isso impede confundir um índice que mudou de lugar com uma mudança real de resposta.

**Por que informa:** ao preservar o conteúdo e alterar a apresentação, podemos atribuir a diferença observada à reordenação conjunta. Porém, reordenar também muda posições absolutas, distâncias e vizinhança; não isolamos “posição ordinal pura”. A literatura de robustez a opções sustenta esse diagnóstico, mas não fornece sozinha uma explicação interna.

| Condição em descoberta | Decisões com alguma mudança entre ordens |
|---|---:|
| Original | 66,19% — IC95% 63,78–68,48% |
| Estado vazio | 83,13% — IC95% 81,47–84,71% |
| IDs renomeados | 66,45% — IC95% 63,99–68,80% |

Sem estado, o fenômeno persiste e aumenta. Isso não demonstra que o modelo ignore o estado em entradas naturais. Renomear IDs não elimina a sensibilidade, mas altera a escolha em 52,59% das apresentações pareadas; portanto, IDs não são irrelevantes.

Também trocamos estados entre casos compatíveis. Como essa troca permuta o conjunto completo dentro da mesma especificação de perguntas, sua distribuição marginal agregada é igual por construção. Não tratamos essa igualdade como evidência independente. A mudança pareada de escolha foi 52,77%, descritivamente.

No teste, usando apenas o par canônica/rotação, **138 de 600 decisões mudaram a escolha: 23,0%**. Isso não contradiz os 66,19% anteriores: “muda em alguma de várias ordens” e “muda neste par” medem eventos distintos.

### Experimento 2 Localizar a transmissão por camada

**Pergunta:** em que camadas os marcadores conseguem transmitir a diferença entre ordens?

**Procedimento:** guardar ativações em duas execuções do mesmo caso e transferir os vetores dos marcadores entre elas, sempre da mesma alternativa semântica. Varremos camadas do encoder, normalização final e cabeça, nas duas direções. A doadora não precisa estar correta e a receptora não precisa estar errada: ambas são entradas válidas com ordens diferentes.

**Por que é uma intervenção causal:** o parâmetro e a entrada receptora ficam fixos; o experimento modifica um conjunto identificado de ativações. Se a saída muda na direção da doadora, esse conjunto consegue transmitir o contraste nesse contexto híbrido. Isso não prova que seja o único caminho ou necessário em entradas naturais. O método pertence à família de activation patching/causal tracing, exemplificada por Meng et al. e discutida por Zhang e Nanda.

| Ponto da transferência dos marcadores | Projeção em descoberta |
|---|---:|
| enc_08 | 0,0008 |
| enc_17 | 0,2715 |
| enc_18 | 0,6648 |
| enc_22 | 0,9978 |
| head_1 | 1,0002 |

O aumento entre enc_17 e enc_18 foi **0,3933**, IC95% **[0,3522; 0,4322]**, exploratório. Intervenções precoces nos marcadores podem ser sobrescritas pelo restante da sequência; baixa projeção não prova ausência inicial de informação.

Transferir todos os marcadores imediatamente antes do scorer deve transferir suas pontuações. Esse controle positivo valida a implementação; não localiza a origem do viés.

### Experimento 3 Replicar a diferença entre camadas

Antes de executar no desenvolvimento, fixamos como contraste primário a projeção em enc_18 menos a de enc_17.

| Partição | enc_17 | enc_18 | Diferença e IC95% |
|---|---:|---:|---:|
| Descoberta | 0,2715 | 0,6648 | 0,3933 [0,3522; 0,4322] |
| Desenvolvimento | 0,2528 | 0,6569 | **0,4041 [0,3799; 0,4272]** |

O contraste replicou. O resultado fortaleceu a localização da transmissão e motivou investigar a distribuição da informação entre grupos de tokens; não autorizava afirmar que o bloco 18 cria o viés.

### Experimento 4 Separar marcadores e demais tokens

**Pergunta:** a informação ainda não existe em enc_17 ou apenas não está concentrada nos marcadores?

**Procedimento:** transferir três grupos: marcadores; todos os demais tokens; ambos. Os demais incluem descrições, pergunta, estado e tokens especiais. O alinhamento foi bijetivo por papel, identidade da alternativa e deslocamento dentro do segmento, preservando padding e conferindo IDs.

**Por que informa:** o fatorial distingue a contribuição disponível em cada grupo e na transferência conjunta. Ele evita inferir ausência de mecanismo a partir de uma leitura restrita aos marcadores. Esse fatorial é uma escolha do nosso estudo, aplicada à técnica geral de patching.

| Grupo transferido | enc_17 | enc_18 | enc_final |
|---|---:|---:|---:|
| Marcadores | 0,2715 | 0,6648 | 0,9978 |
| Demais tokens | 0,6942 | 0,3023 | 0,0022 |
| Ambos | 0,9685 | 0,9739 | 1,0000 |

A interpretação é que **os demais tokens já contribuem fortemente em enc_17**, enquanto a intervenção nos marcadores ganha eficácia em enc_18. A saída final concentra o contraste testado nos marcadores, em termos das intervenções realizadas.

Isso não demonstra, sozinho, fluxo direto entre esses grupos. Os demais tokens são muito mais numerosos: em média, 312,41 contra 4,36 marcadores. Também não demonstramos aditividade geral: a projeção média da interação foi pequena, mas sua norma vetorial não era zero.

### Experimento 5 Isolar o caminho pelo bloco 18

**Pergunta:** alterar os demais tokens em enc_17 consegue influenciar a saída por meio dos marcadores atualizados no bloco 18?

**Procedimento:**

1. Transplantar os demais tokens em enc_17, mantendo os marcadores receptores.
2. Deixar o bloco 18 processar essa sequência híbrida.
3. Restaurar os demais tokens receptores na saída de enc_18.
4. Deixar passar às camadas seguintes somente os marcadores atualizados.

**Por que isola um caminho:** depois da restauração, as mudanças no restante da sequência não podem prosseguir diretamente. A diferença de saída que sobrevive deve passar pelas alterações preservadas nos marcadores na fronteira de enc_18. É uma adaptação do raciocínio de path patching e de intervenções em mediadores, fundamentado por Wang et al. e Vig et al.; não reproduz literalmente o circuito IOI desses trabalhos.

Em descoberta, o caminho apresentou projeção **0,3782**, contra **0,0151** de ruído pareado. A diferença foi **0,3631**, IC95% **[0,3311; 0,3979]**. Esse achado motivou o único contraste primário para a confirmação no teste.

### Experimento 6 Testar atualizações de atenção e MLP

No caminho isolado, restauramos nos marcadores a saída receptora da ramificação de atenção ou da MLP, preservando as conexões residuais.

No teste, restaurar a MLP reduziu a projeção de **0,3865 para 0,2720**. O contraste secundário pré-definido foi **0,1145**, IC95% **[0,1083; 0,1204]**. Essa atualização contribui para a mudança transmitida sob a intervenção. Não concluímos que a MLP origine a sensibilidade.

Restaurar atenção zerou o efeito. Entretanto, isso era esperado pela construção: os marcadores entram limpos, sua atenção é restaurada, a MLP é por token e os demais tokens são restaurados ao final do bloco. Trata-se de **controle estrutural**, não de uma prova independente da origem do viés. Restaurar atenção também modifica a entrada da MLP, então os dois efeitos não são parcelas aditivas independentes.

### Experimento 7 Confirmação prospectiva no teste

Congelamos o critério antes de executar essas intervenções no teste: a projeção do caminho deveria superar a média de quatro ruídos isotrópicos com a mesma norma por token, com limite inferior do IC95% pareado por caso acima de zero.

| Resultado | Descoberta | Teste |
|---|---:|---:|
| Caminho pelos marcadores de enc_18 | 0,3782 | 0,3865 |
| Controle de ruído | 0,0151 | 0,0111 |
| Contraste primário | 0,3631 | **0,3754** |
| IC95% do contraste | 0,3311–0,3979 | **0,3629–0,3867** |

**O critério foi atendido nos 400 casos e 600 decisões.** Não redefinimos a hipótese depois de observar o teste. Houve 13.200 execuções das condições, além de referências e controles de alinhamento.

Entre os 138 exemplos que mudavam de escolha no par de ordens, o caminho recuperou a escolha doadora em 37,32% dos pares direcionais, contra 3,62% do ruído. Esse é um resultado secundário descritivo. O contraste primário inclui também os exemplos sem flip.

## 6 Métrica e incerteza

A medida principal foi definida operacionalmente no estudo. Não atribuímos sua fórmula exata a outro artigo.

Para cada decisão e direção, centramos os logits, retirando a média das pontuações das alternativas. Definimos:

- d: vetor de logits centrados da doadora menos os da receptora.
- e: vetor de logits centrados após intervenção menos os da receptora.

A projeção agregada é:

```text
P = soma dos produtos internos <d, e> / soma das normas quadráticas ||d||²
```

No contraste primário, subtraímos do numerador do caminho a média dos quatro numeradores de ruído antes da divisão pelo denominador comum.

P próximo de zero significa pouca componente da mudança na direção do contraste estudado; pode haver mudanças ortogonais. P próximo de um significa forte transferência nessa direção; não garante igualdade de todos os logits. P pode ser negativo ou maior que um.

**0,3754 não é 37,54% de viés explicado, nem uma proporção de mediação causal.** A agregação pondera mais os contrastes maiores. Reportamos também normas, componentes ortogonais, medianas e quantis. No teste, a mediana individual do caminho foi 0,3854 e o caso de maior peso representou 3,92% do denominador agregado.

Usamos 2.000 reamostras bootstrap de casos, semente 0. Todas as perguntas, condições e direções do mesmo caso permaneceram juntas. Essa escolha evita contar permutações ou pares direcionais correlacionados como amostras independentes. O bootstrap tem fundamento clássico em Efron; o agrupamento por caso é a adaptação necessária à nossa amostragem.

## 7 Controles e qualidade

| Controle | Finalidade | Resultado na confirmação |
|---|---|---:|
| Self patch | A instrumentação não deve mudar a saída sem uma edição efetiva | Erro máximo 0 |
| Restaurar todos os tokens em enc_18 | Bloquear completamente a alteração deve recuperar a receptora | Erro máximo 0 |
| Transferir todos os tokens em enc_final | Verificar alinhamento completo e comportamento da cabeça | Erro máximo 0,000001907 |
| Ruído de norma pareada | Comparar a direção das ativações com perturbações isotrópicas de mesma magnitude | Muito abaixo do caminho |
| Reprodução das intervenções anteriores | Verificar consistência entre rotinas e rodadas | Dentro das tolerâncias registradas |

Conferimos também truncamento, colapso de alternativas, IDs, padding, cobertura das condições, manifestos e hashes. A inferência foi FP32, sem TF32, com caminho de execução consistente para referências e intervenções.

O ruído não cobre todos os controles possíveis, e transplantes entre execuções válidas ainda geram estados internos híbridos. Zhang e Nanda documentam que escolhas de perturbação e métrica podem alterar conclusões de localização; nossos controles limitam esse risco, mas não o eliminam.

## 8 Conclusão e significado

### Respondemos sim ou não

**Não, se a pergunta for tomada literalmente em toda a sua extensão: não explicamos a causa geral da sensibilidade à posição nos modelos System One.**

**Sim, respondemos uma subpergunta mecanicista concreta:** identificamos e confirmamos um caminho que consegue transmitir essa sensibilidade no checkpoint do Laya estudado, sob intervenções definidas.

| Afirmação | Situação |
|---|---|
| A reordenação pode mudar a escolha do Laya mantendo o conteúdo | Demonstrado |
| Representações dos demais tokens em enc_17 conseguem influenciar as pontuações pelo caminho dos marcadores atualizados em enc_18 | Confirmado acima do controle especificado |
| A atualização da MLP contribui para esse caminho sob intervenção | Sustentado pelo contraste secundário |
| A camada 18 é onde a sensibilidade nasce | Não demonstrado |
| Uma cabeça específica causa o problema | Não identificado |
| RoPE, janelas ou IDs são a causa única | Não demonstrado |
| O caminho é necessário no processamento natural | Não demonstrado |
| O mesmo mecanismo vale para todos os System One | Não avaliado |
| SAE não funciona para identificar o fenômeno | Não testado nesta etapa |

O principal avanço foi sair de um diagnóstico de saídas para uma evidência causal de transmissão interna. Não reconstruímos um circuito completo com necessidade, suficiência, completude e minimalidade, nem uma explicação sobre o treinamento que criou a preferência.

### Resposta em uma frase

> No checkpoint multilíngue do Laya estudado, confirmamos que mudanças nas representações dos demais tokens na camada 17 podem afetar as pontuações finais por meio dos marcadores atualizados no bloco 18, com contribuição adicional da MLP; isso explica uma rota de transmissão da sensibilidade à ordem, mas não sua origem inicial nem sua universalidade.

### Resposta em um parágrafo

> Nosso estudo mostrou que a sensibilidade do Laya à ordem das alternativas não é apenas uma diferença nas saídas: existe um caminho interno pelo qual representações dos tokens fora dos marcadores, na camada 17, influenciam os marcadores das alternativas durante o processamento do bloco 18 e alteram suas pontuações finais. Isolamos esse caminho por transplantes e restaurações de ativações e confirmamos seu efeito acima de controles de ruído nas 600 decisões choice do teste, com contribuição adicional da atualização da MLP. Assim, fornecemos uma explicação mecanicista parcial e confirmada para o checkpoint estudado. Ainda não determinamos onde a dependência da posição surge inicialmente, quais cabeças a sustentam ou se o mesmo mecanismo aparece em outros modelos System One.

## 9 Artefatos e reprodução

A linha de trabalho está na branch [experiment/position-mechanism](https://github.com/jaopredos/sae-decision-models/tree/experiment/position-mechanism). O conjunto de resultados discutido aqui foi consolidado no commit `2317b25`; a confirmação foi coletada com o código `8366a02`.

| Etapa | Jobs |
|---|---|
| Descoberta e localização | 4056 |
| Replicação em desenvolvimento | 4095 |
| Fatorial | 4099, interrompido por tempo; 4283, retomado e concluído |
| Caminho isolado | 4288 |
| Confirmação prospectiva | 4297 |

Os protocolos, tabelas e análises estão em `docs/position-mechanism/`. Os scripts `analyze_position.py`, `analyze_position_factorial.py` e `analyze_position_path.py` reproduzem as análises offline. As inferências foram feitas em jobs no Sauron; os arquivos por decisão e backups volumosos permanecem fora do Git.

O protocolo confirmatório tem SHA256 `d250aee992736e85245b1e5c6cf5c35c80e6612bb70c11c33d4187de6407ad88`. O resultado do critério primário foi gravado em `docs/position-mechanism/confirmation/confirmation.json`.

O escopo deste relatório é o estudo sem SAE. A comparação com os resultados publicados nas branches de SAE está em [Pergunta de pesquisa e síntese entre os estudos](RESEARCH_QUESTION.md), preservando a diferença entre localizar uma rota de transmissão, identificar contribuições sob intervenção e explicar sua origem inicial.
