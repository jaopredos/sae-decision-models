# Activation patching e path patching nas questões `score` (descoberta)

Escrito e fixado **antes** de rodar. Replica, em questões `score`, o pipeline que o protocolo de `choice` aplicou (`PROTOCOL.md`, `PATH_PROTOCOL.md`), sem alterar os scripts originais.

## Desenho

- Casos: os 64 primeiros da descoberta (ordem hash `case-order-v1`, `choose_cases`), todas as questões `score` deles. Dev e teste **não** são tocados.
- Ordens: canônica `[0..k-1]` e rotação de uma posição, nos dois sentidos (doador/receptor), alinhadas pela identidade da opção, como em `choice`.
- Identidade da opção em `score`: o nível `i` (índice 0 primeiro). `ids = ["0",..,str(k-1)]`; a "escolha oficial" é o argmax das probabilidades publicadas (o `predict` de `score` não devolve `choice`).
- Etapa 1 (activation patching): varredura de todas as camadas nos marcadores (`all_markers`, `single_marker`, `wrong_identity_all`, `same_order_noop`, 4 ruídos de norma igual).
- Etapa 2 (fatorial): marcadores / não-marcadores / todos os tokens em `enc_17`, `enc_18`, `enc_final`.
- Etapa 3 (path patching): não-marcadores em `enc_17` -> marcadores em `enc_18`, com restauração e fixação de atenção/MLP.
- As camadas das etapas 2 e 3 são as de `choice` (`enc_17`/`enc_18`), mantidas para comparabilidade, **não** escolhidas nos dados de `score`. Se a etapa 1 mostrar outra camada de transferência em `score`, isso é reportado e uma rodada extra entra como emenda datada.
- Execução no Mac (MPS, FP32), não na CUDA do protocolo original: desvio declarado. Sem float64.

## Controles (condição para valer; falha = parar e reportar, sem afrouxar)

- Paridade `predict` sem hook x com hook: erro máximo de probabilidade <= 0,00011.
- `same_order_noop` e `self_patch` / `reset_all18`: erro máximo de logit <= 1e-5.
- Transferência de todos os marcadores em `enc_final`: erro máximo contra o doador <= 1e-4.
- Se algum controle falhar só por diferença numérica do MPS, o desvio é declarado numa emenda com o erro medido; não se muda o limiar a olho.

## Métrica

Razão de transferência `P = Σ<d,e> / Σ||d||²` (logits centrados; `d` = doador - receptor, `e` = remendado - receptor), agregada **pela soma** sobre as decisões (não média de razões), IC 95% por bootstrap de casos (1.000 reamostras, semente 0).

## Expectativa e critérios (fixados agora)

1. **Camada de entrega nos marcadores:** primeira camada com `P(all_markers) >= 0,8` e limite inferior do IC >= 0,5. Expectativa (NÃO VERIFICADO, vem do que vimos em `choice` e das camadas 14 e 22 do subespaço de posição em `score`): `P` perto de 0 nas camadas iniciais e perto de 1 do meio para o fim; camada de entrega entre `enc_14` e `enc_22`.
2. **Especificidade:** a transferência é "de conteúdo posicional" se `P(norm_matched_noise)` ficar em |P| <= 0,1 e `P(wrong_identity_all)` <= 0,2 na camada de entrega.
3. **Não-marcadores (etapa 2):** o sinal posicional está nos não-marcadores se `P(nonmarkers, enc_17) >= 0,3` com limite inferior do IC > 0.
4. **Caminho (etapa 3):** os marcadores recebem o sinal dos não-marcadores na camada seguinte se restaurar os marcadores em `enc_18` (`to_markers18`) reduzir `P` em pelo menos 0,3 (absoluto) em relação a `nonmarkers17`, com IC da diferença pareada excluindo 0. Atenção x MLP: reportar quanto cada fixação reduz, sem limiar.
5. Reportar também `k` (4 versus 5 níveis) e workflow como estratos descritivos; nenhuma decisão tomada por eles.

## O que não vale

Nenhum limiar acima é ajustado depois de ver os dados. Se um critério ficar ambíguo, mostram-se as duas leituras.
